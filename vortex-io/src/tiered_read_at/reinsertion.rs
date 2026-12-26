// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Track returns separated by at least one RAM capacity of reads.
//! Reclaim runs on Foyer's threads, with just a hash and length.

use std::fmt;
use std::hash::BuildHasherDefault;
use std::hash::DefaultHasher;
use std::sync::Arc;
use std::sync::Weak;

use bytes::Bytes;
use foyer::Cache;
use foyer::CacheBuilder;
use foyer::Code;
use foyer::Event;
use foyer::EventListener;
use foyer::HybridCacheProperties;
use foyer::Source;
use foyer_storage::Statistics;
use foyer_storage::StorageFilter;
use foyer_storage::StorageFilterCondition;
use foyer_storage::StorageFilterResult;
use futures::FutureExt;
use parking_lot::Mutex;
use tokio::sync::Semaphore;
use vortex_error::VortexExpect;
use vortex_utils::aliases::hash_map::HashMap;

use super::BLOCK_KEY_BYTES;
use super::BlockCache;
use super::DISK_REGION_BYTES;
use super::TieredReadOptions;
use super::evictions::COPY_READS;
use super::evictions::CopyReads;

// Foyer 0.22 block storage aligns each serialized entry to a 4 KiB page.
const PAGE: usize = 4096;
// foyer-storage 0.22.3 EntryHeader, with uncompressed key/value encodings.
const HEADER: usize = 36;
const WAYS: usize = 8;
const MAX_SETS: usize = 8192;
type Key = [u8; BLOCK_KEY_BYTES];

fn encoded_size(key: &impl Code, value: &impl Code) -> usize {
    HEADER + key.estimated_size() + value.estimated_size()
}

pub(super) fn aligned_bytes(key: &impl Code, value: &impl Code) -> u64 {
    encoded_size(key, value).next_multiple_of(PAGE) as u64
}

/// Admission and copy timing at disk reclaim.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReinsertionPolicy {
    /// Immediately read and rewrite eligible entries from disk.
    Recent,
    /// Copy resident entries from RAM at eviction. Prioritize entries
    /// hit again after deferral when write credit runs low.
    Deferred,
}

/// Current credit and cumulative decisions of the optional reinsertion filter.
///
/// Selection precedes Foyer's read and write. Stale entries, failed reads and
/// full buffers can prevent publication. Use the device counters to measure I/O.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReinsertionStats {
    /// Fixed footprint of the hash history, separate from payload capacity.
    pub history_bytes: usize,
    /// Unspent source-fill bytes at the same instant as the selection counts.
    /// Two credit bytes pay for one page-aligned copy byte.
    pub credit_bytes: u64,
    /// Entries considered by the reclaimer, including obsolete versions.
    pub examined: u64,
    /// Recently reused entries declined for lack of write credit.
    pub over_budget: u64,
    /// Subset declined solely to preserve credit for hits after deferral.
    pub reserved_skips: u64,
    /// RAM eviction writes that needed reserved credit.
    pub reserved_enqueues: u64,
    /// Full aligned sizes of those writes, including any unreserved share.
    pub reserved_aligned_bytes: u64,
    /// Entries selected for a copy attempt.
    pub selected: u64,
    /// Calls to Foyer's enqueue API. Includes drops under queue pressure.
    pub enqueue_attempts: u64,
    /// Page-rounded serialized bytes selected, excluding index pages.
    pub selected_aligned_bytes: u64,
    /// Decisions postponed because the entry was resident in RAM.
    pub deferred: u64,
    /// Enqueue attempts made directly from RAM eviction callbacks.
    pub eviction_enqueues: u64,
    /// Page-rounded entry bytes submitted by eviction callbacks.
    pub eviction_aligned_bytes: u64,
    /// Page-rounded entry bytes submitted to Foyer, excluding index pages.
    pub enqueued_aligned_bytes: u64,
    /// Completed device reads during copy loads, including errors.
    pub copy_read_requests: u64,
    /// Sum of those device read request sizes.
    pub copy_read_request_bytes: u64,
    /// Distinct submissions followed by a verified foreground disk hit in
    /// this open cache. Count at most once until the next rewrite or refill.
    /// To infer a publication rate, independently reconcile Foyer's writes.
    pub disk_rehits: u64,
    /// Page-rounded entry bytes of those distinct submissions.
    pub rehit_aligned_bytes: u64,
    /// Subset of disk returns served by submissions from RAM eviction.
    pub eviction_rehits: u64,
    /// Page-rounded entry bytes of this subset.
    pub eviction_rehit_aligned_bytes: u64,
    /// Cancelled or ambiguous probes and tracking overflows. Discard rehit
    /// measurements for the open cache if nonzero.
    pub tracking_gaps: u64,
}

// Timestamps are below the high bit. A deferred slot uses it to store the
// original serialized length instead. No extra entries or payloads are pinned.
const DEFERRED: u64 = 1 << 63;
// Meaningful only in a deferred slot. Serialized lengths fit in one region.
const REFRESHED: u64 = 1 << 62;

struct Ticket {
    generation: u64,
    aligned: u64,
    eviction: bool,
}

#[derive(Clone, Copy)]
struct Slot {
    key: Key,
    hash: u64,
    // Zero denotes an unused timestamp. Only nonempty, verified entries advance time.
    hit: u64,
    reuse: u64,
}

impl Slot {
    const EMPTY: Self = Self {
        key: [0; BLOCK_KEY_BYTES],
        hash: 0,
        hit: 0,
        reuse: 0,
    };
}

struct State {
    policy: ReinsertionPolicy,
    blocks: Weak<BlockCache>,
    sets: Box<[[Slot; WAYS]]>,
    now: u64,
    ram: u64,
    credit: u64,
    limit: u64,
    closing: bool,
    stats: Option<ReinsertionStats>,
    // Diagnostic only. Missed tickets may survive retirement until a refill,
    // so bound the map even for an unbounded stream of one-time keys.
    unhit: HashMap<Key, Ticket>,
}

impl State {
    fn submitted(&mut self, key: Key, aligned: u64, eviction: bool) {
        let Some(stats) = &mut self.stats else {
            return;
        };
        stats.enqueue_attempts = stats.enqueue_attempts.saturating_add(1);
        stats.enqueued_aligned_bytes = stats.enqueued_aligned_bytes.saturating_add(aligned);
        if eviction {
            stats.eviction_enqueues = stats.eviction_enqueues.saturating_add(1);
            stats.eviction_aligned_bytes = stats.eviction_aligned_bytes.saturating_add(aligned);
        }
        if stats.tracking_gaps != 0 {
            return;
        }
        if self.unhit.len() >= MAX_SETS * WAYS && !self.unhit.contains_key(&key) {
            stats.tracking_gaps = stats.tracking_gaps.saturating_add(1);
            return;
        }
        self.unhit.insert(
            key,
            Ticket {
                generation: stats.enqueue_attempts,
                aligned,
                eviction,
            },
        );
    }

    fn disk_hit(&mut self, key: &Key, generation: u64) {
        let Some(stats) = &mut self.stats else { return };
        if stats.tracking_gaps != 0 {
            return;
        }
        let Some(ticket) = self.unhit.get(key) else {
            return;
        };
        if ticket.generation > generation {
            stats.tracking_gaps = stats.tracking_gaps.saturating_add(1);
            return;
        }
        stats.disk_rehits = stats.disk_rehits.saturating_add(1);
        stats.rehit_aligned_bytes = stats.rehit_aligned_bytes.saturating_add(ticket.aligned);
        if ticket.eviction {
            stats.eviction_rehits = stats.eviction_rehits.saturating_add(1);
            stats.eviction_rehit_aligned_bytes = stats
                .eviction_rehit_aligned_bytes
                .saturating_add(ticket.aligned);
        }
        self.unhit.remove(key);
    }

    fn advance(&mut self, bytes: usize) -> u64 {
        let bytes = bytes as u64;
        self.now = self
            .now
            .checked_add(bytes)
            .filter(|&n| n < DEFERRED)
            .unwrap_or_else(|| {
                self.sets.fill([Slot::EMPTY; WAYS]);
                bytes
            });
        self.now
    }

    fn set(&mut self, hash: u64) -> &mut [Slot; WAYS] {
        let index = usize::try_from(hash % self.sets.len() as u64)
            .vortex_expect("remainder fits the history table");
        &mut self.sets[index]
    }

    fn hit(&mut self, hash: u64, key: Key, bytes: usize, source: Source) {
        let now = self.advance(bytes);
        let ram = self.ram;
        let set = self.set(hash);
        let mut oldest = 0;
        for i in 0..WAYS {
            let slot = &mut set[i];
            if slot.hit != 0 && slot.hash == hash {
                if slot.key != key {
                    *slot = Slot {
                        hash,
                        key,
                        hit: now,
                        reuse: 0,
                    };
                    return;
                }
                let distance = now - slot.hit;
                if slot.reuse >= DEFERRED {
                    // Foyer can promote a disk read before the caller checks
                    // its bytes. A promotion in flight when deferral starts
                    // is not a second access to the resident copy.
                    if source == Source::Memory {
                        slot.reuse |= REFRESHED;
                    }
                } else if distance > ram.saturating_mul(8) {
                    slot.reuse = 0;
                } else if distance >= ram {
                    slot.reuse = now;
                }
                slot.hit = now;
                return;
            }
            if slot.hit < set[oldest].hit {
                oldest = i;
            }
        }
        set[oldest] = Slot {
            key,
            hash,
            hit: now,
            reuse: 0,
        };
    }

    fn fill(&mut self, hash: u64, bytes: usize) {
        self.advance(bytes);
        self.credit = self.credit.saturating_add(bytes as u64).min(self.limit);
        if let Some(slot) = self
            .set(hash)
            .iter_mut()
            .find(|slot| slot.hash == hash && slot.hit != 0)
        {
            *slot = Slot::EMPTY;
        }
    }

    fn select(
        &mut self,
        hash: u64,
        size: usize,
        resident: impl FnOnce(&Key) -> bool,
    ) -> Option<(Key, u64)> {
        // Include callbacks during close, even though new copies are forbidden.
        if let Some(stats) = &mut self.stats {
            stats.examined = stats.examined.saturating_add(1);
        }
        if self.closing {
            return None;
        }
        let now = self.now;
        let window = self.ram.saturating_mul(4);
        let deferred = self.policy == ReinsertionPolicy::Deferred;
        let slot = self
            .set(hash)
            .iter_mut()
            .find(|slot| slot.hash == hash && slot.hit != 0)?;
        // One return can sponsor at most one copy. The next reclaim needs fresh evidence.
        let key = slot.key;
        let hit = slot.hit;
        if slot.reuse == 0 || slot.reuse >= DEFERRED {
            return None;
        }
        let reuse = std::mem::take(&mut slot.reuse);
        if now - reuse > window {
            return None;
        }
        if deferred && resident(&key) {
            slot.reuse = DEFERRED | size as u64;
            if let Some(stats) = &mut self.stats {
                stats.deferred = stats.deferred.saturating_add(1);
            }
            return None;
        }
        self.charge(size, false)?;
        Some((key, hit))
    }

    fn evict(
        &mut self,
        hash: u64,
        key: &Key,
        reason: Event,
        actual: usize,
        resident: impl FnOnce() -> bool,
    ) -> Option<u64> {
        if self.closing {
            return None;
        }
        let now = self.now;
        let window = self.ram.saturating_mul(4);
        let slot = self
            .set(hash)
            .iter_mut()
            .find(|slot| slot.hash == hash && slot.key == *key && slot.reuse >= DEFERRED)?;
        let pending = std::mem::take(&mut slot.reuse);
        let size = usize::try_from(pending & !(DEFERRED | REFRESHED)).ok()?;
        // A hit while resident refreshes the window. Removal, replacement
        // and shutdown revoke the decision without consuming write credit.
        // A promotion or refill can overtake this callback. Retire the
        // marker but never spend credit on a second resident copy.
        if reason != Event::Evict || size != actual || now - slot.hit > window || resident() {
            return None;
        }
        self.charge(size, pending & REFRESHED != 0)
    }

    fn charge(&mut self, size: usize, refreshed: bool) -> Option<u64> {
        let aligned = size.checked_next_multiple_of(PAGE)? as u64;
        // Leave at most a region (and at most a quarter of the maximum
        // copy allowance) for entries used again after their region left.
        let reserve = if self.policy == ReinsertionPolicy::Deferred {
            (DISK_REGION_BYTES as u64).min(self.limit / 8)
        } else {
            0
        };
        let available = self.credit / 2;
        let needs_reserve = aligned > available.saturating_sub(reserve);
        // No credit for rewrites. Even a fully hot device must make progress.
        if aligned == 0 || aligned > available || (needs_reserve && !refreshed) {
            if let Some(stats) = &mut self.stats {
                stats.over_budget = stats.over_budget.saturating_add(1);
                if aligned != 0 && aligned <= available {
                    stats.reserved_skips = stats.reserved_skips.saturating_add(1);
                }
            }
            return None;
        }
        self.credit -= 2 * aligned;
        if let Some(stats) = &mut self.stats {
            stats.selected = stats.selected.saturating_add(1);
            stats.selected_aligned_bytes = stats.selected_aligned_bytes.saturating_add(aligned);
            if needs_reserve {
                stats.reserved_enqueues = stats.reserved_enqueues.saturating_add(1);
                stats.reserved_aligned_bytes = stats.reserved_aligned_bytes.saturating_add(aligned);
            }
        }
        Some(aligned)
    }

    fn still_current(&mut self, hash: u64, hit: u64) -> bool {
        self.set(hash)
            .iter()
            .any(|slot| slot.hash == hash && slot.hit == hit)
    }
}

// The filter is owned by Foyer, so its reference back to the cache must be weak.
struct Rewriter {
    copy_reads: Option<Arc<Mutex<CopyReads>>>,
    state: Mutex<State>,
    pending: Arc<Semaphore>,
    pieces: Cache<Vec<u8>, Bytes, BuildHasherDefault<DefaultHasher>, HybridCacheProperties>,
}

#[derive(Clone)]
pub(super) struct RecentReuse(Arc<Rewriter>);

pub(super) struct Probe<'a> {
    state: &'a Mutex<State>,
    generation: Option<u64>,
}

impl Probe<'_> {
    pub(super) fn finish(mut self) -> Option<u64> {
        self.generation.take()
    }
}

impl Drop for Probe<'_> {
    fn drop(&mut self) {
        // Foyer can keep the old disk fetch alive after cancellation. A
        // retry that joined it cannot certify a later copy of the same key.
        if self.generation.is_some()
            && let Some(stats) = &mut self.state.lock().stats
        {
            stats.tracking_gaps = stats.tracking_gaps.saturating_add(1);
        }
    }
}

impl fmt::Debug for RecentReuse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecentReuse").finish_non_exhaustive()
    }
}

impl RecentReuse {
    pub(super) fn new(
        options: TieredReadOptions,
        policy: ReinsertionPolicy,
        collect_stats: bool,
    ) -> Self {
        let count = (options.disk_bytes / (PAGE * WAYS)).clamp(1, MAX_SETS);
        let sets = vec![[Slot::EMPTY; WAYS]; count].into_boxed_slice();
        let stats = collect_stats.then(|| ReinsertionStats {
            history_bytes: size_of_val(&*sets),
            ..Default::default()
        });
        let state = State {
            policy,
            blocks: Weak::new(),
            sets,
            now: 0,
            ram: options.memory_bytes as u64,
            credit: 0,
            limit: (options.disk_bytes / 2) as u64,
            closing: false,
            stats,
            unhit: HashMap::default(),
        };
        // storage_writer removes the resident key from RAM. Make a fresh
        // queue piece without replacing it or admitting any extra RAM entries.
        let pieces = CacheBuilder::new(1)
            .with_shards(1)
            .with_hash_builder(BuildHasherDefault::<DefaultHasher>::default())
            .with_filter(|_: &Vec<u8>, _: &Bytes| false)
            .build();
        Self(Arc::new(Rewriter {
            copy_reads: collect_stats.then(Arc::default),
            state: Mutex::new(state),
            pending: Arc::new(Semaphore::new(DISK_REGION_BYTES)),
            pieces,
        }))
    }

    pub(super) fn policy(&self) -> ReinsertionPolicy {
        self.0.state.lock().policy
    }

    pub(super) fn listener(&self) -> Arc<impl EventListener<Key = Vec<u8>, Value = Bytes>> {
        Arc::new(OnLeave(Arc::downgrade(&self.0)))
    }

    pub(super) fn probe(&self) -> Option<Probe<'_>> {
        self.0.copy_reads.as_ref()?;
        let stats = self.0.state.lock().stats?;
        if stats.tracking_gaps != 0 {
            return None;
        }
        Some(Probe {
            state: &self.0.state,
            generation: Some(stats.enqueue_attempts),
        })
    }

    pub(super) fn attach(&self, blocks: &Arc<BlockCache>) {
        self.0.state.lock().blocks = Arc::downgrade(blocks);
    }

    pub(super) fn filter(&self) -> StorageFilter {
        // Foyer's background workers can outlive the cache on a shared runtime.
        StorageFilter::new().with_condition(ReclaimFilter(Arc::downgrade(&self.0)))
    }

    pub(super) fn hit(
        &self,
        hash: u64,
        key: &[u8],
        bytes: usize,
        source: Source,
        generation: Option<u64>,
    ) {
        if let Ok(key) = key.try_into() {
            let mut state = self.0.state.lock();
            if source == Source::Disk
                && let Some(generation) = generation
            {
                state.disk_hit(&key, generation);
            }
            state.hit(hash, key, bytes, source);
        }
    }

    pub(super) fn fill(&self, blocks: &BlockCache, key: Vec<u8>, value: Bytes) {
        // RAM insertion may invoke OnLeave synchronously. Keep it outside
        // the lock, then serialize WriteOnInsertion with both copy paths.
        let entry = blocks.memory().insert(key, value);
        let mut state = self.0.state.lock();
        blocks.storage().enqueue(entry.piece(), false);
        if state.stats.is_some() {
            state.unhit.remove(entry.key().as_slice());
        }
        state.fill(entry.hash(), entry.value().len());
    }

    pub(super) async fn stop(&self) {
        self.0.state.lock().closing = true;
        // Selection acquires permits while holding the same lock. Once we
        // hold them all, no task can submit another write behind close.
        let permits = u32::try_from(DISK_REGION_BYTES).vortex_expect("region fits in u32");
        let _drained = self.0.pending.acquire_many(permits).await;
    }

    pub(super) fn stats(&self) -> Option<ReinsertionStats> {
        let state = self.0.state.lock();
        let mut stats = state.stats?;
        stats.credit_bytes = state.credit;
        let reads = self.0.copy_reads.as_ref()?.lock();
        stats.copy_read_requests = reads.requests;
        stats.copy_read_request_bytes = reads.bytes;
        Some(stats)
    }

    fn rewrite(&self, hash: u64, size: usize) -> Option<()> {
        let mut state = self.0.state.lock();
        let blocks = state.blocks.upgrade()?;
        let (key, hit) =
            state.select(hash, size, |key| blocks.memory().contains(key.as_slice()))?;
        let aligned = u32::try_from(size.checked_next_multiple_of(PAGE)?).ok()?;
        let permit = Arc::clone(&self.0.pending)
            .try_acquire_many_owned(aligned)
            .ok()?;
        drop(state);

        let writer = Arc::clone(&self.0);
        let mut copy = Box::pin(async move {
            let _permit = permit;
            let load = blocks.storage().load(key.as_slice());
            let result = match &writer.copy_reads {
                Some(reads) => COPY_READS.scope(Arc::clone(reads), load).await,
                None => load.await,
            };
            let Ok(loaded) = result else {
                return;
            };
            // A pending write already owns a newer copy. Only recopy a
            // checksum-checked disk value with the complete matching key.
            let Some((loaded_key, value)) = loaded.kv() else {
                return;
            };
            let entry = writer.pieces.insert(loaded_key, value);
            if entry.hash() != hash || encoded_size(entry.key(), entry.value()) != size {
                return;
            }
            let mut state = writer.state.lock();
            // Never overwrite a concurrent refill. Slot eviction or any
            // intervening hit also invalidates this best-effort copy.
            if !state.still_current(hash, hit) {
                return;
            }
            blocks.storage().enqueue(entry.piece(), false);
            state.submitted(key, u64::from(aligned), false);
        });
        // Start the indexed lookup synchronously, before Foyer retires the
        // region. Never block the reclaimer on a device read. A concurrent
        // eviction or failed read can cost a copy, never a source fetch here.
        if copy.as_mut().now_or_never().is_none() {
            tokio::spawn(copy);
        }
        Some(())
    }
}

struct OnLeave(Weak<Rewriter>);

impl EventListener for OnLeave {
    type Key = Vec<u8>;
    type Value = Bytes;

    fn on_leave(&self, reason: Event, key: &Vec<u8>, value: &Bytes) {
        let Some(writer) = self.0.upgrade() else {
            return;
        };
        let size = encoded_size(key, value);
        let Ok(key) = Key::try_from(key.as_slice()) else {
            return;
        };
        let mut state = writer.state.lock();
        let Some(blocks) = state.blocks.upgrade() else {
            return;
        };
        let hash = blocks.memory().hash(key.as_slice());
        let Some(aligned) = state.evict(hash, &key, reason, size, || {
            blocks.memory().contains(key.as_slice())
        }) else {
            return;
        };
        let entry = writer.pieces.insert(key.to_vec(), value.clone());
        blocks.storage().enqueue(entry.piece(), false);
        state.submitted(key, aligned, true);
    }
}

#[derive(Debug)]
struct ReclaimFilter(Weak<Rewriter>);

impl StorageFilterCondition for ReclaimFilter {
    fn filter(&self, _: &Arc<Statistics>, hash: u64, estimated_size: usize) -> StorageFilterResult {
        // Foyer 0.22's raw reinsertion preserves the old sequence. Recovery
        // stops scanning a region at a decreasing sequence, losing its tail.
        // Retire the old address and use a normal, freshly sequenced write.
        if let Some(writer) = self.0.upgrade() {
            RecentReuse(writer).rewrite(hash, estimated_size);
        }
        StorageFilterResult::Reject
    }
}

#[cfg(test)]
mod tests;
