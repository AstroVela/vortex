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
use foyer::HybridCacheProperties;
use foyer_storage::Statistics;
use foyer_storage::StorageFilter;
use foyer_storage::StorageFilterCondition;
use foyer_storage::StorageFilterResult;
use futures::FutureExt;
use parking_lot::Mutex;
use tokio::sync::Semaphore;
use vortex_error::VortexExpect;

use super::BLOCK_KEY_BYTES;
use super::BlockCache;
use super::DISK_REGION_BYTES;
use super::TieredReadOptions;

// Foyer 0.22 block storage aligns each serialized entry to a 4 KiB page.
const PAGE: usize = 4096;
const WAYS: usize = 8;
const MAX_SETS: usize = 8192;
type Key = [u8; BLOCK_KEY_BYTES];

/// Cumulative decisions of the optional disk reinsertion filter.
///
/// Selection precedes Foyer's read and write. Stale entries, failed reads and
/// full buffers can prevent publication. Use the device counters to measure I/O.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReinsertionStats {
    /// Fixed footprint of the hash history, separate from payload capacity.
    pub history_bytes: usize,
    /// Entries considered by the reclaimer, including obsolete versions.
    pub examined: u64,
    /// Recently reused entries declined for lack of write credit.
    pub over_budget: u64,
    /// Entries selected for a copy attempt.
    pub selected: u64,
    /// Calls to Foyer's enqueue API. Includes drops under queue pressure.
    pub enqueue_attempts: u64,
    /// Page-rounded serialized bytes of those entries, excluding index pages.
    pub selected_aligned_bytes: u64,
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
    blocks: Weak<BlockCache>,
    sets: Box<[[Slot; WAYS]]>,
    now: u64,
    ram: u64,
    credit: u64,
    limit: u64,
    closing: bool,
    stats: Option<ReinsertionStats>,
}

impl State {
    fn advance(&mut self, bytes: usize) -> u64 {
        let bytes = bytes as u64;
        self.now = self.now.checked_add(bytes).unwrap_or_else(|| {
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

    fn hit(&mut self, hash: u64, key: Key, bytes: usize) {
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
                if (ram..=ram.saturating_mul(8)).contains(&distance) {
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

    fn select(&mut self, hash: u64, size: usize) -> Option<(Key, u64)> {
        if self.closing {
            return None;
        }
        if let Some(stats) = &mut self.stats {
            stats.examined = stats.examined.saturating_add(1);
        }
        let slot = self
            .set(hash)
            .iter_mut()
            .find(|slot| slot.hash == hash && slot.hit != 0)?;
        // One return can sponsor at most one copy. The next reclaim needs fresh evidence.
        let key = slot.key;
        let hit = slot.hit;
        let reuse = std::mem::take(&mut slot.reuse);
        if reuse == 0 || self.now - reuse > self.ram.saturating_mul(4) {
            return None;
        }
        let aligned = size.checked_next_multiple_of(PAGE)? as u64;
        // No credit for rewrites. Even a fully hot device must make progress.
        if aligned == 0 || aligned > self.credit / 2 {
            if let Some(stats) = &mut self.stats {
                stats.over_budget = stats.over_budget.saturating_add(1);
            }
            return None;
        }
        self.credit -= 2 * aligned;
        if let Some(stats) = &mut self.stats {
            stats.selected = stats.selected.saturating_add(1);
            stats.selected_aligned_bytes = stats.selected_aligned_bytes.saturating_add(aligned);
        }
        Some((key, hit))
    }

    fn still_current(&mut self, hash: u64, hit: u64) -> bool {
        self.set(hash)
            .iter()
            .any(|slot| slot.hash == hash && slot.hit == hit)
    }
}

// The filter is owned by Foyer, so its reference back to the cache must be weak.
struct Rewriter {
    state: Mutex<State>,
    pending: Arc<Semaphore>,
    pieces: Cache<Vec<u8>, Bytes, BuildHasherDefault<DefaultHasher>, HybridCacheProperties>,
}

#[derive(Clone)]
pub(super) struct RecentReuse(Arc<Rewriter>);

impl fmt::Debug for RecentReuse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecentReuse").finish_non_exhaustive()
    }
}

impl RecentReuse {
    pub(super) fn new(options: TieredReadOptions, collect_stats: bool) -> Self {
        let count = (options.disk_bytes / (PAGE * WAYS)).clamp(1, MAX_SETS);
        let sets = vec![[Slot::EMPTY; WAYS]; count].into_boxed_slice();
        let stats = collect_stats.then(|| ReinsertionStats {
            history_bytes: size_of_val(&*sets),
            ..Default::default()
        });
        let state = State {
            blocks: Weak::new(),
            sets,
            now: 0,
            ram: options.memory_bytes as u64,
            credit: 0,
            limit: (options.disk_bytes / 2) as u64,
            closing: false,
            stats,
        };
        // storage_writer removes the resident key from RAM. Make a fresh
        // queue piece without replacing it or admitting any extra RAM entries.
        let pieces = CacheBuilder::new(1)
            .with_shards(1)
            .with_hash_builder(BuildHasherDefault::<DefaultHasher>::default())
            .with_filter(|_: &Vec<u8>, _: &Bytes| false)
            .build();
        Self(Arc::new(Rewriter {
            state: Mutex::new(state),
            pending: Arc::new(Semaphore::new(DISK_REGION_BYTES)),
            pieces,
        }))
    }

    pub(super) fn attach(&self, blocks: &Arc<BlockCache>) {
        self.0.state.lock().blocks = Arc::downgrade(blocks);
    }

    pub(super) fn filter(&self) -> StorageFilter {
        // Foyer's background workers can outlive the cache on a shared runtime.
        StorageFilter::new().with_condition(ReclaimFilter(Arc::downgrade(&self.0)))
    }

    pub(super) fn hit(&self, hash: u64, key: &[u8], bytes: usize) {
        if let Ok(key) = key.try_into() {
            self.0.state.lock().hit(hash, key, bytes);
        }
    }

    pub(super) fn fill(&self, blocks: &BlockCache, key: Vec<u8>, value: Bytes) {
        // Serialize sequence allocation and submission with the copy path.
        let mut state = self.0.state.lock();
        let entry = blocks.insert(key, value);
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
        self.0.state.lock().stats
    }

    fn rewrite(&self, hash: u64, size: usize) -> Option<()> {
        let mut state = self.0.state.lock();
        let (key, hit) = state.select(hash, size)?;
        let blocks = state.blocks.upgrade()?;
        let aligned = u32::try_from(size.checked_next_multiple_of(PAGE)?).ok()?;
        let permit = Arc::clone(&self.0.pending)
            .try_acquire_many_owned(aligned)
            .ok()?;
        drop(state);

        let writer = Arc::clone(&self.0);
        let mut copy = Box::pin(async move {
            let _permit = permit;
            let Ok(loaded) = blocks.storage().load(key.as_slice()).await else {
                return;
            };
            // A pending write already owns a newer copy. Only recopy a
            // checksum-checked disk value with the complete matching key.
            let Some((key, value)) = loaded.kv() else {
                return;
            };
            let entry = writer.pieces.insert(key, value);
            if entry.hash() != hash || entry.value().len() > size {
                return;
            }
            let mut state = writer.state.lock();
            // Never overwrite a concurrent refill. Slot eviction or any
            // intervening hit also invalidates this best-effort copy.
            if !state.still_current(hash, hit) {
                return;
            }
            blocks.storage().enqueue(entry.piece(), false);
            if let Some(stats) = &mut state.stats {
                stats.enqueue_attempts = stats.enqueue_attempts.saturating_add(1);
            }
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
