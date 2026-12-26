// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Node-owned byte range caching for authenticated immutable object versions.

use std::fs::File;
use std::hash::BuildHasherDefault;
use std::hash::DefaultHasher;
#[cfg(unix)]
use std::io::ErrorKind;
use std::num::NonZeroUsize;
use std::ops::Range;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::path::Component;
use std::path::Path;
use std::path::PathBuf;
#[cfg(unix)]
use std::path::absolute;
use std::pin::pin;
use std::ptr;
use std::sync::Arc;
use std::sync::Weak;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

#[cfg(unix)]
use async_fs::unix::DirBuilderExt;
use bytes::Bytes;
use foyer::BlockEngineConfig;
use foyer::DeviceBuilder;
use foyer::HybridCache;
use foyer::HybridCachePolicy;
use foyer::PsyncIoEngineConfig;
use foyer::Source;
use foyer_storage::FileDeviceBuilder;
use futures::FutureExt;
use futures::StreamExt;
use futures::future;
use futures::future::BoxFuture;
use futures::future::Either;
use futures::stream;
use parking_lot::Mutex;
use ring::digest;
use slatedb_common::single_flight::SingleFlight;
use tokio::runtime::Handle;
use tokio::sync::Semaphore;
use tokio::sync::mpsc;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::SharedVortexResult;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_utils::aliases::hash_map::HashMap;

use crate::CoalesceConfig;
use crate::ReadAuthorization;
use crate::VortexReadAt;
use crate::combine_read_authorization;
use crate::compat::Compat;
use crate::read_at::check_concurrency;
use crate::read_at::check_read_allocation;
use crate::read_at::read_at_bounded;

mod evictions;
mod reinsertion;

use reinsertion::RecentReuse;
pub use reinsertion::ReinsertionPolicy;
pub use reinsertion::ReinsertionStats;

const DISK_REGION_BYTES: usize = 4 * 1024 * 1024;
const MAX_BATCH_BYTES: usize = 1024 * 1024;
const BLOCK_KEY_BYTES: usize = digest::SHA256_OUTPUT_LEN + size_of::<u64>();
type BlockCache = HybridCache<Vec<u8>, Bytes, BuildHasherDefault<DefaultHasher>>;

/// Capacities for a node cache and the reads it drives.
#[derive(Clone, Copy, Debug)]
pub struct TieredReadOptions {
    /// Byte budget for RAM cache entries, including their keys.
    pub memory_bytes: usize,
    /// Capacity of the on-disk cache device.
    pub disk_bytes: usize,
    /// Unit of verification and default cache entry size.
    pub block_bytes: usize,
    /// Maximum number of bytes in outstanding source reads across this cache.
    pub in_flight_bytes: usize,
    /// Maximum length of a single caller-supplied range.
    pub max_range_bytes: usize,
    /// Maximum concurrent source reads across this cache.
    pub concurrency: NonZeroUsize,
}

/// Identity of an object authorized by the caller's pinned read view.
#[derive(Clone, Debug)]
pub struct TieredObject {
    /// Sharing domain and per-read authorization bound to the caller.
    pub access: TieredReadScope,
    /// Canonical object identity including its immutable version.
    pub versioned_uri: Arc<str>,
    /// Digest of the authenticated integrity metadata or content.
    pub integrity: Arc<str>,
    /// Exact sealed length of the object.
    pub size: u64,
}

/// Validates a complete cache block, including a possibly shorter final block.
pub type BlockVerifier = dyn Fn(u64, &[u8]) -> VortexResult<()> + Send + Sync;

/// Cache isolation domain and authorization for an individual read view.
#[derive(Clone)]
pub struct TieredReadScope {
    domain: Arc<str>,
    authorize: Arc<ReadAuthorization>,
    coalesce_gaps: bool,
}

impl std::fmt::Debug for TieredReadScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TieredReadScope").finish_non_exhaustive()
    }
}

impl TieredReadScope {
    /// Bind a live read authorization to a nonempty cache sharing domain.
    ///
    /// The callback must capture the view's authorization so background
    /// workers can check it, as described by [`ReadAuthorization`].
    pub fn new(domain: Arc<str>, authorize: Arc<ReadAuthorization>) -> VortexResult<Self> {
        vortex_ensure!(!domain.is_empty(), "Tiered reads require an access domain");
        let authorize = Arc::new(move || {
            let authorize = Arc::clone(&authorize);
            Compat::new(async move { authorize().await }).boxed()
        });
        Ok(Self {
            domain,
            authorize,
            coalesce_gaps: false,
        })
    }

    /// Allow a multi-range read to join two missing runs across one unrequested gap.
    ///
    /// Only enable this when the view can read and verify the intervening bytes.
    /// Both the source's coalescing distance and half the actual missing bytes
    /// bound the gap. Gap blocks are verified but never returned or cached.
    /// The default is to fetch only requested cache entries.
    #[must_use]
    pub fn with_gap_coalescing(mut self) -> Self {
        self.coalesce_gaps = true;
        self
    }

    /// Return the sharing domain for caches layered above the block cache.
    /// Matching domains never replace the live authorization check.
    pub fn domain(&self) -> &str {
        &self.domain
    }

    /// Check the same live authorization used for the scope's byte reads.
    pub async fn authorize(&self) -> VortexResult<()> {
        (self.authorize)().await
    }

    /// Clone the live authorization for an upper-level query using this scope.
    pub fn read_authorization(&self) -> Arc<ReadAuthorization> {
        Arc::clone(&self.authorize)
    }
}

/// Whole cache entries and their payload sizes, including short final entries.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EntryCount {
    /// Number of entries, irrespective of how many verification blocks they contain.
    pub entries: u64,
    /// Payload bytes, excluding keys, padding and gaps between entries.
    pub bytes: u64,
}

impl EntryCount {
    fn record(&mut self, value: &Bytes) {
        self.entries = self.entries.saturating_add(1);
        self.bytes = self.bytes.saturating_add(value.len() as u64);
    }
}

/// Cumulative activity since opening one cache, shared by all its readers.
///
/// Count each verified hit or published fill once. Coalesced reads can resolve
/// multiple entries. Single-flight waiters share the leader's resolution.
/// Failed verifications and bytes fetched only to bridge gaps are excluded.
/// A resolved entry counts even if its consumer subsequently cancels.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TieredReadStats {
    /// Verified entries served from memory.
    pub memory_hits: EntryCount,
    /// Verified entries reported by Foyer as disk hits.
    pub disk_hits: EntryCount,
    /// Serialized size of verified foreground disk hits, rounded to a
    /// device page per entry. Excludes copies, scans and failed lookups.
    pub disk_hit_aligned_bytes: u64,
    /// Entries populated from the pinned source.
    pub source_fills: EntryCount,
    /// Entries evicted from RAM, excluding replacements, removals and clears.
    pub memory_evictions: u64,
    /// Current memory weight including keys, sampled separately from the counters.
    pub memory_used_bytes: usize,
    /// Sum of buffer lengths of completed Foyer read requests, including
    /// failed operations, alignment and recovery.
    pub device_read_request_bytes: usize,
    /// Sum of buffer lengths of completed Foyer write requests, including
    /// failed operations, alignment and background writes.
    pub device_write_request_bytes: usize,
    /// Reclaim decisions if recent reuse was enabled at open.
    pub reinsertion: Option<ReinsertionStats>,
}

#[derive(Debug, Default)]
struct Counters {
    stats: Mutex<TieredReadStats>,
    evictions_registered: AtomicBool,
}

/// One node's shared memory and disk block cache.
///
/// Reuse the same instance for readers in the node. The directory is exclusive to
/// this instance. Open it in the node's long-lived runtime and keep that runtime
/// running through shutdown.
pub struct TieredReadCache {
    blocks: Arc<BlockCache>,
    reinsertion: Option<RecentReuse>,
    counters: Option<Arc<Counters>>,
    in_flight: SingleFlight<Vec<u8>, Bytes>,
    remote_bytes: Arc<Semaphore>,
    remote_requests: Arc<Semaphore>,
    sources: Mutex<HashMap<usize, Weak<SourceSlots>>>,
    options: TieredReadOptions,
    runtime: Handle,
    directory_lock: Option<File>,
}

impl std::fmt::Debug for TieredReadCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TieredReadCache")
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

impl TieredReadCache {
    /// Open an exclusively owned private Unix cache directory and recover intact disk entries.
    /// Its path must use real directories owned by this process or root, with writable
    /// ancestors protected by the sticky bit. Missing directories are created as owner-only.
    pub async fn open(directory: &Path, options: TieredReadOptions) -> VortexResult<Self> {
        Self::open_inner(directory, options, None, None).await
    }

    /// Open as in [`Self::open`], enabling per-cache diagnostic counters.
    pub async fn open_with_stats(
        directory: &Path,
        options: TieredReadOptions,
    ) -> VortexResult<Self> {
        Self::open_inner(directory, options, Some(Arc::default()), None).await
    }

    /// Open as in [`Self::open`], opting into selective disk reinsertion.
    ///
    /// A return separates two verified hits by one to eight RAM capacities
    /// of verified payload (including fills). Both policies need a new
    /// return for each retention opportunity.
    /// Opportunities last four RAM capacities. A deferred RAM eviction must
    /// occur within four capacities of the last hit. History is bounded and
    /// process-local.
    /// It affects retention only. Lookups still check the full key and data.
    /// Page-rounded selections cost two bytes of fill credit per byte, with
    /// credit capped at half the device capacity. Deferred reserves up to
    /// one region of that copy allowance for keys hit again in RAM after
    /// deferral. Index writes are additional.
    /// Set `collect_stats` to include filter decisions in [`Self::stats`].
    pub async fn open_with_reinsertion(
        directory: &Path,
        options: TieredReadOptions,
        policy: ReinsertionPolicy,
        collect_stats: bool,
    ) -> VortexResult<Self> {
        let reuse = RecentReuse::new(options, policy, collect_stats);
        Self::open_inner(
            directory,
            options,
            collect_stats.then(Arc::default),
            Some(reuse),
        )
        .await
    }

    /// The disk reinsertion policy, independent of diagnostics.
    pub fn reinsertion_policy(&self) -> Option<ReinsertionPolicy> {
        self.reinsertion.as_ref().map(RecentReuse::policy)
    }

    /// Snapshot optional counters. Quiesce readers before comparing entry totals.
    /// Usage and I/O are sampled separately. Storage work can continue in the
    /// background. Device request sizes cannot establish successful transfer,
    /// durability or physical media access.
    pub fn stats(&self) -> Option<TieredReadStats> {
        self.entry_stats()
            .map(|stats| self.with_storage_stats(stats))
    }

    fn entry_stats(&self) -> Option<TieredReadStats> {
        let mut stats = *self.counters.as_ref()?.stats.lock();
        stats.memory_used_bytes = self.blocks.memory().usage();
        Some(stats)
    }

    fn with_storage_stats(&self, mut stats: TieredReadStats) -> TieredReadStats {
        // Foyer records each device read before the copy metric callback.
        // Sample the device last so even an in-flight snapshot covers every
        // reported copy read as well as the verified foreground hits.
        stats.reinsertion = self.reinsertion.as_ref().and_then(RecentReuse::stats);
        let device = self.blocks.statistics();
        stats.device_read_request_bytes = device.disk_read_bytes();
        stats.device_write_request_bytes = device.disk_write_bytes();
        stats
    }

    async fn open_inner(
        directory: &Path,
        options: TieredReadOptions,
        counters: Option<Arc<Counters>>,
        reinsertion: Option<RecentReuse>,
    ) -> VortexResult<Self> {
        vortex_ensure!(
            cfg!(unix),
            "Private tiered cache storage requires a Unix filesystem"
        );
        vortex_ensure!(
            options.block_bytes.is_power_of_two()
                && (4096..=1024 * 1024).contains(&options.block_bytes)
                && options.memory_bytes >= options.block_bytes + BLOCK_KEY_BYTES
                && options.disk_bytes >= 4 * DISK_REGION_BYTES
                && options.in_flight_bytes >= options.block_bytes
                && options.in_flight_bytes <= Semaphore::MAX_PERMITS
                && options.concurrency.get() <= Semaphore::MAX_PERMITS
                && options.max_range_bytes >= options.block_bytes,
            "Invalid Vortex tiered read capacities"
        );
        let directory = directory.to_owned();
        Compat::new(async move {
            // Recovery keeps its lock until initialization finishes, even if its caller cancels.
            tokio::spawn(Self::open_storage(
                directory,
                options,
                counters,
                reinsertion,
            ))
            .await
            .map_err(|e| vortex_err!("Vortex cache startup task failed: {e}"))?
        })
        .await
    }

    async fn open_storage(
        directory: PathBuf,
        options: TieredReadOptions,
        counters: Option<Arc<Counters>>,
        reinsertion: Option<RecentReuse>,
    ) -> VortexResult<Self> {
        let directory = prepare_cache_directory(directory).await?;
        let lock = open_private_cache_file(&directory.join("owner.lock"))?;
        lock.try_lock()
            .map_err(|e| vortex_err!("Cannot lock Vortex cache directory: {e}"))?;
        // All storage partitions share this file. Reopening with a smaller capacity also
        // truncates old regions beyond the requested device size.
        let device_path = directory.join("blocks");
        drop(open_private_cache_file(&device_path)?);
        let device = FileDeviceBuilder::new(device_path)
            .with_capacity(options.disk_bytes)
            .build()
            .map_err(|e| vortex_err!("Cannot open Vortex cache device: {e}"))?;
        let mut builder = HybridCache::builder();
        if let Some(reuse) = &reinsertion
            && reuse.policy() == ReinsertionPolicy::Deferred
        {
            builder = builder.with_event_listener(reuse.listener());
        }
        if let Some(counters) = &counters {
            builder =
                builder.with_metrics_registry(Box::new(evictions::Registry(Arc::clone(counters))));
        }
        let memory = builder
            .with_policy(HybridCachePolicy::WriteOnInsertion)
            .memory(options.memory_bytes);
        if let Some(counters) = &counters {
            vortex_ensure!(
                counters.evictions_registered.load(Ordering::Relaxed),
                "Foyer did not register its memory eviction counter"
            );
        }
        let mut engine = BlockEngineConfig::new(device)
            .with_block_size(DISK_REGION_BYTES)
            .with_buffer_pool_size(2 * DISK_REGION_BYTES)
            .with_indexer_shards(4)
            .with_clean_block_threshold(1)
            .with_flushers(1)
            .with_reclaimers(1)
            .with_recover_concurrency(1);
        if let Some(reuse) = &reinsertion {
            engine = engine.with_reinsertion_filter(reuse.filter());
        }
        let blocks = memory
            .with_shards(1)
            .with_hash_builder(BuildHasherDefault::<DefaultHasher>::default())
            .with_weighter(|key: &Vec<u8>, data: &Bytes| key.len() + data.len())
            .storage()
            .with_io_engine_config(PsyncIoEngineConfig::new())
            .with_engine_config(engine)
            .build()
            .await
            .map_err(|e| vortex_err!("Cannot start Vortex tiered cache: {e}"))?;
        let blocks = Arc::new(blocks);
        if let Some(reuse) = &reinsertion {
            reuse.attach(&blocks);
        }
        Ok(Self {
            blocks,
            reinsertion,
            counters,
            in_flight: SingleFlight::new(),
            remote_bytes: Arc::new(Semaphore::new(options.in_flight_bytes)),
            remote_requests: Arc::new(Semaphore::new(options.concurrency.get())),
            sources: Mutex::default(),
            options,
            runtime: Handle::current(),
            directory_lock: Some(lock),
        })
    }

    /// Finish pending writes before closing this cache.
    /// Cancelling this wait leaves the directory locked until the flush completes.
    pub async fn close(self) -> VortexResult<()> {
        self.close_with_stats().await.map(|_| ())
    }

    /// Close as in [`Self::close`]. Sample RAM before shutdown and device
    /// requests and reinsertion decisions after the final flush.
    pub async fn close_with_stats(mut self) -> VortexResult<Option<TieredReadStats>> {
        // Foyer counts draining all resident entries on close as evictions.
        let entries = self.entry_stats();
        self.start_close()
            .ok_or_else(|| vortex_err!("Vortex cache is already closing"))?
            .await
            .map_err(|e| vortex_err!("Vortex cache shutdown task failed: {e}"))??;
        Ok(entries.map(|stats| self.with_storage_stats(stats)))
    }

    fn start_close(&mut self) -> Option<JoinHandle<VortexResult<()>>> {
        let lock = self.directory_lock.take()?;
        let blocks = Arc::clone(&self.blocks);
        let reinsertion = self.reinsertion.clone();
        // Foyer's implicit close spawns a background flush. Own that shutdown and the lock in
        // the same task so only a completed flush can hand ownership to the next cache.
        Some(self.runtime.spawn(async move {
            let _lock = lock;
            if let Some(reuse) = reinsertion {
                reuse.stop().await;
            }
            let result = blocks
                .close()
                .await
                .map_err(|e| vortex_err!("Cannot close Vortex tiered cache: {e}"));
            if let Err(error) = &result {
                tracing::error!(%error, "Vortex tiered cache shutdown failed");
            }
            result
        }))
    }

    /// Attach an uncached range source whose version is already authorized and pinned by the caller.
    ///
    /// The source must keep that authorization live for each read. The verifier
    /// must check the same block bytes described by the identity's integrity digest.
    /// Attachments sharing the same source instance also share its concurrency limit.
    /// Dispatched source futures may finish on the cache's runtime after the caller cancels.
    pub fn reader(
        self: &Arc<Self>,
        object: TieredObject,
        source: Arc<dyn VortexReadAt>,
        verify: Arc<BlockVerifier>,
    ) -> VortexResult<TieredReadAt> {
        self.reader_with_entry_size(object, source, verify, self.options.block_bytes)
    }

    /// Cache adjacent verification blocks together for a dense, bounded object.
    ///
    /// Even a one-byte read can fetch the entire enclosing entry. Use a pinned
    /// subrange as the source and object when adjacent data must stay unread.
    /// Entries start at offset zero and the last entry stops at the sealed size.
    /// Each entry is checked one [verification block](TieredReadOptions::block_bytes)
    /// at a time on both fills and hits. Different entry sizes never share data.
    ///
    /// `entry_bytes` must be a power of two between the verification block size
    /// and 1 MiB and fit the cache's RAM, in-flight and range budgets. A
    /// larger entry must fit one source read. The same authorization and
    /// source requirements apply as for [`Self::reader`].
    pub fn reader_with_entry_size(
        self: &Arc<Self>,
        object: TieredObject,
        source: Arc<dyn VortexReadAt>,
        verify: Arc<BlockVerifier>,
        entry_bytes: usize,
    ) -> VortexResult<TieredReadAt> {
        vortex_ensure!(
            entry_bytes.is_power_of_two()
                && (self.options.block_bytes..=MAX_BATCH_BYTES).contains(&entry_bytes)
                && entry_bytes + BLOCK_KEY_BYTES <= self.options.memory_bytes
                && entry_bytes <= self.options.in_flight_bytes
                && entry_bytes <= self.options.max_range_bytes,
            "Invalid tiered cache entry size"
        );
        // Grouping is only useful when the origin can supply an entire
        // entry in one request. Never split or downsize a grouped entry.
        vortex_ensure!(
            entry_bytes == self.options.block_bytes
                || source
                    .max_read_size()
                    .is_none_or(|limit| entry_bytes <= limit.get()),
            "Grouped cache entry exceeds the source read limit"
        );
        vortex_ensure!(
            !source.uses_tiered_cache(),
            "A tiered cache origin must be an uncached range source"
        );
        vortex_ensure!(
            !object.versioned_uri.is_empty() && !object.integrity.is_empty(),
            "Tiered reads require an object version and integrity digest"
        );
        let authorize = combine_read_authorization(
            Some(object.access.read_authorization()),
            source.read_authorization(),
        )
        .ok_or_else(|| vortex_err!("Tiered read requires an authorization"))?;
        let gap_bytes = if object.access.coalesce_gaps {
            source.coalesce_config().map_or(0, |config| config.distance)
        } else {
            0
        };
        let mut hash = digest::Context::new(&digest::SHA256);
        hash.update(b"vortex-tiered-read-v1");
        for part in [object.access.domain, object.versioned_uri, object.integrity] {
            hash.update(&(part.len() as u64).to_le_bytes());
            hash.update(part.as_bytes());
        }
        hash.update(&object.size.to_le_bytes());
        hash.update(&(self.options.block_bytes as u64).to_le_bytes());
        if entry_bytes != self.options.block_bytes {
            hash.update(&(entry_bytes as u64).to_le_bytes());
        }
        let identity = hash.finish();
        let uri = format!(
            "vortex-verified://{}",
            base16ct::lower::encode_string(identity.as_ref())
        );
        let source_slots = self.source_slots(&source);
        Ok(TieredReadAt {
            cache: Arc::clone(self),
            identity,
            uri: uri.into(),
            size: object.size,
            entry_bytes,
            gap_bytes,
            authorize,
            source,
            source_slots,
            verify,
        })
    }

    fn source_slots(self: &Arc<Self>, source: &Arc<dyn VortexReadAt>) -> Arc<SourceSlots> {
        let limit = self
            .options
            .concurrency
            .get()
            .min(source.concurrency().max(1));
        let key = Arc::as_ptr(source).cast::<()>().addr();
        let mut sources = self.sources.lock();
        if let Some(existing) = sources.get(&key).and_then(Weak::upgrade) {
            return existing;
        }

        let slots = Arc::new(SourceSlots {
            cache: Arc::downgrade(self),
            key,
            permits: Arc::new(Semaphore::new(limit)),
        });
        sources.insert(key, Arc::downgrade(&slots));
        slots
    }
}

struct SourceSlots {
    cache: Weak<TieredReadCache>,
    key: usize,
    permits: Arc<Semaphore>,
}

impl Drop for SourceSlots {
    fn drop(&mut self) {
        if let Some(cache) = self.cache.upgrade() {
            let mut sources = cache.sources.lock();
            // A new attachment can replace this weak entry before Drop acquires the lock.
            if sources
                .get(&self.key)
                .is_some_and(|slots| ptr::eq(slots.as_ptr(), self))
            {
                sources.remove(&self.key);
            }
        }
    }
}

#[cfg(unix)]
async fn prepare_cache_directory(directory: PathBuf) -> VortexResult<PathBuf> {
    let directory = absolute(directory)?;
    let uid = rustix::process::geteuid().as_raw();
    let mut create = async_fs::DirBuilder::new();
    create.mode(0o700);
    let mut current = PathBuf::new();

    for component in directory.components() {
        vortex_ensure!(
            matches!(component, Component::RootDir | Component::Normal(_)),
            "Vortex cache path must use direct directory components"
        );
        current.push(component);
        let entry = match async_fs::symlink_metadata(&current).await {
            Ok(entry) => entry,
            Err(err) if err.kind() == ErrorKind::NotFound => {
                if let Err(err) = create.create(&current).await
                    && err.kind() != ErrorKind::AlreadyExists
                {
                    return Err(err.into());
                }
                async_fs::symlink_metadata(&current).await?
            }
            Err(err) => return Err(err.into()),
        };
        let mode = entry.permissions().mode();
        if current == directory {
            vortex_ensure!(
                entry.is_dir() && mode & 0o077 == 0 && entry.uid() == uid,
                "Vortex cache directory must be private to its owner and owned by this process"
            );
        } else {
            // Foyer reopens its device by path. Check each ancestor before using it
            // to resolve its child so another account cannot swap a checked directory.
            vortex_ensure!(
                entry.is_dir()
                    && (entry.uid() == 0 || entry.uid() == uid)
                    && (mode & 0o022 == 0 || mode & 0o1000 != 0),
                "Vortex cache path requires a stable, owner-managed ancestor: {}",
                current.display()
            );
        }
    }
    Ok(directory)
}

#[cfg(not(unix))]
async fn prepare_cache_directory(directory: PathBuf) -> VortexResult<PathBuf> {
    Err(vortex_err!(
        "Private tiered cache storage requires a Unix filesystem: {}",
        directory.display()
    ))
}

fn open_private_cache_file(path: &Path) -> VortexResult<File> {
    #[cfg(unix)]
    {
        use rustix::fs::Mode;
        use rustix::fs::OFlags;
        use rustix::fs::open;

        let fd = open(
            path,
            OFlags::RDWR | OFlags::CREATE | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::RUSR | Mode::WUSR,
        )
        .map_err(|e| vortex_err!("Cannot open Vortex cache file {}: {e}", path.display()))?;
        let file = File::from(fd);
        let entry = file.metadata()?;
        vortex_ensure!(
            entry.is_file()
                && entry.permissions().mode() & 0o077 == 0
                && entry.nlink() == 1
                && entry.uid() == rustix::process::geteuid().as_raw(),
            "Vortex cache file {} must be a private regular file owned by this process",
            path.display(),
        );
        Ok(file)
    }
    #[cfg(not(unix))]
    Err(vortex_err!(
        "Private tiered cache storage requires a Unix filesystem: {}",
        path.display()
    ))
}

impl Drop for TieredReadCache {
    fn drop(&mut self) {
        drop(self.start_close());
    }
}

/// A positional reader for an authorized immutable object in a shared node cache.
#[derive(Clone)]
pub struct TieredReadAt {
    cache: Arc<TieredReadCache>,
    identity: digest::Digest,
    uri: Arc<str>,
    size: u64,
    // Addressing and single-flight operate on cache entries. Only the
    // verifier splits them back into the original authenticated blocks.
    entry_bytes: usize,
    gap_bytes: u64,
    authorize: Arc<ReadAuthorization>,
    source: Arc<dyn VortexReadAt>,
    source_slots: Arc<SourceSlots>,
    verify: Arc<BlockVerifier>,
}

// Physical byte span and positions in the sorted list of logical reads.
type ReadGroup = (Range<u64>, Range<usize>);

struct BlockRequest {
    block: u64,
    key: Vec<u8>,
    response: oneshot::Sender<SharedVortexResult<Bytes>>,
}

impl TieredReadAt {
    fn block_key(&self, block: u64) -> Vec<u8> {
        let mut key = Vec::with_capacity(BLOCK_KEY_BYTES);
        key.extend_from_slice(self.identity.as_ref());
        key.extend_from_slice(&block.to_le_bytes());
        key
    }

    fn block_range(&self, block: u64) -> Range<u64> {
        let block_bytes = self.entry_bytes as u64;
        let offset = block * block_bytes;
        offset..offset + (self.size - offset).min(block_bytes)
    }

    fn verify_entry(&self, start: u64, data: &[u8]) -> VortexResult<()> {
        let step = self.cache.options.block_bytes;
        for (i, bytes) in data.chunks(step).enumerate() {
            (self.verify)(start + (i * step) as u64, bytes)?;
        }
        Ok(())
    }

    fn valid_block(&self, block: u64, data: &[u8]) -> bool {
        let range = self.block_range(block);
        data.len() as u64 == range.end - range.start && self.verify_entry(range.start, data).is_ok()
    }

    async fn load_block(
        &self,
        block: u64,
        requests: &mpsc::Sender<BlockRequest>,
    ) -> VortexResult<Bytes> {
        let key = self.block_key(block);
        if let Some(entry) = self.cache.blocks.memory().get(&key)
            && self.valid_block(block, entry.value())
        {
            if let Some(reuse) = &self.cache.reinsertion {
                reuse.hit(
                    entry.hash(),
                    entry.key(),
                    entry.value().len(),
                    Source::Memory,
                    None,
                );
            }
            if let Some(counters) = &self.cache.counters {
                counters.stats.lock().memory_hits.record(entry.value());
            }
            return Ok(entry.value().clone());
        }
        self.cache
            .in_flight
            .call(key.clone(), || async {
                let (response, result) = oneshot::channel();
                requests
                    .try_send(BlockRequest {
                        block,
                        key,
                        response,
                    })
                    .map_err(|_| vortex_err!("Tiered block request queue unavailable"))?;
                result
                    .await
                    .map_err(|_| vortex_err!("Tiered block fill did not return a result"))?
                    .map_err(Into::into)
            })
            .await
    }

    async fn probe_block(&self, request: BlockRequest) -> Option<BlockRequest> {
        // A probe in progress when a rewrite is submitted may return the old address.
        let probe = self.cache.reinsertion.as_ref().and_then(RecentReuse::probe);
        let result = self.cache.blocks.get(&request.key).await;
        let generation = probe.and_then(reinsertion::Probe::finish);
        match result {
            Ok(Some(entry)) => {
                if self.valid_block(request.block, entry.value()) {
                    if let Some(reuse) = &self.cache.reinsertion {
                        reuse.hit(
                            entry.hash(),
                            entry.key(),
                            entry.value().len(),
                            entry.source(),
                            generation,
                        );
                    }
                    if let Some(counters) = &self.cache.counters {
                        // get() only probes Foyer. A concurrent fill may have
                        // populated RAM since our initial memory-only lookup.
                        let mut stats = counters.stats.lock();
                        if entry.source() == Source::Disk {
                            stats.disk_hits.record(entry.value());
                            stats.disk_hit_aligned_bytes =
                                stats.disk_hit_aligned_bytes.saturating_add(
                                    reinsertion::aligned_bytes(entry.key(), entry.value()),
                                );
                        } else {
                            stats.memory_hits.record(entry.value());
                        }
                    }
                    drop(request.response.send(Ok(entry.value().clone())));
                    return None;
                }
                self.cache.blocks.remove(&request.key);
            }
            Ok(None) => {}
            Err(error) => {
                tracing::debug!(%error, "Vortex tiered cache block could not be read");
                self.cache.blocks.remove(&request.key);
            }
        }
        Some(request)
    }

    fn max_batch_blocks(&self) -> u64 {
        let options = self.cache.options;
        let source_limit = self
            .source
            .coalesce_config()
            .map_or(MAX_BATCH_BYTES as u64, |config| config.max_size);
        let limit = source_limit
            .min(MAX_BATCH_BYTES as u64)
            .min(options.in_flight_bytes as u64)
            .min(options.max_range_bytes as u64)
            .min(
                self.source
                    .max_read_size()
                    .map_or(u64::MAX, |size| size.get() as u64),
            );
        (limit / self.entry_bytes as u64).max(1)
    }

    async fn fetch_blocks(
        &self,
        requests: &[BlockRequest],
        slots: &Semaphore,
    ) -> VortexResult<Vec<Bytes>> {
        let (first, last) = requests
            .first()
            .zip(requests.last())
            .ok_or_else(|| vortex_err!("Empty tiered origin read"))?;
        let offset = self.block_range(first.block).start;
        let length = usize::try_from(self.block_range(last.block).end - offset)?;
        let _slot = slots
            .acquire()
            .await
            .map_err(|e| vortex_err!("Vortex tiered source slots: {e}"))?;
        let source_slot = Arc::clone(&self.source_slots.permits)
            .acquire_owned()
            .await
            .map_err(|e| vortex_err!("Vortex tiered attachment slots: {e}"))?;
        let request = Arc::clone(&self.cache.remote_requests)
            .acquire_owned()
            .await
            .map_err(|e| vortex_err!("Vortex tiered read slots: {e}"))?;
        let bytes = Arc::clone(&self.cache.remote_bytes)
            .acquire_many_owned(u32::try_from(length)?)
            .await
            .map_err(|e| vortex_err!("Vortex tiered read budget: {e}"))?;
        let (demand, mut cancelled) = oneshot::channel::<()>();
        let grouped = self.entry_bytes > self.cache.options.block_bytes;
        let reader = self.clone();
        // A source can have I/O that outlives a dropped future (such as a blocking file
        // read). Once dispatched, keep the permits and the pinned reader until it settles.
        let buffer = self
            .cache
            .runtime
            .spawn(async move {
                let (_source_slot, _request, _bytes) = (source_slot, request, bytes);
                // Keep the registration even if the cancelled caller drops
                // the last attachment and immediately reattaches this source.
                let _attachment = reader.source_slots;
                // Check on the worker after queueing. Only the check may be
                // cancelled. Once dispatched, the source owns the permits
                // until its I/O settles even if the caller disappears.
                match future::select(&mut cancelled, pin!(async { (reader.authorize)().await }))
                    .await
                {
                    Either::Left(_) => return Err(vortex_err!("Tiered read cancelled")),
                    Either::Right((result, _)) => result?,
                }
                vortex_ensure!(
                    matches!(
                        cancelled.try_recv(),
                        Err(oneshot::error::TryRecvError::Empty)
                    ),
                    "Tiered read cancelled"
                );
                let buffer = if !grouped {
                    read_at_bounded(reader.source.as_ref(), offset, length, Alignment::none())
                        .await?
                } else {
                    vortex_ensure!(
                        reader
                            .source
                            .max_read_size()
                            .is_none_or(|limit| length <= limit.get()),
                        "Grouped cache fill exceeds the source read limit"
                    );
                    reader
                        .source
                        .read_at(offset, length, Alignment::none())
                        .await?
                };
                buffer.try_into_host()?.await
            })
            .await
            .map_err(|e| vortex_err!("Vortex origin read task failed: {e}"))??;
        drop(demand);
        vortex_ensure!(buffer.len() == length, "Short read from the pinned object");
        // Validate the entire physical response before any requested entry
        // can be published, including bytes read only to bridge a gap.
        self.verify_entry(offset, buffer.as_slice())?;
        requests
            .iter()
            .map(|request| {
                let range = self.block_range(request.block);
                let start = usize::try_from(range.start - offset)?;
                let end = usize::try_from(range.end - offset)?;
                let block = &buffer.as_slice()[start..end];
                // The source may return a slice of a much larger allocation, even for one block.
                Ok(Bytes::copy_from_slice(block))
            })
            .collect()
    }

    async fn fill_blocks(&self, requests: Vec<BlockRequest>, slots: &Semaphore) {
        match self.fetch_blocks(&requests, slots).await {
            Ok(blocks) => {
                for (request, bytes) in requests.into_iter().zip(blocks) {
                    if let Some(reuse) = &self.cache.reinsertion {
                        reuse.fill(&self.cache.blocks, request.key, bytes.clone());
                    } else {
                        self.cache.blocks.insert(request.key, bytes.clone());
                    }
                    if let Some(counters) = &self.cache.counters {
                        counters.stats.lock().source_fills.record(&bytes);
                    }
                    drop(request.response.send(Ok(bytes)));
                }
            }
            Err(error) => {
                let error = Arc::new(error);
                for request in requests {
                    drop(request.response.send(Err(Arc::clone(&error))));
                }
            }
        }
    }

    async fn serve_window(
        &self,
        mut requests: mpsc::Receiver<BlockRequest>,
        slots: &Semaphore,
        gap: &Range<u64>,
    ) {
        let max_blocks = self.max_batch_blocks();
        while let Some(first) = requests.recv().await {
            let mut pending = vec![first];
            while let Ok(request) = requests.try_recv() {
                pending.push(request);
            }
            let mut missing: Vec<_> = stream::iter(pending)
                .map(|request| self.probe_block(request))
                .buffer_unordered(self.concurrency())
                .filter_map(future::ready)
                .collect()
                .await;
            missing.sort_unstable_by_key(|request| request.block);
            let mut batches: Vec<Vec<BlockRequest>> = Vec::new();
            for request in missing {
                let tail = batches.last_mut().filter(|batch| {
                    (batch.len() as u64) < max_blocks
                        && batch
                            .last()
                            .is_some_and(|last| last.block + 1 == request.block)
                });
                if let Some(batch) = tail {
                    batch.push(request);
                } else {
                    batches.push(vec![request]);
                }
            }
            // Never bridge a hit or a follower within a requested run.
            // Unrequested gap bytes may also be read by other queries.
            // Recheck the ratio against the actual misses on both sides.
            if !gap.is_empty()
                && let Some(i) = batches.windows(2).position(|pair| {
                    let left = &pair[0];
                    let right = &pair[1];
                    let first = left[0].block;
                    let last = right[right.len() - 1].block;
                    let span = self.block_range(last).end - self.block_range(first).start;
                    left[left.len() - 1].block + 1 == gap.start
                        && right[0].block == gap.end
                        && last - first < max_blocks
                        && 3 * (gap.end - gap.start) * self.entry_bytes as u64 <= span
                })
            {
                let right = batches.remove(i + 1);
                batches[i].extend(right);
            }
            stream::iter(batches)
                .for_each_concurrent(self.concurrency(), |batch| self.fill_blocks(batch, slots))
                .await;
        }
    }

    async fn load_window(
        &self,
        blocks: Range<u64>,
        slots: &Semaphore,
        shared: Option<&mpsc::Sender<BlockRequest>>,
    ) -> VortexResult<Vec<Bytes>> {
        if let Some(queue) = shared {
            return future::try_join_all(blocks.map(|block| self.load_block(block, queue))).await;
        }
        let (requests, pending) = mpsc::channel(usize::try_from(blocks.end - blocks.start)?);
        let loads = future::try_join_all(blocks.map(|block| self.load_block(block, &requests)));
        // Poll the single-flight leaders first to queue adjacent misses. Both sides belong to the
        // read, so dropping it releases the leaders and lets other readers elect their own.
        match future::select(
            pin!(loads),
            pin!(self.serve_window(pending, slots, &(0..0))),
        )
        .await
        {
            Either::Left((result, _)) => result,
            Either::Right(_) => Err(vortex_err!("Tiered block request queue closed early")),
        }
    }

    fn checked_range(&self, offset: u64, length: usize) -> VortexResult<Range<u64>> {
        let end = offset
            .checked_add(u64::try_from(length)?)
            .ok_or_else(|| vortex_err!("Tiered read range overflow"))?;
        vortex_ensure!(
            end <= self.size && length <= self.cache.options.max_range_bytes,
            "Tiered read exceeds object size or configured range limit"
        );
        Ok(offset..end)
    }

    async fn read(
        &self,
        range: Range<u64>,
        alignment: Alignment,
        slots: &Semaphore,
        shared: Option<&mpsc::Sender<BlockRequest>>,
    ) -> VortexResult<ByteBuffer> {
        let Range { start: offset, end } = range;
        let length = usize::try_from(end - offset)?;
        check_read_allocation(length, alignment)?;
        if length == 0 {
            return Ok(ByteBuffer::empty().aligned(alignment));
        }

        let block_bytes = self.entry_bytes as u64;
        let first = offset / block_bytes;
        let last = (end - 1) / block_bytes;
        if first == last {
            let data = self.load_window(first..first + 1, slots, shared).await?;
            let start = usize::try_from(offset % block_bytes)?;
            // A sparse result must not pin a much larger cache entry after eviction.
            if self.entry_bytes > self.cache.options.block_bytes && length < data[0].len() / 2 {
                return Ok(ByteBuffer::copy_from_aligned(
                    &data[0][start..start + length],
                    alignment,
                ));
            }
            return Ok(ByteBuffer::from(data[0].slice(start..start + length)).aligned(alignment));
        }

        let mut output = ByteBufferMut::zeroed_aligned(length, alignment);
        let window_blocks = MAX_BATCH_BYTES / self.entry_bytes;
        let mut pending = stream::iter((first..=last).step_by(window_blocks))
            .map(|start| async move {
                let end = (start + window_blocks as u64).min(last + 1);
                let blocks = self.load_window(start..end, slots, shared).await;
                (start..end, blocks)
            })
            .buffer_unordered(self.concurrency());
        while let Some((ordinals, blocks)) = pending.next().await {
            for (block, bytes) in ordinals.zip(blocks?) {
                let block_start = block * block_bytes;
                let begin = offset.max(block_start);
                let limit = end.min(block_start + bytes.len() as u64);
                let start = usize::try_from(begin - offset)?;
                let from = usize::try_from(begin - block_start)?;
                let copy = usize::try_from(limit - begin)?;
                output.as_mut_slice()[start..start + copy]
                    .copy_from_slice(&bytes[from..from + copy]);
            }
        }
        Ok(output.freeze())
    }

    // Share only the queue of cache misses. Each run assembles its own
    // result, so even a large aligned slice never pins the intervening gap.
    async fn read_pair(
        &self,
        left: Range<u64>,
        right: Range<u64>,
        alignment: Alignment,
        slots: &Semaphore,
    ) -> VortexResult<(ByteBuffer, ByteBuffer)> {
        let entry = self.entry_bytes as u64;
        let gap = left.end.div_ceil(entry)..right.start / entry;
        let count = right.end.div_ceil(entry) - left.start / entry;
        let (requests, pending) = mpsc::channel(usize::try_from(count)?);
        let loads = future::try_join(
            self.read(left, alignment, slots, Some(&requests)),
            self.read(right, alignment, slots, Some(&requests)),
        );
        match future::select(pin!(loads), pin!(self.serve_window(pending, slots, &gap))).await {
            Either::Left((result, _)) => result,
            Either::Right(_) => Err(vortex_err!("Tiered block request queue closed early")),
        }
    }

    fn group_ranges(ordered: &[(usize, Range<u64>)], block_bytes: u64) -> Vec<ReadGroup> {
        let mut groups: Vec<ReadGroup> = Vec::new();
        for (position, (_, range)) in ordered.iter().enumerate() {
            if let Some((span, members)) = groups.last_mut() {
                let end = span.end.max(range.end);
                // Align before testing adjacency so there is no unrequested block in the gap.
                if range.start / block_bytes <= (span.end - 1) / block_bytes + 1
                    && end - span.start <= MAX_BATCH_BYTES as u64
                {
                    span.end = end;
                    members.end = position + 1;
                    continue;
                }
            }
            groups.push((range.clone(), position..position + 1));
        }
        groups
    }

    fn pair_groups(
        groups: Vec<ReadGroup>,
        entry: u64,
        max_blocks: u64,
        gap_bytes: u64,
    ) -> impl Iterator<Item = (ReadGroup, Option<ReadGroup>)> {
        let mut groups = groups.into_iter().peekable();
        let mut covered_end = 0;
        std::iter::from_fn(move || {
            let group = groups.next()?;
            let left = group.0.end.div_ceil(entry);
            // A request larger than a batch is a group on its own. Later
            // groups can be nested in it. Never bridge a page already
            // requested anywhere in this batch, even if it is a cache hit.
            covered_end = covered_end.max(left);
            let other = groups.next_if(|(next, _)| {
                let right = next.start / entry;
                let blocks = next.end.div_ceil(entry) - group.0.start / entry;
                left == covered_end
                    && left < right
                    && blocks <= max_blocks
                    && (right - left) * entry <= gap_bytes
                    && right - left <= blocks / 3
            });
            if let Some((next, _)) = &other {
                covered_end = next.end.div_ceil(entry);
            }
            Some((group, other))
        })
    }

    async fn read_ranges(
        &self,
        ranges: Vec<(u64, usize)>,
        alignment: Alignment,
        concurrency: usize,
    ) -> VortexResult<Vec<BufferHandle>> {
        check_read_allocation(0, alignment)?;
        let empty = BufferHandle::new_host(ByteBuffer::empty().aligned(alignment));
        let mut output = vec![empty; ranges.len()];
        let mut ordered = Vec::with_capacity(ranges.len());
        for (ordinal, (offset, length)) in ranges.into_iter().enumerate() {
            check_read_allocation(length, alignment)?;
            let range = self.checked_range(offset, length)?;
            if !range.is_empty() {
                ordered.push((ordinal, range));
            }
        }
        ordered.sort_unstable_by_key(|(_, range)| range.start);

        let slots = Semaphore::new(concurrency);
        let slots = &slots;
        let entry = self.entry_bytes as u64;
        let max_blocks = if self.gap_bytes >= entry {
            self.max_batch_blocks()
        } else {
            0
        };
        let windows = Self::pair_groups(
            Self::group_ranges(&ordered, entry),
            entry,
            max_blocks,
            self.gap_bytes,
        );
        let mut pending = stream::iter(windows)
            .map(|((range, members), other)| async move {
                let start = range.start;
                let (data, second) = if let Some((next, more)) = other {
                    let base = next.start;
                    let (a, b) = self.read_pair(range, next, alignment, slots).await?;
                    (a, Some((base, more, b)))
                } else {
                    (self.read(range, alignment, slots, None).await?, None)
                };
                VortexResult::Ok(((start, members, data), second))
            })
            .buffer_unordered(concurrency);
        while let Some(result) = pending.next().await {
            let (first, second) = result?;
            for (start, members, data) in std::iter::once(first).chain(second) {
                let members = &ordered[members];
                let mut scatter = |base: u64,
                                   bytes: &ByteBuffer,
                                   ranges: &[(usize, Range<u64>)]|
                 -> VortexResult<()> {
                    for (ordinal, range) in ranges {
                        let from = usize::try_from(range.start - base)?;
                        let to = usize::try_from(range.end - base)?;
                        output[*ordinal] = BufferHandle::new_host(
                            bytes.slice_unaligned(from..to).aligned(alignment),
                        );
                    }
                    Ok(())
                };
                if self.entry_bytes == self.cache.options.block_bytes || members.len() == 1 {
                    scatter(start, &data, members)?;
                    continue;
                }
                // Verify each entry once per batch. Split sparse output at the
                // original block boundaries so a few slices do not pin the gaps.
                for (span, group) in
                    Self::group_ranges(members, self.cache.options.block_bytes as u64)
                {
                    let from = usize::try_from(span.start - start)?;
                    let to = usize::try_from(span.end - start)?;
                    if to - from < data.len() / 2 {
                        let compact = ByteBuffer::copy_from_aligned(&data[from..to], alignment);
                        scatter(span.start, &compact, &members[group])?;
                    } else {
                        scatter(start, &data, &members[group])?;
                    }
                }
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
#[cfg(unix)]
#[path = "tiered_read_at_tests.rs"]
mod tests;

#[cfg(test)]
#[cfg(not(unix))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn private_storage_is_required() -> VortexResult<()> {
        let root = tempfile::tempdir()?;
        let directory = root.path().join("cache");
        let options = TieredReadOptions {
            memory_bytes: 64 * 1024,
            disk_bytes: 4 * DISK_REGION_BYTES,
            block_bytes: 4096,
            in_flight_bytes: 4096,
            max_range_bytes: 4096,
            concurrency: NonZeroUsize::MIN,
        };
        let opened = TieredReadCache::open(&directory, options).await;
        assert!(
            opened.is_err_and(|error| error.to_string().contains("requires a Unix filesystem"))
        );
        assert!(!directory.exists());
        Ok(())
    }
}

impl VortexReadAt for TieredReadAt {
    fn uri(&self) -> Option<&Arc<str>> {
        Some(&self.uri)
    }

    fn read_authorization(&self) -> Option<Arc<ReadAuthorization>> {
        Some(Arc::clone(&self.authorize))
    }

    fn max_read_size(&self) -> Option<NonZeroUsize> {
        NonZeroUsize::new(self.cache.options.max_range_bytes)
    }

    fn uses_tiered_cache(&self) -> bool {
        true
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        Some(CoalesceConfig::new(
            0,
            self.cache.options.max_range_bytes as u64,
        ))
    }

    fn concurrency(&self) -> usize {
        self.cache
            .options
            .concurrency
            .get()
            .min(self.source.concurrency().max(1))
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        let authorize = Arc::clone(&self.authorize);
        let size = self.size;
        Compat::new(async move {
            authorize().await?;
            Ok(size)
        })
        .boxed()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let reader = self.clone();
        Compat::new(async move {
            (reader.authorize)().await?;
            let range = reader.checked_range(offset, length)?;
            let slots = Semaphore::new(reader.concurrency());
            let data = reader.read(range, alignment, &slots, None).await?;
            (reader.authorize)().await?;
            Ok(BufferHandle::new_host(data))
        })
        .boxed()
    }

    fn read_many(
        &self,
        ranges: Vec<(u64, usize)>,
        alignment: Alignment,
        max_concurrency: usize,
    ) -> BoxFuture<'_, VortexResult<Vec<BufferHandle>>> {
        Compat::new(async move {
            check_concurrency(max_concurrency)?;
            (self.authorize)().await?;
            let data = self
                .read_ranges(ranges, alignment, self.concurrency().min(max_concurrency))
                .await?;
            (self.authorize)().await?;
            Ok(data)
        })
        .boxed()
    }
}
