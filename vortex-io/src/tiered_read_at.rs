// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Node-owned byte range caching for authenticated immutable object versions.

use std::fs::File;
use std::fs::OpenOptions;
use std::hash::BuildHasherDefault;
use std::hash::DefaultHasher;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use foyer::BlockEngineConfig;
use foyer::DeviceBuilder;
use foyer::FsDeviceBuilder;
use foyer::HybridCache;
use foyer::HybridCachePolicy;
use foyer::PsyncIoEngineConfig;
use futures::FutureExt;
use futures::StreamExt;
use futures::future::BoxFuture;
use futures::stream;
use ring::digest;
use slatedb_common::single_flight::SingleFlight;
use tokio::sync::Semaphore;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::CoalesceConfig;
use crate::VortexReadAt;
use crate::compat::Compat;

const DISK_REGION_BYTES: usize = 4 * 1024 * 1024;
const BLOCK_KEY_BYTES: usize = digest::SHA256_OUTPUT_LEN + size_of::<u64>();
type BlockCache = HybridCache<Vec<u8>, Bytes, BuildHasherDefault<DefaultHasher>>;

/// Capacities for a node cache and the reads it drives.
#[derive(Clone, Copy, Debug)]
pub struct TieredReadOptions {
    /// Byte budget for RAM cache entries, including their keys.
    pub memory_bytes: usize,
    /// Capacity of the on-disk cache device.
    pub disk_bytes: usize,
    /// Aligned unit of source I/O and verification.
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

/// Checks that the live read view still permits data access.
pub type ReadAuthorization = dyn Fn() -> BoxFuture<'static, VortexResult<()>> + Send + Sync;

/// Cache isolation domain and authorization for an individual read view.
#[derive(Clone)]
pub struct TieredReadScope {
    domain: Arc<str>,
    authorize: Arc<ReadAuthorization>,
}

impl std::fmt::Debug for TieredReadScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TieredReadScope").finish_non_exhaustive()
    }
}

impl TieredReadScope {
    /// Bind a live read authorization to a nonempty cache sharing domain.
    pub fn new(domain: Arc<str>, authorize: Arc<ReadAuthorization>) -> VortexResult<Self> {
        vortex_ensure!(!domain.is_empty(), "Tiered reads require an access domain");
        Ok(Self { domain, authorize })
    }
}

/// One node's shared memory and disk block cache.
///
/// Reuse the same instance for readers in the node. The directory is exclusive to
/// this instance. Drive opening in the node's long-lived runtime.
pub struct TieredReadCache {
    blocks: BlockCache,
    in_flight: SingleFlight<Vec<u8>, Bytes>,
    remote_bytes: Semaphore,
    remote_requests: Semaphore,
    options: TieredReadOptions,
    _directory_lock: File,
}

impl std::fmt::Debug for TieredReadCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TieredReadCache")
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

impl TieredReadCache {
    /// Open an exclusively owned cache directory and recover intact disk entries.
    pub async fn open(directory: &Path, options: TieredReadOptions) -> VortexResult<Self> {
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
            tokio::fs::create_dir_all(&directory).await?;
            let lock = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(directory.join("owner.lock"))?;
            lock.try_lock()
                .map_err(|e| vortex_err!("Cannot lock Vortex cache directory: {e}"))?;
            let device = FsDeviceBuilder::new(directory.join("blocks"))
                .with_capacity(options.disk_bytes)
                .build()
                .map_err(|e| vortex_err!("Cannot open Vortex cache device: {e}"))?;
            let blocks = HybridCache::builder()
                .with_policy(HybridCachePolicy::WriteOnInsertion)
                .memory(options.memory_bytes)
                .with_shards(1)
                .with_hash_builder(BuildHasherDefault::<DefaultHasher>::default())
                .with_weighter(|key: &Vec<u8>, data: &Bytes| key.len() + data.len())
                .storage()
                .with_io_engine_config(PsyncIoEngineConfig::new())
                .with_engine_config(
                    BlockEngineConfig::new(device)
                        .with_block_size(DISK_REGION_BYTES)
                        .with_buffer_pool_size(2 * DISK_REGION_BYTES)
                        .with_indexer_shards(4)
                        .with_clean_block_threshold(1)
                        .with_flushers(1)
                        .with_reclaimers(1)
                        .with_recover_concurrency(1),
                )
                .build()
                .await
                .map_err(|e| vortex_err!("Cannot start Vortex tiered cache: {e}"))?;
            Ok(Self {
                blocks,
                in_flight: SingleFlight::new(),
                remote_bytes: Semaphore::new(options.in_flight_bytes),
                remote_requests: Semaphore::new(options.concurrency.get()),
                options,
                _directory_lock: lock,
            })
        })
        .await
    }

    /// Finish pending writes before closing this cache.
    pub async fn close(self) -> VortexResult<()> {
        Compat::new(self.blocks.close())
            .await
            .map_err(|e| vortex_err!("Cannot close Vortex tiered cache: {e}"))
    }

    /// Attach a range source whose version is already authorized and pinned by the caller.
    ///
    /// The source must keep that authorization live for each read. The verifier
    /// must check the same block bytes described by the identity's integrity digest.
    pub fn reader(
        self: &Arc<Self>,
        object: TieredObject,
        source: Arc<dyn VortexReadAt>,
        verify: Arc<BlockVerifier>,
    ) -> VortexResult<TieredReadAt> {
        vortex_ensure!(
            !object.versioned_uri.is_empty() && !object.integrity.is_empty(),
            "Tiered reads require an object version and integrity digest"
        );
        let mut hash = digest::Context::new(&digest::SHA256);
        hash.update(b"vortex-tiered-read-v1");
        for part in [object.access.domain, object.versioned_uri, object.integrity] {
            hash.update(&(part.len() as u64).to_le_bytes());
            hash.update(part.as_bytes());
        }
        hash.update(&object.size.to_le_bytes());
        hash.update(&(self.options.block_bytes as u64).to_le_bytes());
        let identity = hash.finish();
        let uri = format!(
            "vortex-verified://{}",
            base16ct::lower::encode_string(identity.as_ref())
        );
        Ok(TieredReadAt {
            cache: Arc::clone(self),
            identity,
            uri: uri.into(),
            size: object.size,
            authorize: object.access.authorize,
            source,
            verify,
        })
    }
}

/// A positional reader for an authorized immutable object in a shared node cache.
#[derive(Clone)]
pub struct TieredReadAt {
    cache: Arc<TieredReadCache>,
    identity: digest::Digest,
    uri: Arc<str>,
    size: u64,
    authorize: Arc<ReadAuthorization>,
    source: Arc<dyn VortexReadAt>,
    verify: Arc<BlockVerifier>,
}

impl TieredReadAt {
    fn block_key(&self, block: u64) -> Vec<u8> {
        let mut key = Vec::with_capacity(BLOCK_KEY_BYTES);
        key.extend_from_slice(self.identity.as_ref());
        key.extend_from_slice(&block.to_le_bytes());
        key
    }

    async fn load_block(&self, block: u64) -> VortexResult<Bytes> {
        let block_bytes = self.cache.options.block_bytes as u64;
        let offset = block * block_bytes;
        let length = usize::try_from((self.size - offset).min(block_bytes))?;
        let key = self.block_key(block);
        self.cache
            .in_flight
            .call(key.clone(), || async {
                match self.cache.blocks.get(&key).await {
                    Ok(Some(entry)) => {
                        let data = entry.value();
                        if data.len() == length && (self.verify)(offset, data).is_ok() {
                            return Ok(data.clone());
                        }
                        self.cache.blocks.remove(&key);
                    }
                    Ok(None) => {}
                    Err(error) => {
                        tracing::debug!(%error, "Vortex tiered cache block could not be read");
                        self.cache.blocks.remove(&key);
                    }
                }
                let _request = self
                    .cache
                    .remote_requests
                    .acquire()
                    .await
                    .map_err(|e| vortex_err!("Vortex tiered read slots: {e}"))?;
                let _bytes = self
                    .cache
                    .remote_bytes
                    .acquire_many(u32::try_from(length)?)
                    .await
                    .map_err(|e| vortex_err!("Vortex tiered read budget: {e}"))?;
                let buffer = self
                    .source
                    .read_at(offset, length, Alignment::none())
                    .await?
                    .try_into_host()?
                    .await?;
                vortex_ensure!(buffer.len() == length, "Short read from the pinned object");
                (self.verify)(offset, buffer.as_slice())?;
                let data = Bytes::from_owner(buffer);
                self.cache.blocks.insert(key, data.clone());
                Ok(data)
            })
            .await
    }

    async fn read(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> VortexResult<ByteBuffer> {
        let end = offset
            .checked_add(u64::try_from(length)?)
            .ok_or_else(|| vortex_err!("Tiered read range overflow"))?;
        vortex_ensure!(
            end <= self.size && length <= self.cache.options.max_range_bytes,
            "Tiered read exceeds object size or configured range limit"
        );
        if length == 0 {
            return Ok(ByteBuffer::empty().aligned(alignment));
        }

        let block_bytes = self.cache.options.block_bytes as u64;
        let first = offset / block_bytes;
        let last = (end - 1) / block_bytes;
        if first == last {
            let data = self.load_block(first).await?;
            let start = usize::try_from(offset % block_bytes)?;
            return Ok(ByteBuffer::from(data.slice(start..start + length)).aligned(alignment));
        }

        let mut output = ByteBufferMut::zeroed_aligned(length, alignment);
        let mut pending = stream::iter(first..=last)
            .map(|block| async move {
                Ok::<_, vortex_error::VortexError>((block, self.load_block(block).await?))
            })
            .buffer_unordered(self.concurrency());
        while let Some(next) = pending.next().await {
            let (block, bytes) = next?;
            let block_start = block * block_bytes;
            let begin = offset.max(block_start);
            let limit = end.min(block_start + bytes.len() as u64);
            let start = usize::try_from(begin - offset)?;
            let from = usize::try_from(begin - block_start)?;
            let copy = usize::try_from(limit - begin)?;
            output.as_mut_slice()[start..start + copy].copy_from_slice(&bytes[from..from + copy]);
        }
        Ok(output.freeze())
    }
}

#[cfg(test)]
#[path = "tiered_read_at_tests.rs"]
mod tests;

impl VortexReadAt for TieredReadAt {
    fn uri(&self) -> Option<&Arc<str>> {
        Some(&self.uri)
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
            let data = reader.read(offset, length, alignment).await?;
            (reader.authorize)().await?;
            Ok(BufferHandle::new_host(data))
        })
        .boxed()
    }
}
