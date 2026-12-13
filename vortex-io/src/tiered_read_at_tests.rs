// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::env;
use std::num::NonZeroUsize;
use std::os::unix::fs::symlink;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;

use futures::FutureExt;
use futures::channel::oneshot;
use futures::future::BoxFuture;
use parking_lot::Mutex;
use tokio::sync::Notify;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use super::*;
use crate::read_at::read_at_bounded;

const BLOCK: usize = 4096;

fn private_tempdir() -> std::io::Result<tempfile::TempDir> {
    tempfile::Builder::new()
        .permissions(std::fs::Permissions::from_mode(0o700))
        .tempdir_in(env::temp_dir().canonicalize()?)
}

fn options() -> VortexResult<TieredReadOptions> {
    Ok(TieredReadOptions {
        memory_bytes: 4 * BLOCK,
        disk_bytes: 4 * DISK_REGION_BYTES,
        block_bytes: BLOCK,
        in_flight_bytes: 2 * BLOCK,
        max_range_bytes: 3 * BLOCK,
        concurrency: NonZeroUsize::new(2).ok_or_else(|| vortex_err!("Invalid concurrency"))?,
    })
}

struct Origin {
    bytes: ByteBuffer,
    calls: Mutex<Vec<(u64, usize)>>,
    gate: Mutex<Option<oneshot::Receiver<()>>>,
    entered: Arc<Notify>,
    authorized: Arc<AtomicBool>,
    size_requested: AtomicBool,
    corrupt: AtomicBool,
    detach: AtomicBool,
    concurrency: usize,
    read_limit: Option<NonZeroUsize>,
}

impl Origin {
    fn new() -> Arc<Self> {
        Self::with_concurrency(2)
    }

    fn with_concurrency(concurrency: usize) -> Arc<Self> {
        Self::with_limits(concurrency, None)
    }

    fn with_limits(concurrency: usize, read_limit: Option<NonZeroUsize>) -> Arc<Self> {
        let bytes: Vec<_> = (0..2 * BLOCK + 17)
            .map(|index| u8::try_from(index % 251).expect("bounded byte"))
            .collect();
        Arc::new(Self {
            bytes: ByteBuffer::from(bytes),
            calls: Mutex::default(),
            gate: Mutex::default(),
            entered: Arc::new(Notify::new()),
            authorized: Arc::new(AtomicBool::new(true)),
            size_requested: AtomicBool::new(false),
            corrupt: AtomicBool::new(false),
            detach: AtomicBool::new(false),
            concurrency,
            read_limit,
        })
    }

    fn attach(
        self: &Arc<Self>,
        cache: &Arc<TieredReadCache>,
        scope: &'static str,
        version: &'static str,
    ) -> VortexResult<TieredReadAt> {
        let (object, verify) = self.attachment(scope, version)?;
        cache.reader(object, Arc::clone(self) as Arc<dyn VortexReadAt>, verify)
    }

    fn attach_with_entry_size(
        self: &Arc<Self>,
        cache: &Arc<TieredReadCache>,
        scope: &'static str,
        version: &'static str,
        entry_bytes: usize,
    ) -> VortexResult<TieredReadAt> {
        let (object, verify) = self.attachment(scope, version)?;
        cache.reader_with_entry_size(
            object,
            Arc::clone(self) as Arc<dyn VortexReadAt>,
            verify,
            entry_bytes,
        )
    }

    fn attachment(
        &self,
        scope: &'static str,
        version: &'static str,
    ) -> VortexResult<(TieredObject, Arc<BlockVerifier>)> {
        let expected = self.bytes.clone();
        let authorized = Arc::clone(&self.authorized);
        Ok((
            TieredObject {
                access: TieredReadScope::new(
                    scope.into(),
                    Arc::new(move || {
                        let result = if authorized.load(Ordering::Acquire) {
                            Ok(())
                        } else {
                            Err(vortex_err!("Fixture read view revoked"))
                        };
                        future::ready(result).boxed()
                    }),
                )?,
                versioned_uri: version.into(),
                integrity: "test-content".into(),
                size: self.bytes.len() as u64,
            },
            Arc::new(move |offset, data| {
                let offset = usize::try_from(offset)?;
                vortex_ensure!(
                    offset % BLOCK == 0
                        && data.len() == BLOCK.min(expected.len().saturating_sub(offset)),
                    "Unexpected verification boundary"
                );
                vortex_ensure!(
                    expected.as_slice().get(offset..offset + data.len()) == Some(data),
                    "Unexpected verified block bytes"
                );
                Ok(())
            }),
        ))
    }
}

impl VortexReadAt for Origin {
    fn max_read_size(&self) -> Option<NonZeroUsize> {
        self.read_limit
    }
    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        self.size_requested.store(true, Ordering::Release);
        self.bytes.size()
    }

    fn concurrency(&self) -> usize {
        self.concurrency
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        assert!(self.read_limit.is_none_or(|limit| length <= limit.get()));
        let corrupt = self.corrupt.load(Ordering::Acquire);
        let read = self.bytes.read_at(offset, length, alignment);
        let gate = self.gate.lock().take();
        self.calls.lock().push((offset, length));
        let started = Arc::clone(&self.entered);
        let read = async move {
            if let Some(gate) = gate {
                started.notify_one();
                gate.await.map_err(|_| vortex_err!("Test origin closed"))?;
            }
            let buffer = read.await?;
            if corrupt && offset < BLOCK as u64 && offset + length as u64 > BLOCK as u64 {
                let mut bytes = buffer.try_into_host()?.await?.as_slice().to_vec();
                bytes[usize::try_from(BLOCK as u64 - offset)?] ^= 1;
                return Ok(BufferHandle::new_host(
                    ByteBuffer::from(bytes).aligned(alignment),
                ));
            }
            Ok(buffer)
        };
        if self.detach.load(Ordering::Acquire) {
            let task = tokio::spawn(read);
            return async move {
                task.await
                    .map_err(|error| vortex_err!("Fixture origin task: {error}"))?
            }
            .boxed();
        }
        read.boxed()
    }
}

#[tokio::test]
async fn dropping_cache_retains_the_directory_until_disk_close_finishes() -> VortexResult<()> {
    for cancel_close in [false, true] {
        let dir = private_tempdir()?;
        let options = options()?;
        let cache = Arc::new(TieredReadCache::open(dir.path(), options).await?);
        let source = Origin::new();
        let reader = source.attach(&cache, "fixture", "obj?v=1")?;
        reader.read_at(0, 2 * BLOCK, Alignment::none()).await?;
        drop(reader);
        let owner = Arc::into_inner(cache).ok_or_else(|| vortex_err!("Outstanding reader"))?;
        let contender = File::open(dir.path().join("owner.lock"))?;
        if cancel_close {
            let mut closing = Box::pin(owner.close());
            assert!(futures::poll!(&mut closing).is_pending());
            drop(closing);
        } else {
            drop(owner);
        }
        assert!(matches!(
            contender.try_lock(),
            Err(std::fs::TryLockError::WouldBlock)
        ));
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match contender.try_lock() {
                    Ok(()) => return Ok(()),
                    Err(std::fs::TryLockError::WouldBlock) => {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    Err(error) => return Err(vortex_err!("Could not obtain cache lock: {error}")),
                }
            }
        })
        .await
        .map_err(|e| vortex_err!("Cache shutdown did not release the directory: {e}"))??;
        drop(contender);

        let reopened = Arc::new(TieredReadCache::open(dir.path(), options).await?);
        let reader = source.attach(&reopened, "fixture", "obj?v=1")?;
        reader.read_at(0, 2 * BLOCK, Alignment::none()).await?;
        assert_eq!(*source.calls.lock(), [(0, 2 * BLOCK)]);
        drop(reader);
        Arc::into_inner(reopened)
            .ok_or_else(|| vortex_err!("Outstanding reader after reopen"))?
            .close()
            .await?;
    }
    Ok(())
}

#[tokio::test]
async fn invalid_cache_device_path_returns_an_open_error() -> VortexResult<()> {
    let dir = private_tempdir()?;
    std::fs::create_dir(dir.path().join("blocks"))?;
    assert!(TieredReadCache::open(dir.path(), options()?).await.is_err());
    let lock = File::open(dir.path().join("owner.lock"))?;
    lock.try_lock()
        .map_err(|e| vortex_err!("Failed cache open left its directory locked: {e}"))?;
    Ok(())
}

#[tokio::test]
async fn shrinking_disk_capacity_truncates_the_device() -> VortexResult<()> {
    let dir = private_tempdir()?;
    let options = options()?;
    let mut larger = options;
    larger.disk_bytes *= 2;
    let device = dir.path().join("blocks");
    TieredReadCache::open(dir.path(), larger)
        .await?
        .close()
        .await?;
    assert_eq!(device.metadata()?.len(), larger.disk_bytes as u64);
    TieredReadCache::open(dir.path(), options)
        .await?
        .close()
        .await?;
    assert_eq!(device.metadata()?.len(), options.disk_bytes as u64);
    Ok(())
}

#[tokio::test]
async fn capped_origin_accepts_batches_and_blocks_larger_than_the_cap() -> VortexResult<()> {
    let dir = private_tempdir()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options()?).await?);
    for (version, cap) in [("obj?v=1", BLOCK), ("obj?v=2", BLOCK / 2)] {
        let source = Origin::with_limits(2, NonZeroUsize::new(cap));
        let reader = source.attach(&cache, "fixture", version)?;
        let data = reader
            .read_at(0, 2 * BLOCK, Alignment::none())
            .await?
            .try_into_host()?
            .await?;
        assert_eq!(data.as_slice(), &source.bytes[..2 * BLOCK]);
        let mut calls = source.calls.lock().clone();
        calls.sort_unstable();
        assert_eq!(
            calls,
            (0..2 * BLOCK)
                .step_by(cap)
                .map(|offset| (offset as u64, cap))
                .collect::<Vec<_>>()
        );
    }
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding reader"))?
        .close()
        .await
}

#[tokio::test]
async fn invalid_allocations_and_out_of_bounds_splits_issue_no_reads() -> VortexResult<()> {
    let source = Origin::with_limits(2, NonZeroUsize::new(BLOCK));
    let overflow = read_at_bounded(source.as_ref(), 0, usize::MAX, Alignment::none()).await;
    assert!(overflow.is_err_and(|error| error.to_string().contains("host allocation limit")));
    let end = read_at_bounded(source.as_ref(), BLOCK as u64, 2 * BLOCK, Alignment::none()).await;
    assert!(end.is_err_and(|error| error.to_string().contains("exceeds the source size")));

    let dir = private_tempdir()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options()?).await?);
    let reader = source.attach(&cache, "fixture", "fixture?v=1")?;
    let large_alignment = Alignment::new(1 << (usize::BITS - 1));
    let single = reader.read_at(0, 1, large_alignment).await;
    assert!(single.is_err_and(|error| error.to_string().contains("host allocation limit")));
    let batch = reader.read_many(vec![], large_alignment, 1).await;
    assert!(batch.is_err_and(|error| error.to_string().contains("host allocation limit")));
    assert!(source.calls.lock().is_empty());
    drop(reader);
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding reader"))?
        .close()
        .await
}

#[tokio::test]
async fn nested_tiered_origins_are_rejected() -> VortexResult<()> {
    let dir = private_tempdir()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options()?).await?);
    let object = TieredObject {
        access: TieredReadScope::new("fixture".into(), Arc::new(|| future::ready(Ok(())).boxed()))?,
        versioned_uri: "fixture?v=1".into(),
        integrity: "fixture".into(),
        size: BLOCK as u64,
    };
    let reader = cache.reader(
        object.clone(),
        Arc::new(ByteBuffer::from(vec![1; BLOCK])),
        Arc::new(|_, _| Ok(())),
    )?;
    let nested = cache.reader(
        object,
        Arc::new(Compat::new(reader.clone())),
        Arc::new(|_, _| Ok(())),
    );
    assert!(nested.is_err_and(|error| error.to_string().contains("uncached range source")));
    drop(reader);
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding reader"))?
        .close()
        .await
}

#[tokio::test]
async fn storage_is_private_and_shared_directories_are_rejected() -> VortexResult<()> {
    let root = private_tempdir()?;
    let dir = root.path().join("new-cache");
    TieredReadCache::open(&dir, options()?)
        .await?
        .close()
        .await?;
    assert_eq!(dir.metadata()?.permissions().mode() & 0o777, 0o700);
    for path in ["owner.lock", "blocks"] {
        assert_eq!(
            dir.join(path).metadata()?.permissions().mode() & 0o777,
            0o600
        );
    }
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755))?;
    let reopen = TieredReadCache::open(&dir, options()?).await;
    assert!(reopen.is_err_and(|error| error.to_string().contains("private to its owner")));
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
    let device = dir.join("blocks");
    std::fs::set_permissions(&device, std::fs::Permissions::from_mode(0o640))?;
    let reopen = TieredReadCache::open(&dir, options()?).await;
    assert!(reopen.is_err_and(|error| error.to_string().contains("private regular file")));

    std::fs::remove_file(&device)?;
    let target = root.path().join("outside");
    std::fs::write(&target, b"unrelated file")?;
    symlink(&target, &device)?;
    let reopen = TieredReadCache::open(&dir, options()?).await;
    assert!(reopen.is_err_and(|error| error.to_string().contains("Cannot open Vortex cache file")));
    assert_eq!(std::fs::read(target)?, b"unrelated file");

    let shared = root.path().join("shared");
    std::fs::create_dir(&shared)?;
    std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o777))?;
    let unsafe_path = shared.join("cache");
    let opened = TieredReadCache::open(&unsafe_path, options()?).await;
    assert!(opened.is_err_and(|error| error.to_string().contains("owner-managed ancestor")));
    assert!(!unsafe_path.exists());

    let alias = root.path().join("alias");
    symlink(root.path(), &alias)?;
    let opened = TieredReadCache::open(&alias.join("cache"), options()?).await;
    assert!(opened.is_err_and(|error| error.to_string().contains("owner-managed ancestor")));
    Ok(())
}

#[tokio::test]
async fn cached_block_does_not_keep_a_larger_origin_allocation_alive() -> VortexResult<()> {
    let dir = private_tempdir()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options()?).await?);
    let owner: Arc<[u8]> = vec![42; 16 * BLOCK].into();
    let owner_ref = Arc::downgrade(&owner);
    let size = owner.len() as u64;
    let source = Arc::new(ByteBuffer::from(Bytes::from_owner(owner)));
    let reader = cache.reader(
        TieredObject {
            access: TieredReadScope::new(
                "fixture".into(),
                Arc::new(|| future::ready(Ok(())).boxed()),
            )?,
            versioned_uri: "fixture?v=1".into(),
            integrity: "fixture".into(),
            size,
        },
        source,
        Arc::new(|_, _| Ok(())),
    )?;
    reader.read_at(0, 1, Alignment::none()).await?;
    drop(reader);
    assert!(owner_ref.upgrade().is_none());
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding reader"))?
        .close()
        .await
}

#[tokio::test]
async fn cancelled_read_holds_node_permits_until_source_io_settles() -> VortexResult<()> {
    let dir = private_tempdir()?;
    let mut config = options()?;
    config.concurrency = NonZeroUsize::MIN;
    config.in_flight_bytes = BLOCK;
    let cache = Arc::new(TieredReadCache::open(dir.path(), config).await?);
    let source = Origin::new();
    source.detach.store(true, Ordering::Release);
    let reader = source.attach(&cache, "shared", "obj?v=1")?;
    let (release, gate) = oneshot::channel();
    *source.gate.lock() = Some(gate);
    let mut first = reader.read_at(0, 1, Alignment::none());
    tokio::select! {
        result = &mut first => vortex_error::vortex_bail!("Finished origin before gate: {result:?}"),
        () = source.entered.notified() => {}
    }
    drop(first);
    let mut second = reader.read_at(BLOCK as u64, 1, Alignment::none());
    let pending = tokio::time::timeout(Duration::from_millis(20), &mut second).await;
    assert!(pending.is_err());
    assert_eq!(*source.calls.lock(), [(0, BLOCK)]);
    release
        .send(())
        .map_err(|()| vortex_err!("Origin dropped"))?;
    tokio::time::timeout(Duration::from_secs(5), second)
        .await
        .map_err(|e| vortex_err!("Queued read stalled: {e}"))??;
    assert_eq!(*source.calls.lock(), [(0, BLOCK), (BLOCK as u64, BLOCK)]);
    drop(reader);
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding reader"))?
        .close()
        .await
}

#[tokio::test]
async fn disjoint_reads_share_the_origin_limit_across_attachments() -> VortexResult<()> {
    let dir = private_tempdir()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options()?).await?);
    let source = Origin::with_concurrency(1);
    let reader = source.attach(&cache, "shared", "obj?v=1")?;
    let other = source.attach(&cache, "other-view", "obj?v=1")?;
    let (release, gate) = oneshot::channel();
    *source.gate.lock() = Some(gate);
    let mut first = reader.read_at(0, 1, Alignment::none());
    tokio::select! {
        result = &mut first => vortex_error::vortex_bail!("Finished origin before gate: {result:?}"),
        () = source.entered.notified() => {}
    }
    let mut second = other.read_at(BLOCK as u64, 1, Alignment::none());
    assert!(
        tokio::time::timeout(Duration::from_millis(20), &mut second)
            .await
            .is_err()
    );
    assert_eq!(*source.calls.lock(), [(0, BLOCK)]);
    release
        .send(())
        .map_err(|()| vortex_err!("Origin dropped"))?;
    // Do not poll the first caller until an unrelated read has been served.
    tokio::time::timeout(Duration::from_secs(3), second)
        .await
        .map_err(|e| vortex_err!("Parked caller blocked the next read: {e}"))??;
    first.await?;
    assert_eq!(*source.calls.lock(), [(0, BLOCK), (BLOCK as u64, BLOCK)]);
    drop(reader);
    drop(other);
    assert!(cache.sources.lock().is_empty());
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding reader"))?
        .close()
        .await
}

#[tokio::test]
async fn warm_disk_recovers_aligned_ranges_and_isolates_versions_and_scopes() -> VortexResult<()> {
    let dir = private_tempdir()?;
    let source = Origin::new();
    let options = options()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options).await?);
    assert!(TieredReadCache::open(dir.path(), options).await.is_err());
    let first = source.attach(&cache, "tenant-one", "obj?v=1")?;
    let from = BLOCK - 11;
    let length = BLOCK + 20;
    let check = |read: TieredReadAt| async move {
        let got = read
            .read_at(from as u64, length, Alignment::new(64))
            .await?;
        assert!(got.is_aligned_to(Alignment::new(64)));
        got.try_into_host()?.await
    };
    let expected = &source.bytes.as_slice()[from..from + length];
    assert_eq!(check(first.clone()).await?.as_slice(), expected);
    assert_eq!(check(first.clone()).await?.as_slice(), expected);
    let mut reads = source.calls.lock().clone();
    reads.sort_unstable();
    assert_eq!(reads, [(0, 2 * BLOCK), ((2 * BLOCK) as u64, 17)]);
    drop(first);
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding cached reader"))?
        .close()
        .await?;

    let reopened = Arc::new(TieredReadCache::open(dir.path(), options).await?);
    let first = source.attach(&reopened, "tenant-one", "obj?v=1")?;
    assert_eq!(check(first.clone()).await?.as_slice(), expected);
    assert_eq!(source.calls.lock().len(), 2);
    source.authorized.store(false, Ordering::Release);
    let blocked = check(first.clone()).await;
    assert!(blocked.is_err_and(|error| error.to_string().contains("read view revoked")));
    assert_eq!(source.calls.lock().len(), 2);
    source.authorized.store(true, Ordering::Release);
    for (scope, version) in [("tenant-two", "obj?v=1"), ("tenant-one", "obj?v=2")] {
        let other = source.attach(&reopened, scope, version)?;
        assert_ne!(first.uri(), other.uri());
        other.read_at(0, 1, Alignment::none()).await?;
    }
    assert_eq!(source.calls.lock().len(), 4);
    assert!(first.read_at(u64::MAX, 2, Alignment::none()).await.is_err());
    assert!(
        first
            .read_at(source.bytes.len() as u64, 1, Alignment::none())
            .await
            .is_err()
    );
    drop(first);
    Arc::into_inner(reopened)
        .ok_or_else(|| vortex_err!("Outstanding cached reader"))?
        .close()
        .await
}

#[tokio::test]
async fn cached_blocks_split_origin_ranges() -> VortexResult<()> {
    let dir = private_tempdir()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options()?).await?);
    let source = Origin::new();
    let size = source.bytes.len();
    for (version, warm, expected) in [
        ("obj?v=1", 1, vec![(0, BLOCK), ((2 * BLOCK) as u64, 17)]),
        ("obj?v=2", 0, vec![(BLOCK as u64, BLOCK + 17)]),
    ] {
        let reader = source.attach(&cache, "fixture", version)?;
        reader
            .read_at((warm * BLOCK) as u64, 1, Alignment::none())
            .await?;
        source.calls.lock().clear();
        let data = reader
            .read_at(0, size, Alignment::none())
            .await?
            .try_into_host()?
            .await?;
        assert_eq!(data, source.bytes);
        let mut reads = source.calls.lock().clone();
        reads.sort_unstable();
        assert_eq!(reads, expected);
    }
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding cached reader"))?
        .close()
        .await
}

#[tokio::test]
async fn read_many_coalesces_aligned_blocks_and_preserves_request_order() -> VortexResult<()> {
    let dir = private_tempdir()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options()?).await?);
    let source = Origin::new();
    let alignment = Alignment::new(64);
    for (version, ranges, expected) in [
        (
            "obj?v=1",
            vec![
                ((2 * BLOCK + 2) as u64, 4),
                ((BLOCK + 13) as u64, 7),
                (1, 0),
            ],
            vec![(BLOCK as u64, BLOCK + 17)],
        ),
        (
            "obj?v=2",
            vec![((2 * BLOCK) as u64, 1), (1, 1)],
            vec![(0, BLOCK), ((2 * BLOCK) as u64, 17)],
        ),
    ] {
        let reader = source.attach(&cache, "fixture", version)?;
        source.calls.lock().clear();
        let buffers = reader
            .read_many_at_size(ranges.clone(), alignment, 1, source.bytes.len() as u64)
            .await?;
        assert_eq!(buffers.len(), ranges.len());
        for (buffer, (offset, length)) in buffers.into_iter().zip(ranges) {
            assert!(buffer.is_aligned_to(alignment));
            let offset = usize::try_from(offset)?;
            assert_eq!(
                buffer.try_into_host()?.await?.as_slice(),
                &source.bytes.as_slice()[offset..offset + length]
            );
        }
        let mut calls = source.calls.lock().clone();
        calls.sort_unstable();
        assert_eq!(calls, expected);
    }
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding cached reader"))?
        .close()
        .await
}

#[tokio::test]
async fn corrupt_origin_range_publishes_none_of_its_blocks() -> VortexResult<()> {
    let dir = private_tempdir()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options()?).await?);
    let source = Origin::new();
    let reader = source.attach(&cache, "fixture", "obj?v=1")?;
    source.corrupt.store(true, Ordering::Release);
    let result = reader.read_at(0, 2 * BLOCK, Alignment::none()).await;
    assert!(result.is_err_and(|error| error.to_string().contains("Unexpected verified block")));
    source.corrupt.store(false, Ordering::Release);
    reader.read_at(0, 2 * BLOCK, Alignment::none()).await?;
    assert_eq!(*source.calls.lock(), [(0, 2 * BLOCK), (0, 2 * BLOCK)]);
    drop(reader);
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding cached reader"))?
        .close()
        .await
}

#[tokio::test]
async fn corrupt_disk_block_is_replaced_with_verified_bytes() -> VortexResult<()> {
    let dir = private_tempdir()?;
    let source = Origin::new();
    let options = options()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options).await?);
    let reader = source.attach(&cache, "fixture", "obj?v=1")?;
    let key = reader.block_key(0);
    let corrupt = Bytes::from(vec![0xff; BLOCK]);
    cache.blocks.insert(key.clone(), corrupt.clone());
    drop(reader);
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding cached reader"))?
        .close()
        .await?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options).await?);
    let found = cache
        .blocks
        .get(&key)
        .await
        .map_err(|e| vortex_err!("Fixture could not recover its disk block: {e}"))?
        .ok_or_else(|| vortex_err!("Missing corrupt fixture block"))?;
    assert_eq!(found.value(), &corrupt);
    drop(found);
    let reader = source.attach(&cache, "fixture", "obj?v=1")?;
    for _ in 0..2 {
        let actual = reader
            .read_at(0, 1, Alignment::none())
            .await?
            .try_into_host()?
            .await?;
        assert_eq!(actual.as_slice(), &source.bytes.as_slice()[..1]);
    }
    assert_eq!(*source.calls.lock(), [(0, BLOCK)]);
    drop(reader);
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding cached reader"))?
        .close()
        .await
}

#[tokio::test]
async fn concurrent_block_misses_share_work_and_the_waiter_survives_cancellation()
-> VortexResult<()> {
    let dir = private_tempdir()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options()?).await?);
    let source = Origin::new();
    for (version, cancel_first) in [("obj?v=1", false), ("obj?v=2", true)] {
        let reader = source.attach(&cache, "shared", version)?;
        let (release, gate) = oneshot::channel();
        *source.gate.lock() = Some(gate);
        let before = source.calls.lock().len();
        let mut leader = reader.read_at(0, BLOCK + 1, Alignment::none());
        tokio::select! {
            result = &mut leader => vortex_error::vortex_bail!("Initial I/O finished before the gate: {result:?}"),
            () = source.entered.notified() => {}
        }
        let mut follower = reader.read_at(BLOCK as u64 + 1, 1, Alignment::none());
        assert!(futures::poll!(&mut follower).is_pending());
        assert_eq!(source.calls.lock()[before..], [(0, 2 * BLOCK)]);
        if cancel_first {
            drop(leader);
            assert!(futures::poll!(&mut follower).is_pending());
            release
                .send(())
                .map_err(|()| vortex_err!("Origin dropped"))?;
        } else {
            release
                .send(())
                .map_err(|()| vortex_err!("Leader was dropped"))?;
            leader.await?;
        }
        tokio::time::timeout(Duration::from_secs(5), follower)
            .await
            .map_err(|e| vortex_err!("Follower stalled: {e}"))??;
        let calls = source.calls.lock();
        if cancel_first {
            assert_eq!(calls[before..], [(0, 2 * BLOCK), (BLOCK as u64, BLOCK)]);
        } else {
            assert_eq!(calls[before..], [(0, 2 * BLOCK)]);
        }
    }
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding cached reader"))?
        .close()
        .await
}

#[tokio::test]
async fn dense_entries_verify_each_block_and_recover_the_short_tail() -> VortexResult<()> {
    let dir = private_tempdir()?;
    let source = Origin::with_concurrency(1);
    let config = options()?;
    let end = 2 * BLOCK;
    for restart in [false, true] {
        let cache = Arc::new(TieredReadCache::open(dir.path(), config).await?);
        let reader = source.attach_with_entry_size(&cache, "shared", "v1", end)?;
        let fine = source.attach(&cache, "shared", "v1")?;
        assert_ne!(reader.uri(), fine.uri());
        let ranges = vec![
            (end as u64 + 3, 4),
            (BLOCK as u64 - 2, 7),
            (end as u64 - 1, 18),
        ];
        let buffers = reader
            .read_many(ranges.clone(), Alignment::new(64), 1)
            .await?;
        for (buffer, (offset, len)) in buffers.into_iter().zip(ranges) {
            let start = usize::try_from(offset)?;
            assert!(buffer.is_aligned_to(Alignment::new(64)));
            assert_eq!(
                buffer.try_into_host()?.await?.as_slice(),
                &source.bytes[start..start + len]
            );
        }
        if restart {
            assert!(source.calls.lock().is_empty());
            source.authorized.store(false, Ordering::Release);
            assert!(reader.read_at(0, 1, Alignment::none()).await.is_err());
            source.authorized.store(true, Ordering::Release);
            fine.read_at(0, 1, Alignment::none()).await?;
            assert_eq!(*source.calls.lock(), [(0, BLOCK)]);
        } else {
            assert_eq!(*source.calls.lock(), [(0, end), (end as u64, 17)]);
            source.calls.lock().clear();
        }
        drop((reader, fine));
        Arc::into_inner(cache)
            .ok_or_else(|| vortex_err!("Outstanding reader"))?
            .close()
            .await?;
    }
    Ok(())
}

#[tokio::test]
async fn dense_entry_rejects_corruption_outside_the_requested_slice() -> VortexResult<()> {
    let dir = private_tempdir()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options()?).await?);
    let source = Origin::new();
    let reader = source.attach_with_entry_size(&cache, "shared", "v1", 2 * BLOCK)?;
    source.corrupt.store(true, Ordering::Release);
    let result = reader.read_at(0, 1, Alignment::none()).await;
    assert!(result.is_err_and(|error| error.to_string().contains("Unexpected verified block")));
    source.corrupt.store(false, Ordering::Release);
    reader.read_at(0, 1, Alignment::none()).await?;
    let mut bad = source.bytes.as_slice()[..2 * BLOCK].to_vec();
    bad[BLOCK] ^= 1;
    cache.blocks.insert(reader.block_key(0), Bytes::from(bad));
    reader.read_at(0, 1, Alignment::none()).await?;
    reader.read_at(BLOCK as u64, 1, Alignment::none()).await?;
    assert_eq!(*source.calls.lock(), [(0, 2 * BLOCK); 3]);
    drop(reader);
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding reader"))?
        .close()
        .await
}

#[tokio::test]
async fn dense_entries_obey_cache_and_source_budgets() -> VortexResult<()> {
    let source = Origin::with_limits(1, NonZeroUsize::new(BLOCK));
    let dir = private_tempdir()?;
    let mut config = options()?;
    for budget in ["memory", "flight", "range"] {
        let mut small = config;
        match budget {
            "memory" => small.memory_bytes = 2 * BLOCK,
            "flight" => small.in_flight_bytes = BLOCK,
            _ => small.max_range_bytes = BLOCK,
        }
        let cache = Arc::new(TieredReadCache::open(dir.path(), small).await?);
        assert!(
            source
                .attach_with_entry_size(&cache, "test", "v1", 2 * BLOCK)
                .is_err()
        );
        Arc::into_inner(cache)
            .ok_or_else(|| vortex_err!("Outstanding reader"))?
            .close()
            .await?;
    }
    config.in_flight_bytes = 4 * BLOCK;
    let cache = Arc::new(TieredReadCache::open(dir.path(), config).await?);
    for invalid in [0, BLOCK / 2, BLOCK + 1, 3 * BLOCK, usize::MAX] {
        assert!(
            source
                .attach_with_entry_size(&cache, "test", "v1", invalid)
                .is_err()
        );
    }
    let reader = source.attach_with_entry_size(&cache, "test", "v1", 2 * BLOCK)?;
    reader.read_at(0, 1, Alignment::none()).await?;
    assert!(!source.size_requested.load(Ordering::Acquire));
    assert_eq!(*source.calls.lock(), [(0, BLOCK), (BLOCK as u64, BLOCK)]);
    drop(reader);
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding reader"))?
        .close()
        .await
}

#[tokio::test]
async fn revocation_stops_a_split_fill_before_the_next_origin_call() -> VortexResult<()> {
    let dir = private_tempdir()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options()?).await?);
    let source = Origin::with_limits(1, NonZeroUsize::new(BLOCK));
    let reader = source.attach_with_entry_size(&cache, "shared", "v1", 2 * BLOCK)?;
    let (release, gate) = oneshot::channel();
    *source.gate.lock() = Some(gate);
    let mut read = reader.read_at(0, 1, Alignment::none());
    tokio::select! {
        result = &mut read => vortex_error::vortex_bail!("Completed before revocation: {result:?}"),
        () = source.entered.notified() => {}
    }
    source.authorized.store(false, Ordering::Release);
    release
        .send(())
        .map_err(|()| vortex_err!("Origin dropped"))?;
    assert!(read.await.is_err_and(|e| e.to_string().contains("revoked")));
    assert_eq!(*source.calls.lock(), [(0, BLOCK)]);
    source.authorized.store(true, Ordering::Release);
    reader.read_at(0, 1, Alignment::none()).await?;
    assert_eq!(
        *source.calls.lock(),
        [(0, BLOCK), (0, BLOCK), (BLOCK as u64, BLOCK)]
    );
    drop(reader);
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding reader"))?
        .close()
        .await
}

#[tokio::test]
async fn cancelled_split_fill_releases_permits_without_starting_the_next_part() -> VortexResult<()>
{
    let dir = private_tempdir()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options()?).await?);
    let source = Origin::with_limits(1, NonZeroUsize::new(BLOCK));
    let reader = source.attach_with_entry_size(&cache, "shared", "v1", 2 * BLOCK)?;
    let (release, gate) = oneshot::channel();
    *source.gate.lock() = Some(gate);
    let mut abandoned = reader.read_at(0, 1, Alignment::none());
    tokio::select! {
        result = &mut abandoned => vortex_error::vortex_bail!("Completed before cancellation: {result:?}"),
        () = source.entered.notified() => {}
    }
    drop(abandoned);
    assert_eq!(cache.remote_bytes.available_permits(), BLOCK);
    release
        .send(())
        .map_err(|()| vortex_err!("Origin dropped"))?;
    // This read uses the same single-slot source, so completion proves
    // the previous fill settled without launching a second chunk.
    let tail = reader.read_at((2 * BLOCK) as u64, 1, Alignment::none());
    tokio::time::timeout(Duration::from_secs(5), tail)
        .await
        .map_err(|e| vortex_err!("Leaked permit: {e}"))??;
    assert_eq!(*source.calls.lock(), [(0, BLOCK), ((2 * BLOCK) as u64, 17)]);
    drop(reader);
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding reader"))?
        .close()
        .await
}

async fn blocked_split_check(after: usize, cancel: bool) -> VortexResult<()> {
    let dir = private_tempdir()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options()?).await?);
    let source = Origin::with_limits(1, NonZeroUsize::new(BLOCK));
    let (mut object, verify) = source.attachment("waiting", "v1")?;
    let waiting = Arc::new(Notify::new());
    let entered = Arc::clone(&waiting);
    let observed = Arc::clone(&source);
    object.access = TieredReadScope::new(
        "waiting".into(),
        Arc::new(move || {
            if observed.calls.lock().len() < after {
                return future::ready(Ok(())).boxed();
            }
            entered.notify_one();
            future::pending().boxed()
        }),
    )?;
    let reader = cache.reader_with_entry_size(
        object,
        Arc::clone(&source) as Arc<dyn VortexReadAt>,
        verify,
        2 * BLOCK,
    )?;
    let mut read = reader.read_at(0, 1, Alignment::none());
    tokio::select! {
        result = &mut read => vortex_error::vortex_bail!("Completed before cancellation: {result:?}"),
        () = waiting.notified() => {}
    }
    assert_eq!(source.calls.lock().len(), after);
    let parked = (!cancel).then_some(read);
    let other = source.attach(&cache, "independent", "v1")?;
    tokio::time::timeout(
        Duration::from_secs(3),
        other.read_at(0, 1, Alignment::none()),
    )
    .await
    .map_err(|e| vortex_err!("Leaked permit during authorization: {e}"))??;
    assert_eq!(source.calls.lock().len(), after + 1);
    drop(parked);
    drop((reader, other));
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding reader"))?
        .close()
        .await
}

#[tokio::test]
async fn cancellation_during_split_authorization_frees_the_origin_budget() -> VortexResult<()> {
    blocked_split_check(1, true).await
}

#[tokio::test]
async fn pending_intermediate_authorization_does_not_hold_the_origin_budget() -> VortexResult<()> {
    blocked_split_check(1, false).await
}

#[tokio::test]
async fn pending_final_authorization_does_not_hold_the_origin_budget() -> VortexResult<()> {
    blocked_split_check(2, false).await
}

#[tokio::test]
async fn sparse_ranges_in_the_same_entry_do_not_pin_the_full_entry() -> VortexResult<()> {
    let dir = private_tempdir()?;
    let config = TieredReadOptions {
        memory_bytes: 8 * BLOCK,
        in_flight_bytes: 4 * BLOCK,
        max_range_bytes: 4 * BLOCK,
        ..options()?
    };
    let cache = Arc::new(TieredReadCache::open(dir.path(), config).await?);
    let source = Origin::new();
    let (object, verify) = source.attachment("shared", "v1")?;
    let checks = Arc::new(AtomicUsize::new(0));
    let calls = Arc::clone(&checks);
    let reader = cache.reader_with_entry_size(
        object,
        Arc::clone(&source) as Arc<dyn VortexReadAt>,
        Arc::new(move |at, bytes| {
            calls.fetch_add(1, Ordering::Relaxed);
            verify(at, bytes)
        }),
        4 * BLOCK,
    )?;
    let data = Bytes::copy_from_slice(source.bytes.as_slice());
    cache.blocks.insert(reader.block_key(0), data.clone());
    let last = data.len() - 1;
    let results = reader
        .read_many(vec![(0, 1), (last as u64, 1)], Alignment::none(), 1)
        .await?;
    for (result, at) in results.into_iter().zip([0, last]) {
        let bytes = result.try_into_host()?.await?;
        assert_eq!(bytes.as_slice(), &data[at..=at]);
        assert_ne!(bytes.as_slice().as_ptr(), data[at..].as_ptr());
    }
    assert_eq!(checks.load(Ordering::Relaxed), data.len().div_ceil(BLOCK));
    assert!(source.calls.lock().is_empty());
    drop(reader);
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding reader"))?
        .close()
        .await
}

#[tokio::test]
async fn cancelled_last_attachment_keeps_its_source_slot_until_io_settles() -> VortexResult<()> {
    let dir = private_tempdir()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options()?).await?);
    let source = Origin::with_concurrency(1);
    let reader = source.attach(&cache, "shared", "v1")?;
    let (release, gate) = oneshot::channel();
    *source.gate.lock() = Some(gate);
    let mut abandoned = reader.read_at(0, 1, Alignment::none());
    tokio::select! {
        result = &mut abandoned => vortex_error::vortex_bail!("Completed before cancellation: {result:?}"),
        () = source.entered.notified() => {}
    }
    drop((abandoned, reader));
    let other = source.attach(&cache, "other", "v1")?;
    assert_eq!(other.source_slots.permits.available_permits(), 0);
    release
        .send(())
        .map_err(|()| vortex_err!("Origin dropped"))?;
    tokio::time::timeout(
        Duration::from_secs(3),
        other.read_at(BLOCK as u64, 1, Alignment::none()),
    )
    .await
    .map_err(|e| vortex_err!("Source did not release its slot: {e}"))??;
    drop(other);
    assert!(cache.sources.lock().is_empty());
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding reader"))?
        .close()
        .await
}
