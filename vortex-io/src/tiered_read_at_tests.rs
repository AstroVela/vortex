// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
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

const BLOCK: usize = 4096;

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
}

impl Origin {
    fn new() -> Arc<Self> {
        let bytes: Vec<_> = (0..2 * BLOCK + 17)
            .map(|index| u8::try_from(index % 251).expect("bounded byte"))
            .collect();
        Arc::new(Self {
            bytes: ByteBuffer::from(bytes),
            calls: Mutex::default(),
            gate: Mutex::default(),
            entered: Arc::new(Notify::new()),
            authorized: Arc::new(AtomicBool::new(true)),
        })
    }

    fn attach(
        self: &Arc<Self>,
        cache: &Arc<TieredReadCache>,
        scope: &'static str,
        version: &'static str,
    ) -> VortexResult<TieredReadAt> {
        let expected = self.bytes.clone();
        let authorized = Arc::clone(&self.authorized);
        cache.reader(
            TieredObject {
                access: TieredReadScope::new(
                    scope.into(),
                    Arc::new(move || {
                        let result = if authorized.load(Ordering::Acquire) {
                            Ok(())
                        } else {
                            Err(vortex_err!("Fixture read view revoked"))
                        };
                        futures::future::ready(result).boxed()
                    }),
                )?,
                versioned_uri: version.into(),
                integrity: "test-content".into(),
                size: self.bytes.len() as u64,
            },
            Arc::clone(self) as Arc<dyn VortexReadAt>,
            Arc::new(move |offset, data| {
                let offset = usize::try_from(offset)?;
                vortex_ensure!(
                    expected.as_slice().get(offset..offset + data.len()) == Some(data),
                    "Unexpected verified block bytes"
                );
                Ok(())
            }),
        )
    }
}

impl VortexReadAt for Origin {
    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        self.bytes.size()
    }

    fn concurrency(&self) -> usize {
        2
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        let read = self.bytes.read_at(offset, length, alignment);
        let gate = self.gate.lock().take();
        self.calls.lock().push((offset, length));
        let started = Arc::clone(&self.entered);
        async move {
            if let Some(gate) = gate {
                started.notify_one();
                gate.await.map_err(|_| vortex_err!("Test origin closed"))?;
            }
            read.await
        }
        .boxed()
    }
}

#[tokio::test]
async fn warm_disk_recovers_aligned_ranges_and_isolates_versions_and_scopes() -> VortexResult<()> {
    let dir = tempfile::tempdir()?;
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
    assert_eq!(
        reads,
        [(0, BLOCK), (BLOCK as u64, BLOCK), ((2 * BLOCK) as u64, 17)]
    );
    drop(first);
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding cached reader"))?
        .close()
        .await?;

    let reopened = Arc::new(TieredReadCache::open(dir.path(), options).await?);
    let first = source.attach(&reopened, "tenant-one", "obj?v=1")?;
    assert_eq!(check(first.clone()).await?.as_slice(), expected);
    assert_eq!(source.calls.lock().len(), 3);
    source.authorized.store(false, Ordering::Release);
    let blocked = check(first.clone()).await;
    assert!(blocked.is_err_and(|error| error.to_string().contains("read view revoked")));
    assert_eq!(source.calls.lock().len(), 3);
    source.authorized.store(true, Ordering::Release);
    for (scope, version) in [("tenant-two", "obj?v=1"), ("tenant-one", "obj?v=2")] {
        let other = source.attach(&reopened, scope, version)?;
        assert_ne!(first.uri(), other.uri());
        other.read_at(0, 1, Alignment::none()).await?;
    }
    assert_eq!(source.calls.lock().len(), 5);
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
async fn corrupt_disk_block_is_replaced_with_verified_bytes() -> VortexResult<()> {
    let dir = tempfile::tempdir()?;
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
    let dir = tempfile::tempdir()?;
    let cache = Arc::new(TieredReadCache::open(dir.path(), options()?).await?);
    let source = Origin::new();
    for (block, cancel_first) in [(0, false), (BLOCK as u64, true)] {
        let reader = source.attach(&cache, "shared", "obj?v=1")?;
        let (release, gate) = oneshot::channel();
        *source.gate.lock() = Some(gate);
        let before = source.calls.lock().len();
        let mut leader = reader.read_at(block, 1, Alignment::none());
        tokio::select! {
            result = &mut leader => vortex_error::vortex_bail!("Initial I/O finished before the gate: {result:?}"),
            () = source.entered.notified() => {}
        }
        let mut follower = reader.read_at(block + 1, 1, Alignment::none());
        assert!(futures::poll!(&mut follower).is_pending());
        assert_eq!(source.calls.lock().len(), before + 1);
        if cancel_first {
            drop(leader);
            assert!(release.send(()).is_err());
        } else {
            release
                .send(())
                .map_err(|()| vortex_err!("Leader was dropped"))?;
            leader.await?;
        }
        tokio::time::timeout(Duration::from_secs(5), follower)
            .await
            .map_err(|e| vortex_err!("Follower stalled: {e}"))??;
        assert_eq!(
            source.calls.lock().len(),
            before + if cancel_first { 2 } else { 1 }
        );
    }
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Outstanding cached reader"))?
        .close()
        .await
}
