// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fs;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use futures::FutureExt;
use futures::future::BoxFuture;
use parking_lot::Mutex;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_index::IndexProvider;
use vortex_index::IndexStore;
use vortex_index::store::LocalIndexStore;
use vortex_index::store::LocalStoreLimits;
use vortex_io::ReadAuthorization;
use vortex_io::VortexReadAt;
use vortex_io::runtime::tokio::TokioRuntime;
use vortex_io::tiered_read_at::TieredReadCache;
use vortex_io::tiered_read_at::TieredReadScope;

use super::LIMITS;
use super::PostingQuery;
use super::Trace;
use super::cache_options;
use super::close_cache;
use super::filter;
use super::options;
use super::prepare;
use super::private_tempdir;
use super::session;
use super::vector;
use crate::SpFreshLimits;
use crate::SpFreshProvider;
use crate::SpFreshRoutingCache;

fn permission(live: &Arc<AtomicBool>) -> Arc<ReadAuthorization> {
    let live = Arc::clone(live);
    Arc::new(move || {
        let allowed = live.load(Ordering::Acquire);
        async move {
            vortex_ensure!(allowed, "Revoked posting view");
            Ok(())
        }
        .boxed()
    })
}

struct Source {
    uri: Arc<str>,
    bytes: ByteBuffer,
    live: Arc<AtomicBool>,
    revoke_on_size: bool,
}

impl VortexReadAt for Source {
    fn uri(&self) -> Option<&Arc<str>> {
        Some(&self.uri)
    }

    fn read_authorization(&self) -> Option<Arc<ReadAuthorization>> {
        Some(permission(&self.live))
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        if self.revoke_on_size {
            self.live.store(false, Ordering::Release);
        }
        self.bytes.size()
    }

    fn concurrency(&self) -> usize {
        1
    }

    fn read_at(
        &self,
        offset: u64,
        len: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        self.bytes.read_at(offset, len, alignment)
    }
}

#[tokio::test]
async fn reuse_only_verified_routing_and_rebind_each_view() -> VortexResult<()> {
    let root = private_tempdir()?;
    let root = root.path();
    let (store, metadata, control) = prepare(root, &session(TokioRuntime::current())?).await?;
    let posting = metadata
        .artifacts
        .iter()
        .find(|a| a.path == "spfresh/native/postings.bin")
        .ok_or_else(|| vortex_err!("No posting artifact"))?;
    let bytes = ByteBuffer::from(store.read(posting).await?.to_vec());
    let fixed = metadata.artifacts.iter().map(|a| a.size).sum::<u64>() - posting.size;
    let trial = PostingQuery {
        root,
        control: &control,
        posting,
        metadata_bytes: fixed,
        query: &vector(35),
        opts: &options(1)?,
        filter: &filter(&control.snapshot)?,
        expected: &[],
    };
    let blocks = Arc::new(TieredReadCache::open(&root.join("cache"), cache_options()).await?);
    let routes = Arc::new(SpFreshRoutingCache::new(fixed, 256));
    let provider = |domain: &str,
                    live: &Arc<AtomicBool>,
                    routes: &Arc<SpFreshRoutingCache>|
     -> VortexResult<_> {
        Ok(trial
            .provider()?
            .with_posting_cache(
                Arc::clone(&blocks),
                TieredReadScope::new(domain.into(), permission(live))?,
            )
            .with_routing_cache(Arc::clone(routes)))
    };
    let source = |uri: &str, live: &Arc<AtomicBool>, bytes: ByteBuffer, revoke_on_size| {
        Arc::new(Trace {
            source: Arc::new(Source {
                uri: uri.into(),
                live: Arc::clone(live),
                bytes,
                revoke_on_size,
            }),
            ranges: Mutex::default(),
        })
    };
    let leases = || fs::read_dir(root.join("scratch")).map(Iterator::count);
    let scope = Arc::new(AtomicBool::new(true));
    let old = Arc::new(AtomicBool::new(true));
    let old_view = source("v1", &old, bytes.clone(), true);
    // Losing permission after native load must leave the slot empty.
    assert!(
        trial
            .open(&provider("a", &scope, &routes)?, &old_view)
            .await
            .is_err()
    );
    assert_eq!(leases()?, 0);
    old.store(true, Ordering::Release);
    let view = source("v1", &old, bytes.clone(), false);
    for tiny in [
        SpFreshRoutingCache::new(fixed - 1, 256),
        SpFreshRoutingCache::new(fixed, 255),
    ] {
        let tiny = Arc::new(tiny);
        drop(trial.open(&provider("a", &scope, &tiny)?, &view).await?);
        assert_eq!(leases()?, 0);
    }
    // A stricter per-file store budget applies equally before and after warmup.
    let limited_open = || async {
        let pending = LocalIndexStore::prepare_open(
            root.join("store"),
            &control.generation,
            &control.snapshot,
            LocalStoreLimits {
                max_artifact_bytes: 4096,
                ..LIMITS
            },
        )?;
        let (bound, metadata) =
            pending.with_external_artifact(posting, Arc::clone(&view.source))?;
        provider("a", &scope, &routes)?.open(&metadata, bound).await
    };
    assert!(
        limited_open()
            .await
            .is_err_and(|e| e.to_string().contains("exceeds the byte limit"))
    );
    let old_index = trial.open(&provider("a", &scope, &routes)?, &view).await?;
    assert_eq!(leases()?, 1);
    assert!(
        limited_open()
            .await
            .is_err_and(|e| e.to_string().contains("exceeds the byte limit"))
    );
    old.store(false, Ordering::Release);
    assert!(trial.search(old_index.as_ref()).await.is_err());
    drop(old_index);
    let weak = Arc::downgrade(&view.source);
    drop(view);
    assert!(weak.upgrade().is_none());
    assert_eq!(leases()?, 1);

    // The staging file can disappear after verification. A miss must still require it.
    let rows = root.join("store/generation-1/artifacts/spfresh/rows.bin");
    fs::rename(&rows, root.join("saved"))?;
    let live = Arc::new(AtomicBool::new(true));
    let view = source("v1", &live, bytes.clone(), false);
    let changed = source("v2", &live, bytes.clone(), false);
    let engine = provider("a", &scope, &routes)?;
    let index = trial.open(&engine, &view).await?;
    let expected = trial.search(index.as_ref()).await?;
    assert_eq!(expected.len(), 1);
    assert!(!view.ranges.lock().is_empty());
    assert!(trial.open(&engine, &changed).await.is_err());
    assert!(
        trial
            .open(&provider("b", &scope, &routes)?, &view)
            .await
            .is_err()
    );
    let short = source("v1", &live, ByteBuffer::from(vec![0u8]), false);
    assert!(trial.open(&engine, &short).await.is_err());
    let strict = SpFreshProvider::try_new(
        root.join("scratch"),
        SpFreshLimits {
            max_rows: 255,
            ..SpFreshLimits::default()
        },
    )?
    .with_posting_cache(
        Arc::clone(&blocks),
        TieredReadScope::new("a".into(), permission(&scope))?,
    )
    .with_routing_cache(Arc::clone(&routes));
    assert!(trial.open(&strict, &view).await.is_err());
    drop(strict);
    let pending = LocalIndexStore::prepare_open(
        root.join("store"),
        &control.generation,
        &control.snapshot,
        LIMITS,
    )?;
    let (bound, mut altered) = pending.with_external_artifact(posting, Arc::clone(&view.source))?;
    altered
        .artifacts
        .iter_mut()
        .find(|a| a.path == "spfresh/rows.bin")
        .ok_or_else(|| vortex_err!("No rows"))?
        .checksum = format!("sha256:{}", "0".repeat(64));
    assert!(engine.open(&altered, bound).await.is_err());
    scope.store(false, Ordering::Release);
    assert!(trial.search(index.as_ref()).await.is_err());
    assert!(trial.open(&engine, &view).await.is_err());
    scope.store(true, Ordering::Release);

    fs::rename(root.join("saved"), &rows)?;
    let next = trial.open(&engine, &changed).await?;
    assert_eq!(leases()?, 2);
    assert_eq!(trial.search(index.as_ref()).await?, expected);
    drop(index);
    assert_eq!(leases()?, 1);
    assert_eq!(trial.search(next.as_ref()).await?, expected);
    live.store(false, Ordering::Release);
    assert!(trial.search(next.as_ref()).await.is_err());
    assert!(trial.open(&engine, &changed).await.is_err());
    drop((engine, next));
    close_cache(blocks).await?;
    drop(routes);
    assert_eq!(leases()?, 0);
    Ok(())
}
