// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fs;
use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use futures::FutureExt;
use object_store::GetOptions;
use object_store::ObjectStore;
use object_store::ObjectStoreExt;
use object_store::path::Path as ObjectPath;
use parking_lot::Mutex;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_index::IndexArtifact;
use vortex_index::IndexProvider;
use vortex_index::IndexStore;
use vortex_io::object_store::ObjectStoreReadAt;
use vortex_io::runtime::tokio::TokioRuntime;
use vortex_io::tiered_read_at::TieredReadCache;
use vortex_io::tiered_read_at::TieredReadScope;

use super::super::builder::prepare_multipage;
use super::super::filter;
use super::super::options;
use super::super::provider;
use super::super::session;
use super::PostingQuery;
use super::Trace;
use super::cache_options;
use super::close_cache;
use super::minio_fixture;

async fn upload(store: &dyn ObjectStore, key: &ObjectPath, data: Bytes) -> VortexResult<String> {
    store
        .put(key, data.into())
        .await?
        .version
        .ok_or_else(|| vortex_err!("Fixture bucket must enable versioning"))
}

async fn stage_metadata(
    store: &dyn ObjectStore,
    key: &ObjectPath,
    target: &Path,
    data: Bytes,
) -> VortexResult<()> {
    let len = data.len() as u64;
    let version = upload(store, key, data).await?;
    let response = store
        .get_opts(
            key,
            GetOptions {
                version: Some(version.clone()),
                ..Default::default()
            },
        )
        .await?;
    vortex_ensure!(
        response.meta.version.as_deref() == Some(version.as_str())
            && response.meta.size == len
            && response.range == (0..len),
        "Wrong version or length returned for fixture metadata"
    );
    let parent = target
        .parent()
        .ok_or_else(|| vortex_err!("Missing fixture metadata directory"))?;
    fs::create_dir_all(parent)?;
    fs::write(target, response.bytes().await?)?;
    Ok(())
}

async fn open_cache(root: &Path) -> VortexResult<Arc<TieredReadCache>> {
    let mut limits = cache_options();
    limits.in_flight_bytes = 64 * 1024;
    Ok(Arc::new(
        TieredReadCache::open(&root.join("cache"), limits).await?,
    ))
}

#[tokio::test]
#[ignore = "requires an isolated versioned MinIO bucket"]
async fn minio_static_base_reads_only_its_working_set() -> VortexResult<()> {
    let (s3, namespace) = minio_fixture()?;
    let origin = tempfile::tempdir()?;
    let query_node = super::private_tempdir()?;
    let (store, metadata, control, query) =
        prepare_multipage(origin.path(), &session(TokioRuntime::current())?).await?;
    let mut opts = options(5)?;
    opts.backend_options =
        Bytes::from_static(br#"{"max_check":1024,"internal_results":5,"search_pages":128}"#);
    let visibility = filter(&control.snapshot)?;
    let local = provider(origin.path())?
        .open(&metadata, Arc::clone(&store) as Arc<dyn IndexStore>)
        .await?;
    let expected = local
        .as_vector()
        .ok_or_else(|| vortex_err!("Local SPFresh index"))?
        .search(&query, &opts, &visibility)
        .await?;
    assert_eq!(expected.len(), 5);
    assert_eq!(expected[0].row.row_offset, 7);
    assert_eq!(expected[0].distance, 0.0);
    drop(local);

    let prefix = query_node
        .path()
        .file_name()
        .unwrap_or_default()
        .to_string_lossy();
    let generation = &control.generation.generation;
    let staged = query_node.path().join("store").join(generation);
    let origin_generation = origin.path().join("store").join(generation);
    let manifest = &control.generation.manifest;
    stage_metadata(
        s3.as_ref(),
        &ObjectPath::from(format!("{prefix}/{}", manifest.path)),
        &staged.join(&manifest.path),
        fs::read(origin_generation.join(&manifest.path))?.into(),
    )
    .await?;
    let posting = metadata
        .artifacts
        .iter()
        .find(|artifact| artifact.path == "spfresh/native/postings.bin")
        .ok_or_else(|| vortex_err!("Missing posting artifact"))?;
    let mut metadata_bytes = 0;
    for artifact in metadata.artifacts.iter().filter(|a| a.path != posting.path) {
        stage_metadata(
            s3.as_ref(),
            &ObjectPath::from(format!("{prefix}/{}", artifact.path)),
            &staged.join("artifacts").join(&artifact.path),
            store.read(artifact).await?,
        )
        .await?;
        metadata_bytes += artifact.size;
    }
    let key = ObjectPath::from(format!("{prefix}/{}", posting.path));
    let version = upload(s3.as_ref(), &key, store.read(posting).await?).await?;
    let uri = format!("{namespace}/{key}")
        .parse()
        .map_err(|e| vortex_err!("Fixture posting URL: {e}"))?;
    let source = ObjectStoreReadAt::new(s3, key, TokioRuntime::current()).with_version(
        uri,
        version,
        posting.size,
    )?;
    drop(store);
    drop(origin);
    assert!(!staged.join("artifacts").join(&posting.path).exists());

    fs::create_dir(query_node.path().join("scratch"))?;
    let traced = Arc::new(Trace {
        source: Arc::new(source),
        ranges: Mutex::default(),
    });
    let trial = PostingQuery {
        root: query_node.path(),
        control: &control,
        posting,
        metadata_bytes,
        query: &query,
        opts: &opts,
        filter: &visibility,
        expected: &expected,
    };
    let access = TieredReadScope::new(
        "static-base-fixture".into(),
        Arc::new(|| futures::future::ready(Ok(())).boxed()),
    )?;
    let cache = open_cache(trial.root).await?;
    let spfresh = trial
        .provider()?
        .with_posting_cache(Arc::clone(&cache), access.clone());
    let index = trial.open(&spfresh, &traced).await?;
    assert!(traced.ranges.lock().is_empty());
    assert_eq!(trial.search(index.as_ref()).await?, trial.expected);
    let (cold_gets, cold_bytes) = summarize_ranges(posting, &traced);
    assert_eq!(trial.search(index.as_ref()).await?, trial.expected);
    assert_eq!(traced.ranges.lock().len(), cold_gets);
    drop(index);
    drop(spfresh);
    close_cache(cache).await?;

    let cache = open_cache(trial.root).await?;
    let spfresh = trial
        .provider()?
        .with_posting_cache(Arc::clone(&cache), access);
    let index = trial.open(&spfresh, &traced).await?;
    assert_eq!(trial.search(index.as_ref()).await?, trial.expected);
    assert_eq!(traced.ranges.lock().len(), cold_gets);
    drop(index);
    drop(spfresh);
    close_cache(cache).await?;
    println!(
        "static_base rows={} metadata_get_bytes={} posting_size={} cold_posting_gets={cold_gets} cold_posting_bytes={cold_bytes} ram_hot_posting_gets=0 disk_hot_posting_gets=0",
        control.snapshot.files[0].row_count,
        metadata_bytes + manifest.size,
        posting.size,
    );
    Ok(())
}

fn summarize_ranges(posting: &IndexArtifact, trace: &Trace) -> (usize, u64) {
    let mut ranges = trace.ranges.lock().clone();
    ranges.sort_unstable();
    let bytes = ranges.iter().map(|&(_, len)| len as u64).sum::<u64>();
    assert!(bytes > 0 && bytes < posting.size / 4, "ranges {ranges:?}");
    assert!(ranges.iter().any(|&(_, length)| length > 4096));
    let mut end = 4096;
    for &(start, length) in &ranges {
        assert!(start >= end && length > 0 && length <= 64 * 1024);
        end = start + length as u64;
        assert!(end <= posting.size);
    }
    (ranges.len(), bytes)
}
