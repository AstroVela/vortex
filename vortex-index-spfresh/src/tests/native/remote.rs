// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use bytes::Bytes;
use futures::future::BoxFuture;
use object_store::ObjectStore;
use object_store::ObjectStoreExt;
use object_store::aws::AmazonS3Builder;
use object_store::path::Path as ObjectPath;
use parking_lot::Mutex;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_index::IndexProvider;
use vortex_index::IndexStore;
use vortex_index::store::LocalIndexStore;
use vortex_io::VortexReadAt;
use vortex_io::object_store::ObjectStoreReadAt;
use vortex_io::runtime::BlockingRuntime;
use vortex_io::runtime::tokio::TokioRuntime;

use super::LIMITS;
use super::filter;
use super::options;
use super::prepare;
use super::provider;
use super::session;
use super::vector;
use crate::SpFreshLimits;
use crate::SpFreshProvider;

struct Trace {
    source: Arc<dyn VortexReadAt>,
    ranges: Mutex<Vec<(u64, usize)>>,
}

impl VortexReadAt for Trace {
    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        self.source.size()
    }
    fn concurrency(&self) -> usize {
        self.source.concurrency()
    }
    fn read_at(
        &self,
        offset: u64,
        len: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        self.ranges.lock().push((offset, len));
        self.source.read_at(offset, len, alignment)
    }
}

async fn query_versions(s3: Option<(Arc<dyn ObjectStore>, String)>) -> VortexResult<()> {
    let root = tempfile::tempdir()?;
    let (local, metadata, control) =
        prepare(root.path(), &session(TokioRuntime::current())?).await?;
    let engine = provider(root.path())?;
    let local_index = engine
        .open(&metadata, Arc::clone(&local) as Arc<dyn IndexStore>)
        .await?;
    let object = metadata
        .artifacts
        .iter()
        .find(|a| a.path == "spfresh/native/postings.bin")
        .ok_or_else(|| vortex_err!("Missing posting artifact"))?
        .clone();
    let original = local.read(&object).await?;
    let vector_search = local_index
        .as_vector()
        .ok_or_else(|| vortex_err!("Local vector index"))?;
    let mut opts = options(1)?;
    opts.backend_options =
        Bytes::from_static(br#"{"max_check":1024,"internal_results":1,"search_pages":12}"#);
    let visibility = filter(&control.snapshot)?;
    let query = vector(35);
    let expected = vector_search.search(&query, &opts, &visibility).await?;
    assert_eq!(expected.len(), 1);
    drop(local_index);

    let corrupt = Bytes::from(vec![0x5a; original.len()]);
    let (pinned, wrong): (Arc<dyn VortexReadAt>, Arc<dyn VortexReadAt>) =
        if let Some((s3, namespace)) = s3 {
            let key = ObjectPath::from(format!(
                "{}/postings.bin",
                root.path()
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
            ));
            let first = s3
                .put(&key, original.clone().into())
                .await?
                .version
                .ok_or_else(|| vortex_err!("Bucket must enable versioning"))?;
            let second = s3
                .put(&key, corrupt.clone().into())
                .await?
                .version
                .ok_or_else(|| vortex_err!("No replacement VersionId"))?;
            assert_ne!(first, second);
            let reader =
                |version| {
                    let object_url = format!("{namespace}/{key}")
                        .parse()
                        .map_err(|err| vortex_err!("Fixture object URL: {err}"))?;
                    let adapter = TokioRuntime::from(tokio::runtime::Handle::current());
                    ObjectStoreReadAt::new(Arc::clone(&s3), key.clone(), adapter.handle())
                        .with_version(object_url, version, object.size)
                };
            (Arc::new(reader(first)?), Arc::new(reader(second)?))
        } else {
            (
                Arc::new(ByteBuffer::from(original.to_vec())),
                Arc::new(ByteBuffer::from(corrupt.to_vec())),
            )
        };
    // Force open to work solely from the sealed routing and the independent range source.
    std::fs::remove_file(
        root.path()
            .join("store/generation-1/artifacts")
            .join(&object.path),
    )?;
    let metadata_bytes = metadata
        .artifacts
        .iter()
        .filter(|entry| entry.path != object.path)
        .map(|entry| entry.size)
        .sum();
    let remote = SpFreshProvider::try_new(
        root.path().join("scratch"),
        SpFreshLimits {
            max_materialized_bytes: metadata_bytes,
            ..SpFreshLimits::default()
        },
    )?;
    for (source, sound) in [(pinned, true), (wrong, false)] {
        let traced = Arc::new(Trace {
            source,
            ranges: Mutex::new(Vec::new()),
        });
        let pending = LocalIndexStore::prepare_open(
            root.path().join("store"),
            &control.generation,
            &control.snapshot,
            LIMITS,
        )?;
        let (store, metadata) = pending
            .with_external_artifact(&object, Arc::clone(&traced) as Arc<dyn VortexReadAt>)?;
        assert!(store.read(&object).await.is_err());
        let index = remote.open(&metadata, store).await?;
        assert!(traced.ranges.lock().is_empty());
        let result = index
            .as_vector()
            .ok_or_else(|| vortex_err!("Remote vector index"))?
            .search(&query, &opts, &visibility)
            .await;
        if sound {
            assert_eq!(result?, expected);
        } else {
            let message = result
                .err()
                .ok_or_else(|| vortex_err!("Accepted corrupt page"))?
                .to_string();
            assert!(
                message.contains("posting page checksum mismatch"),
                "{message}"
            );
        }
        let reads = traced.ranges.lock();
        assert_eq!(reads.len(), 1);
        let (offset, len) = reads[0];
        assert!(offset >= 4096 && len > 0 && (len as u64) < object.size);
        assert!(offset + len as u64 <= object.size);
    }
    Ok(())
}

#[tokio::test]
async fn sealed_open_reads_only_the_selected_posting_and_rejects_corruption() -> VortexResult<()> {
    query_versions(None).await
}

#[tokio::test]
#[ignore = "requires an isolated versioned MinIO bucket"]
async fn minio_replacement_keeps_the_pinned_posting_version() -> VortexResult<()> {
    let setting =
        |k| std::env::var(k).map_err(|err| vortex_err!("MinIO fixture setting {k}: {err}"));
    let endpoint = setting("VORTEX_TEST_MINIO_ENDPOINT")?;
    let bucket = setting("VORTEX_TEST_MINIO_BUCKET")?;
    let s3 = AmazonS3Builder::new()
        .with_endpoint(&endpoint)
        .with_bucket_name(&bucket)
        .with_access_key_id(setting("VORTEX_TEST_MINIO_ACCESS_KEY")?)
        .with_secret_access_key(setting("VORTEX_TEST_MINIO_SECRET_KEY")?)
        .with_region("us-east-1")
        .with_allow_http(true)
        .build()?;
    query_versions(Some((Arc::new(s3), format!("{endpoint}/{bucket}")))).await
}
