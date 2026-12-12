// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::env;
use std::io;
#[cfg(feature = "tiered-cache")]
use std::io::Read;
use std::num::NonZeroUsize;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;
#[cfg(feature = "tiered-cache")]
use std::sync::atomic::AtomicBool;
#[cfg(feature = "tiered-cache")]
use std::sync::atomic::AtomicUsize;
#[cfg(feature = "tiered-cache")]
use std::sync::atomic::Ordering;

use bytes::Bytes;
#[cfg(feature = "tiered-cache")]
use futures::FutureExt;
#[cfg(feature = "tiered-cache")]
use futures::StreamExt;
#[cfg(feature = "tiered-cache")]
use futures::TryStreamExt;
use futures::future::BoxFuture;
use object_store::ObjectStore;
use object_store::ObjectStoreExt;
use object_store::aws::AmazonS3Builder;
use object_store::path::Path as ObjectPath;
use parking_lot::Mutex;
#[cfg(feature = "tiered-cache")]
use vortex::scan::DataSource;
#[cfg(feature = "tiered-cache")]
use vortex::scan::ScanRequest;
#[cfg(feature = "tiered-cache")]
use vortex::scan::selection::Selection;
#[cfg(feature = "tiered-cache")]
use vortex::scan::strict_sorted_buffer::StrictSortedBuffer;
#[cfg(feature = "tiered-cache")]
use vortex_array::VortexSessionExecute;
use vortex_array::buffer::BufferHandle;
#[cfg(feature = "tiered-cache")]
use vortex_array::dtype::Nullability;
#[cfg(feature = "tiered-cache")]
use vortex_array::expr::Expression;
#[cfg(feature = "tiered-cache")]
use vortex_array::expr::pack;
#[cfg(feature = "tiered-cache")]
use vortex_array::expr::stats::Precision;
#[cfg(feature = "tiered-cache")]
use vortex_array::stream::ArrayStreamExt;
use vortex_buffer::Alignment;
#[cfg(feature = "tiered-cache")]
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
#[cfg(feature = "tiered-cache")]
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
#[cfg(feature = "tiered-cache")]
use vortex_file::FileStatistics;
#[cfg(feature = "tiered-cache")]
use vortex_file::OpenOptionsSessionExt;
#[cfg(feature = "tiered-cache")]
use vortex_file::multi::MultiFileSession;
#[cfg(feature = "tiered-cache")]
use vortex_file::multi::open_cached;
#[cfg(feature = "tiered-cache")]
use vortex_file::v2::FileStatsLayoutReader;
use vortex_index::Index;
use vortex_index::IndexArtifact;
use vortex_index::IndexProvider;
use vortex_index::IndexStore;
use vortex_index::RowFilter;
use vortex_index::SearchHit;
use vortex_index::VectorSearchOptions;
use vortex_index::store::LocalIndexStore;
use vortex_io::ReadAuthorization;
use vortex_io::VortexReadAt;
use vortex_io::object_store::ObjectStoreReadAt;
use vortex_io::runtime::BlockingRuntime;
use vortex_io::runtime::tokio::TokioRuntime;
#[cfg(feature = "tiered-cache")]
use vortex_io::tiered_read_at::TieredObject;
#[cfg(feature = "tiered-cache")]
use vortex_io::tiered_read_at::TieredReadCache;
#[cfg(feature = "tiered-cache")]
use vortex_io::tiered_read_at::TieredReadOptions;
#[cfg(feature = "tiered-cache")]
use vortex_io::tiered_read_at::TieredReadScope;
#[cfg(feature = "tiered-cache")]
use vortex_layout::layouts::row_idx::row_idx;
#[cfg(feature = "tiered-cache")]
use vortex_layout::scan::layout::LayoutReaderDataSource;
#[cfg(feature = "tiered-cache")]
use vortex_layout::segments::MokaSegmentCache;
#[cfg(feature = "tiered-cache")]
use vortex_layout::segments::SegmentCache;
#[cfg(feature = "tiered-cache")]
use vortex_layout::segments::SegmentId;

use super::Control;
use super::LIMITS;
use super::filter;
use super::options;
use super::prepare;
use super::provider;
use super::session;
use super::vector;
#[cfg(feature = "tiered-cache")]
use crate::SpFreshBuildOptions;
use crate::SpFreshLimits;
use crate::SpFreshProvider;

#[cfg(feature = "tiered-cache")]
mod routing;
#[cfg(feature = "tiered-cache")]
mod static_base;

struct Trace {
    source: Arc<dyn VortexReadAt>,
    ranges: Mutex<Vec<(u64, usize)>>,
}

impl VortexReadAt for Trace {
    fn uri(&self) -> Option<&Arc<str>> {
        self.source.uri()
    }

    fn read_authorization(&self) -> Option<Arc<ReadAuthorization>> {
        self.source.read_authorization()
    }

    fn max_read_size(&self) -> Option<NonZeroUsize> {
        self.source.max_read_size()
    }

    fn uses_tiered_cache(&self) -> bool {
        self.source.uses_tiered_cache()
    }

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

#[derive(Clone, Copy)]
enum ReadMode {
    Direct,
    #[cfg(feature = "tiered-cache")]
    Tiered,
}

fn private_tempdir() -> io::Result<tempfile::TempDir> {
    tempfile::Builder::new()
        .permissions(std::fs::Permissions::from_mode(0o700))
        .tempdir_in(env::temp_dir().canonicalize()?)
}

#[cfg(feature = "tiered-cache")]
async fn close_cache(cache: Arc<TieredReadCache>) -> VortexResult<()> {
    Arc::into_inner(cache)
        .ok_or_else(|| vortex_err!("Posting index still owns the node cache"))?
        .close()
        .await
}

#[cfg(feature = "tiered-cache")]
fn cache_options() -> TieredReadOptions {
    TieredReadOptions {
        memory_bytes: 128 * 1024,
        disk_bytes: 16 * 1024 * 1024,
        block_bytes: 4096,
        in_flight_bytes: 16 * 1024,
        max_range_bytes: 16 * 1024 * 1024,
        concurrency: NonZeroUsize::MIN,
    }
}

#[cfg(feature = "tiered-cache")]
fn cached_vortex_source(
    root: &Path,
    cache: &Arc<TieredReadCache>,
    access: TieredReadScope,
) -> VortexResult<Arc<dyn VortexReadAt>> {
    let expected = ByteBuffer::from(std::fs::read(root.join("29.vortex"))?);
    let origin = Arc::new(expected.clone());
    let identity = TieredObject {
        access,
        versioned_uri: "fixture://data/29.vortex?version=1".into(),
        integrity: format!(
            "sha256:{:x}",
            base16ct::HexDisplay(
                ring::digest::digest(&ring::digest::SHA256, expected.as_slice()).as_ref(),
            )
        )
        .into(),
        size: expected.len() as u64,
    };
    Ok(Arc::new(cache.reader(
        identity,
        origin,
        Arc::new(move |offset, data| {
            let offset = usize::try_from(offset)?;
            vortex_ensure!(
                expected.as_slice().get(offset..offset + data.len()) == Some(data),
                "Vortex file range does not match its fixture"
            );
            Ok(())
        }),
    )?))
}

#[cfg(feature = "tiered-cache")]
async fn scan_vortex_file_with_same_cache(
    root: &Path,
    cache: &Arc<TieredReadCache>,
    access: TieredReadScope,
) -> VortexResult<()> {
    let session = session(TokioRuntime::current())?;
    let file = session
        .open_options()
        .open(cached_vortex_source(root, cache, access)?)
        .await?;
    let ids = (0..128u16).map(|id| 2 * id).collect::<Vec<_>>();
    let array = file.scan()?.into_array_stream()?.read_all().await?;
    vortex_array::assert_arrays_eq!(
        array,
        super::data(&ids)?,
        &mut session.create_execution_ctx()
    );
    Ok(())
}

#[cfg(feature = "tiered-cache")]
#[tokio::test]
async fn revoked_view_cannot_reopen_or_scan_cached_vortex_file() -> VortexResult<()> {
    let root = private_tempdir()?;
    let session = session(TokioRuntime::current())?.with::<MultiFileSession>();
    super::snapshot(root.path(), &session).await?;
    let mut limits = cache_options();
    limits.max_range_bytes = limits.block_bytes;
    let cache = Arc::new(TieredReadCache::open(&root.path().join("cache"), limits).await?);
    let allowed = Arc::new(AtomicBool::new(true));
    let grants = Arc::new(AtomicUsize::new(0));
    let access = TieredReadScope::new("file-fixture".into(), {
        let allowed = Arc::clone(&allowed);
        let grants = Arc::clone(&grants);
        Arc::new(move || {
            let result = if allowed.load(Ordering::Acquire) {
                Ok(())
            } else {
                Err(vortex_err!("Fixture view revoked"))
            };
            if grants.fetch_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                left.checked_sub(1)
            }) == Ok(1)
            {
                allowed.store(false, Ordering::Release);
            }
            futures::future::ready(result).boxed()
        })
    })?;
    let reader = cached_vortex_source(root.path(), &cache, access)?;
    // Supply the trusted footer so the first scan must read cold data segments on its workers.
    let footer = session
        .open_options()
        .open_buffer(ByteBuffer::from(std::fs::read(
            root.path().join("29.vortex"),
        )?))?
        .footer()
        .clone();
    let stale_file = session
        .open_options()
        .open_buffer(ByteBuffer::from(std::fs::read(
            root.path().join("11.vortex"),
        )?))?;
    let segment_cache = Arc::new(MokaSegmentCache::new(1 << 20));
    let segment_id = SegmentId::from(0u32);
    let stale_segment = stale_file
        .segment_source()
        .request(segment_id)
        .await?
        .try_into_host()?
        .await?;
    segment_cache.put(segment_id, stale_segment).await?;
    let file = session
        .open_options()
        .with_footer(footer)
        .with_segment_cache(segment_cache)
        .with_layout_reader_cache()
        .open(Arc::clone(&reader))
        .await?;
    assert!(matches!(file.data_source()?.row_count(), Precision::Absent));
    let cold = file.scan()?.into_array_stream()?.read_all().await?;
    let ids = (0..128u16).map(|id| 2 * id).collect::<Vec<_>>();
    vortex_array::assert_arrays_eq!(
        cold,
        super::data(&ids)?,
        &mut session.create_execution_ctx()
    );
    assert_eq!(
        file.scan()?
            .prepare()?
            .execute_array_stream(None)?
            .read_all()
            .await?
            .len(),
        128
    );
    let opened = open_cached(&session, Arc::clone(&reader), "file", None, &|opts| opts).await?;
    assert_eq!(opened.row_count(), 128);
    let stats = file
        .file_stats()
        .cloned()
        .unwrap_or_else(|| FileStatistics::new(Arc::from([]), Arc::from([])));
    let reader_with_stats = Arc::new(FileStatsLayoutReader::new(
        file.layout_reader()?,
        stats,
        session.clone(),
    ));
    let scoped_source = LayoutReaderDataSource::new(reader_with_stats, session.clone())
        .with_split_max_row_count(64);
    assert!(matches!(scoped_source.row_count(), Precision::Absent));
    let selected = scoped_source
        .scan(ScanRequest {
            projection: pack(
                std::iter::empty::<(&str, Expression)>(),
                Nullability::NonNullable,
            ),
            selection: Selection::IncludeByIndex(StrictSortedBuffer::try_new(Buffer::from_iter(
                [127],
            ))?),
            limit: Some(1),
            ..ScanRequest::default()
        })
        .await?;
    let selected_rows = selected
        .partitions()
        .map(|partition| partition?.execute())
        .try_flatten()
        .try_fold(0, |count, rows| async move { Ok(count + rows.len()) })
        .await?;
    assert_eq!(selected_rows, 1);
    let empty_plan = scoped_source
        .scan(ScanRequest {
            row_range: Some(0..0),
            ..ScanRequest::default()
        })
        .await?;
    assert!(matches!(empty_plan.partition_count(), Precision::Absent));
    let empty_build_tasks = file.scan()?.with_limit(0).build()?;
    let empty_prepared_tasks = file.scan()?.prepare()?.execute(Some(0..0))?;
    // Allow stream startup and the split's first check, then revoke before projection delivery.
    grants.store(2, Ordering::Release);
    let mapped = Arc::new(AtomicBool::new(false));
    let mapped_scan = file
        .scan()?
        .with_projection(row_idx().bind(file.dtype())?)
        .with_row_range(0..1)
        .map({
            let mapped = Arc::clone(&mapped);
            move |rows| {
                mapped.store(true, Ordering::Release);
                Ok(rows)
            }
        });
    let denied = mapped_scan.into_array_stream()?.read_all().await;
    assert!(denied.is_err_and(|e| e.to_string().contains("Fixture view revoked")));
    assert!(!mapped.load(Ordering::Acquire));
    let reopened = open_cached(&session, reader, "file", None, &|opts| opts).await;
    let scanned = file.scan()?.into_array_stream()?.read_all().await;
    let segment = file.segment_source().request(SegmentId::from(0u32)).await;
    let row_indices = file
        .scan()?
        .with_projection(row_idx().bind(file.dtype())?)
        .into_array_stream()?
        .read_all()
        .await;
    let rows_only = file
        .data_source()?
        .scan(ScanRequest {
            projection: pack(
                std::iter::empty::<(&str, Expression)>(),
                Nullability::NonNullable,
            ),
            ..ScanRequest::default()
        })
        .await;
    let empty = file
        .scan()?
        .with_row_range(0..0)
        .into_array_stream()?
        .read_all()
        .await;
    let empty_partitions = empty_plan.partitions().try_collect::<Vec<_>>().await;
    let empty_build = futures::future::try_join_all(empty_build_tasks).await;
    let empty_prepared = futures::future::try_join_all(empty_prepared_tasks).await;
    assert_eq!(
        [
            reopened.is_err_and(|e| e.to_string().contains("Fixture view revoked")),
            scanned.is_err_and(|e| e.to_string().contains("Fixture view revoked")),
            segment.is_err_and(|e| e.to_string().contains("Fixture view revoked")),
            row_indices.is_err_and(|e| e.to_string().contains("Fixture view revoked")),
            rows_only.is_err_and(|e| e.to_string().contains("Fixture view revoked")),
            empty.is_err_and(|e| e.to_string().contains("Fixture view revoked")),
            empty_partitions.is_err_and(|e| e.to_string().contains("Fixture view revoked")),
            empty_build.is_err_and(|e| e.to_string().contains("Fixture view revoked")),
            empty_prepared.is_err_and(|e| e.to_string().contains("Fixture view revoked")),
        ],
        [true; 9]
    );
    drop(scoped_source);
    drop(file);
    drop(opened);
    close_cache(cache).await
}

struct PostingQuery<'a> {
    root: &'a Path,
    control: &'a Control,
    posting: &'a IndexArtifact,
    metadata_bytes: u64,
    query: &'a [f32],
    opts: &'a VectorSearchOptions,
    filter: &'a RowFilter,
    expected: &'a [SearchHit],
}

impl PostingQuery<'_> {
    fn provider(&self) -> VortexResult<SpFreshProvider> {
        SpFreshProvider::try_new(
            self.root.join("scratch"),
            SpFreshLimits {
                max_materialized_bytes: self.metadata_bytes,
                ..SpFreshLimits::default()
            },
        )
    }

    async fn open(
        &self,
        provider: &SpFreshProvider,
        source: &Arc<Trace>,
    ) -> VortexResult<Arc<dyn Index>> {
        let pending = LocalIndexStore::prepare_open(
            self.root.join("store"),
            &self.control.generation,
            &self.control.snapshot,
            LIMITS,
        )?;
        let (store, metadata) = pending
            .with_external_artifact(self.posting, Arc::clone(source) as Arc<dyn VortexReadAt>)?;
        assert!(store.read(self.posting).await.is_err());
        provider.open(&metadata, store).await
    }

    async fn search(&self, index: &dyn Index) -> VortexResult<Vec<SearchHit>> {
        index
            .as_vector()
            .ok_or_else(|| vortex_err!("Remote vector index"))?
            .search(self.query, self.opts, self.filter)
            .await
    }

    async fn cold(
        &self,
        provider: &SpFreshProvider,
        traced: &Arc<Trace>,
        sound: bool,
    ) -> VortexResult<Arc<dyn Index>> {
        let index = self.open(provider, traced).await?;
        assert!(traced.ranges.lock().is_empty());
        let result = self.search(index.as_ref()).await;
        if sound {
            assert_eq!(result?, self.expected);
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
        assert!(!reads.is_empty());
        for &(offset, len) in reads.iter() {
            assert!(offset >= 4096 && len > 0 && (len as u64) < self.posting.size);
            assert!(offset + len as u64 <= self.posting.size);
        }
        Ok(index)
    }

    #[cfg(feature = "tiered-cache")]
    async fn assert_cached(&self, traced: &Arc<Trace>, sound: bool) -> VortexResult<()> {
        let cache_dir = self.root.join("node-cache");
        let options = cache_options();
        let scope = TieredReadScope::new(
            "remote-fixture".into(),
            Arc::new(|| futures::future::ready(Ok(())).boxed()),
        )?;
        let cache = Arc::new(TieredReadCache::open(&cache_dir, options).await?);
        let provider = self
            .provider()?
            .with_posting_cache(Arc::clone(&cache), scope.clone());
        let index = self.cold(&provider, traced, sound).await?;
        let cold_reads = {
            let reads = traced.ranges.lock();
            assert!(reads.iter().any(|&(_, len)| len > 4096), "{reads:?}");
            reads.len()
        };
        if sound {
            scan_vortex_file_with_same_cache(self.root, &cache, scope.clone()).await?;
            assert_eq!(self.search(index.as_ref()).await?, self.expected);
            assert_eq!(traced.ranges.lock().len(), cold_reads);
        }
        drop(index);
        drop(provider);
        close_cache(cache).await?;
        if sound {
            let reopened = Arc::new(TieredReadCache::open(&cache_dir, options).await?);
            let provider = self
                .provider()?
                .with_posting_cache(Arc::clone(&reopened), scope);
            let index = self.open(&provider, traced).await?;
            assert_eq!(self.search(index.as_ref()).await?, self.expected);
            assert_eq!(traced.ranges.lock().len(), cold_reads);
            drop(index);
            drop(provider);
            close_cache(reopened).await?;
        }
        Ok(())
    }
}

async fn query_versions(
    s3: Option<(Arc<dyn ObjectStore>, String)>,
    mode: ReadMode,
) -> VortexResult<()> {
    let root = private_tempdir()?;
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
    #[cfg(feature = "tiered-cache")]
    if matches!(mode, ReadMode::Tiered) {
        opts.backend_options =
            Bytes::from_static(br#"{"max_check":1024,"internal_results":8,"search_pages":12}"#);
    }
    let visibility = filter(&control.snapshot)?;
    let query = vector(35);
    let expected = vector_search.search(&query, &opts, &visibility).await?;
    assert_eq!(expected.len(), 1);
    drop(local_index);

    let mut corrupt = original.to_vec();
    let corrupt_from = match mode {
        ReadMode::Direct => 0,
        // Leave early pages intact so the request for later adjacent pages sees corruption.
        #[cfg(feature = "tiered-cache")]
        ReadMode::Tiered => corrupt.len() / 2,
    };
    corrupt[corrupt_from..].fill(0x5a);
    let corrupt = Bytes::from(corrupt);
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
    let trial = PostingQuery {
        root: root.path(),
        control: &control,
        posting: &object,
        metadata_bytes,
        query: &query,
        opts: &opts,
        filter: &visibility,
        expected: &expected,
    };
    for (source, sound) in [(pinned, true), (wrong, false)] {
        let traced = Arc::new(Trace {
            source,
            ranges: Mutex::new(Vec::new()),
        });
        match mode {
            ReadMode::Direct => {
                trial.cold(&trial.provider()?, &traced, sound).await?;
                assert_eq!(traced.ranges.lock().len(), 1);
            }
            #[cfg(feature = "tiered-cache")]
            ReadMode::Tiered => trial.assert_cached(&traced, sound).await?,
        }
    }
    Ok(())
}

#[tokio::test]
async fn sealed_open_reads_only_the_selected_posting_and_rejects_corruption() -> VortexResult<()> {
    query_versions(None, ReadMode::Direct).await
}

#[cfg(feature = "tiered-cache")]
#[tokio::test]
async fn revoked_view_cannot_return_a_head_only_result() -> VortexResult<()> {
    let root = private_tempdir()?;
    const HEADS: usize = 224;
    let (store, metadata, control) = super::builder::prepare_with_options(
        root.path(),
        &session(TokioRuntime::current())?,
        &SpFreshBuildOptions {
            format_version: crate::SPFRESH_FORMAT_VERSION,
            dimension: 8,
            head_count: u32::try_from(HEADS)?,
            posting_page_limit: 12,
            replicas: 1,
            rabitq: None,
        },
    )
    .await?;
    let posting = metadata
        .artifacts
        .iter()
        .find(|artifact| artifact.path == "spfresh/native/postings.bin")
        .ok_or_else(|| vortex_err!("Missing posting artifact"))?;
    let headers = store.read(posting).await?;
    let empty = headers[16..16 + HEADS * 12]
        .chunks_exact(12)
        .position(|entry| entry[6..10] == [0; 4])
        .ok_or_else(|| vortex_err!("No head without posting records"))?;
    let head_ids = metadata
        .artifacts
        .iter()
        .find(|artifact| artifact.path == "spfresh/native/head_ids.bin")
        .ok_or_else(|| vortex_err!("Missing head ID artifact"))?;
    let ids = store.read(head_ids).await?;
    let mut id_bytes = [0; 8];
    (&ids[empty * 8..][..8]).read_exact(&mut id_bytes)?;
    let id = u16::try_from(u64::from_le_bytes(id_bytes))?;
    let row = super::rows()[usize::from(id)];
    let filter = RowFilter::try_new(
        control.snapshot.clone(),
        Some([row].into()),
        Default::default(),
    )?;
    let expected = [SearchHit { row, distance: 0.0 }];
    let trial = PostingQuery {
        root: root.path(),
        control: &control,
        posting,
        metadata_bytes: metadata.artifacts.iter().map(|a| a.size).sum::<u64>() - posting.size,
        query: &vector(id),
        opts: &options(1)?,
        filter: &filter,
        expected: &expected,
    };
    let tracer = Arc::new(Trace {
        source: Arc::new(
            ObjectStoreReadAt::new(
                Arc::new(object_store::memory::InMemory::new()),
                ObjectPath::from("postings.bin"),
                TokioRuntime::current(),
            )
            .with_version(
                "s3://fixture/postings.bin"
                    .parse()
                    .map_err(|e| vortex_err!("Fixture posting URL: {e}"))?,
                "first".into(),
                posting.size,
            )?,
        ),
        ranges: Mutex::default(),
    });
    let cache = Arc::new(TieredReadCache::open(&root.path().join("cache"), cache_options()).await?);
    let allowed = Arc::new(AtomicBool::new(true));
    let access = TieredReadScope::new("fixture".into(), {
        let allowed = Arc::clone(&allowed);
        Arc::new(move || {
            let result = if allowed.load(Ordering::Acquire) {
                Ok(())
            } else {
                Err(vortex_err!("Fixture view revoked"))
            };
            futures::future::ready(result).boxed()
        })
    })?;
    let provider = trial
        .provider()?
        .with_posting_cache(Arc::clone(&cache), access.clone());
    let index = trial.open(&provider, &tracer).await?;
    let direct_source = Arc::new(Trace {
        source: Arc::new(cache.reader(
            TieredObject {
                access,
                versioned_uri: "s3://fixture/postings.bin?versionId=first".into(),
                integrity: posting.checksum.clone().into(),
                size: posting.size,
            },
            Arc::clone(&tracer.source),
            Arc::new(|_, _| {
                Err(vortex_err!(
                    "Head-only query unexpectedly fetched posting bytes"
                ))
            }),
        )?),
        ranges: Mutex::default(),
    });
    let direct = trial.open(&trial.provider()?, &direct_source).await?;
    assert_eq!(trial.search(index.as_ref()).await?, expected);
    assert_eq!(trial.search(direct.as_ref()).await?, expected);
    assert!(tracer.ranges.lock().is_empty());
    allowed.store(false, Ordering::Release);
    let revoked = trial.search(index.as_ref()).await;
    assert!(revoked.is_err_and(|error| error.to_string().contains("Fixture view revoked")));
    let revoked_direct = trial.search(direct.as_ref()).await;
    assert!(revoked_direct.is_err_and(|error| error.to_string().contains("Fixture view revoked")));
    let batch = index
        .as_vector()
        .ok_or_else(|| vortex_err!("Missing vector index"))?
        .search_batch(&[], trial.opts, trial.filter)
        .await;
    assert!(batch.is_err_and(|error| error.to_string().contains("Fixture view revoked")));
    let reopened = trial.open(&provider, &tracer).await;
    assert!(reopened.is_err_and(|error| error.to_string().contains("Fixture view revoked")));
    assert!(tracer.ranges.lock().is_empty());
    assert!(direct_source.ranges.lock().is_empty());
    drop(direct);
    drop(direct_source);
    drop(index);
    drop(provider);
    close_cache(cache).await
}

fn minio_fixture() -> VortexResult<(Arc<dyn ObjectStore>, String)> {
    let setting = |k| env::var(k).map_err(|err| vortex_err!("MinIO fixture setting {k}: {err}"));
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
    Ok((Arc::new(s3), format!("{endpoint}/{bucket}")))
}

#[tokio::test]
#[ignore = "requires an isolated versioned MinIO bucket"]
async fn minio_replacement_keeps_the_pinned_posting_version() -> VortexResult<()> {
    query_versions(Some(minio_fixture()?), ReadMode::Direct).await
}

#[cfg(feature = "tiered-cache")]
#[tokio::test]
#[ignore = "requires an isolated versioned MinIO bucket"]
async fn minio_warm_disk_has_no_posting_gets_after_cache_restart() -> VortexResult<()> {
    query_versions(Some(minio_fixture()?), ReadMode::Tiered).await
}
