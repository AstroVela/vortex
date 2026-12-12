// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use serde::Deserialize;
use vortex_buffer::Buffer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_err;
use vortex_index::DistanceMetric;
use vortex_index::Index;
use vortex_index::IndexArtifact;
use vortex_index::IndexBuilder;
use vortex_index::IndexMetadata;
use vortex_index::IndexProvider;
use vortex_index::IndexStore;
use vortex_index::LocalArtifactLease;
use vortex_index::LocalIndexFiles;
use vortex_index::RowAddress;
use vortex_index::RowFilter;
use vortex_index::SearchHit;
use vortex_index::SearchMode;
use vortex_index::VectorIndex;
use vortex_index::VectorSearchOptions;
use vortex_index::VectorSpec;
use vortex_io::ReadAuthorization;
#[cfg(feature = "tiered-cache")]
use vortex_io::combine_read_authorization;
#[cfg(feature = "tiered-cache")]
use vortex_io::tiered_read_at::TieredObject;
#[cfg(feature = "tiered-cache")]
use vortex_io::tiered_read_at::TieredReadCache;
#[cfg(feature = "tiered-cache")]
use vortex_io::tiered_read_at::TieredReadScope;

use crate::SPFRESH_FORMAT_VERSION;
use crate::SPFRESH_ID;
use crate::SPFRESH_RABITQ_FORMAT_VERSION;
use crate::SPFRESH_REVISION;
use crate::SpFreshBundle;
use crate::SpFreshIndexBuilder;
use crate::bundle::DESCRIPTOR;
use crate::bundle::Descriptor;
use crate::bundle::NATIVE_FILES;
use crate::bundle::ROWS;
use crate::bundle::validate_metadata;
use crate::bundle::validate_rows;
use crate::ffi::Native;
use crate::ffi::RawIndex;
use crate::posting_manifest::HASHES;
use crate::posting_manifest::PostingManifest;
use crate::posting_manifest::ROUTING;
use crate::posting_manifest::VerifiedPostings;
use crate::rabitq::QuantizedIndex;
use crate::rabitq::RaBitQErrorBound;
use crate::rabitq::SIDECAR;
use crate::validate;

#[cfg(feature = "tiered-cache")]
mod routing;
#[cfg(feature = "tiered-cache")]
pub use routing::SpFreshRoutingCache;

#[derive(Clone)]
struct Files {
    lease: Arc<dyn LocalArtifactLease>,
    rows: Arc<Vec<RowAddress>>,
    bundle: SpFreshBundle,
}

// Both this snapshot and the bound index drop native handles before their file lease.
#[derive(Clone)]
struct RawRouting {
    native: Arc<Native>,
    manifest: Arc<PostingManifest>,
    files: Files,
}

/// Explicit bounds on local copies, mapping and query work, not a total RSS limit.
#[derive(Debug, Clone, Copy)]
pub struct SpFreshLimits {
    /// Sum of all materialized artifact sizes; the store also enforces its own limits.
    pub max_materialized_bytes: u64,
    /// Maximum number of mapped native IDs. The row map occupies 16 bytes per row.
    pub max_rows: u32,
    /// Maximum vectors in one batch. Queries/results are buffered in memory.
    pub max_batch_vectors: u32,
    /// Upper bound on posting bytes for one pending raw query (pages × probes × 4096).
    pub max_posting_buffer_bytes: u64,
}

impl Default for SpFreshLimits {
    fn default() -> Self {
        Self {
            max_materialized_bytes: 1024 * 1024 * 1024,
            max_rows: 1_000_000,
            max_batch_vectors: 256,
            max_posting_buffer_bytes: 256 * 1024 * 1024,
        }
    }
}

/// Read-only native provider for pinned SPFresh static bundles.
///
/// Opening materializes and validates a private lease. Raw search runs native routing and
/// scoring on the calling worker, and awaits positional posting reads between those phases.
/// Native workspaces detach from thread-local storage before every await. Initial construction
/// is opt-in via [`Self::with_builder`].
/// The owner must qualify recall for its workload.
#[derive(Debug)]
pub struct SpFreshProvider {
    scratch_root: PathBuf,
    limits: SpFreshLimits,
    builder: Option<SpFreshIndexBuilder>,
    #[cfg(feature = "tiered-cache")]
    posting_cache: Option<(Arc<TieredReadCache>, TieredReadScope)>,
    #[cfg(feature = "tiered-cache")]
    routing_cache: Option<Arc<SpFreshRoutingCache>>,
}

impl SpFreshProvider {
    /// Configure an absolute, owner-managed scratch root and resource bounds.
    ///
    /// The local store checks symlinks and directory safety during materialization.
    pub fn try_new(scratch_root: PathBuf, limits: SpFreshLimits) -> VortexResult<Self> {
        if !scratch_root.is_absolute()
            || limits.max_rows == 0
            || limits.max_rows > i32::MAX as u32
            || limits.max_materialized_bytes == 0
            || limits.max_batch_vectors == 0
            || limits.max_posting_buffer_bytes == 0
        {
            vortex_bail!("Invalid SPFresh scratch root or limits");
        }
        Ok(Self {
            scratch_root,
            limits,
            builder: None,
            #[cfg(feature = "tiered-cache")]
            posting_cache: None,
            #[cfg(feature = "tiered-cache")]
            routing_cache: None,
        })
    }

    /// Advertise an explicitly configured, initial-build-only capability.
    pub fn with_builder(mut self, builder: SpFreshIndexBuilder) -> Self {
        self.builder = Some(builder);
        self
    }

    /// Share the node's block cache across remote postings in one access scope.
    ///
    /// Use a provider per read authorization. Open and search check that scope even
    /// when the router can answer from heads alone. The caller binds each external
    /// source to its authorized immutable version for the lifetime of the query.
    #[cfg(feature = "tiered-cache")]
    pub fn with_posting_cache(
        mut self,
        cache: Arc<TieredReadCache>,
        access: TieredReadScope,
    ) -> Self {
        self.posting_cache = Some((cache, access));
        self
    }

    /// Reuse sealed v3 routing for external postings configured with
    /// [`Self::with_posting_cache`]. The caller must supply authoritative sealed
    /// metadata and keep the private scratch root alive through the cache and
    /// all returned indexes. Each open still binds the current authorized reader.
    #[cfg(feature = "tiered-cache")]
    pub fn with_routing_cache(mut self, cache: Arc<SpFreshRoutingCache>) -> Self {
        self.routing_cache = Some(cache);
        self
    }

    fn materialize(
        &self,
        metadata: &IndexMetadata,
        local: &dyn LocalIndexFiles,
        materialized: &[IndexArtifact],
    ) -> VortexResult<Files> {
        let lease = local.materialize(
            materialized,
            &self.scratch_root,
            self.limits.max_materialized_bytes,
        )?;
        let descriptor: Descriptor =
            serde_json::from_slice(&fs::read(lease.path().join(DESCRIPTOR))?)
                .map_err(|err| vortex_err!("SPFresh descriptor: {err}"))?;
        if descriptor.format_version != metadata.backend_version
            || descriptor.rabitq.is_some()
                != (metadata.backend_version == SPFRESH_RABITQ_FORMAT_VERSION)
            || descriptor.revision != SPFRESH_REVISION
            || descriptor.value_type != "float32"
            || descriptor.metric != "squared_l2"
            || descriptor.snapshot != metadata.snapshot
            || descriptor.fields != metadata.fields
            || descriptor.covered_files != metadata.covered_files
        {
            vortex_bail!("SPFresh descriptor does not match the native format or metadata binding");
        }
        let bundle = descriptor.bundle;
        bundle.validate()?;
        if bundle.rows > self.limits.max_rows {
            vortex_bail!("SPFresh row count exceeds provider limit");
        }
        let rows = validate::mapping(&lease.path().join(ROWS), bundle.rows)?;
        validate_rows(metadata, bundle, &rows)?;
        Ok(Files {
            lease: lease.into(),
            rows: Arc::new(rows),
            bundle,
        })
    }

    fn load_routing(
        &self,
        metadata: &IndexMetadata,
        local: &dyn LocalIndexFiles,
        posting: &IndexArtifact,
        materialized: &[IndexArtifact],
    ) -> VortexResult<RawRouting> {
        let files = self.materialize(metadata, local, materialized)?;
        let bundle = files.bundle;
        let root = files.lease.path().join("spfresh/native");
        validate::head_files(&root, bundle)?;
        let routing = metadata
            .artifacts
            .iter()
            .find(|artifact| artifact.path == ROUTING)
            .ok_or_else(|| vortex_err!("Missing sealed routing artifact"))?;
        let manifest = PostingManifest::parse(
            fs::read(files.lease.path().join(HASHES))?.into(),
            posting,
            routing,
        )?;
        Ok(RawRouting {
            native: Arc::new(Native::open_routed(&root, bundle, posting.size)?),
            manifest: Arc::new(manifest),
            files,
        })
    }

    fn remote_postings(
        &self,
        source: Arc<dyn vortex_io::VortexReadAt>,
        manifest: Arc<PostingManifest>,
    ) -> VortexResult<Arc<dyn vortex_io::VortexReadAt>> {
        #[cfg(feature = "tiered-cache")]
        if let Some((cache, access)) = &self.posting_cache {
            let versioned_uri = source
                .uri()
                .cloned()
                .ok_or_else(|| vortex_err!("A cached posting source requires a versioned URI"))?;
            let identity = TieredObject {
                access: access.clone(),
                versioned_uri,
                integrity: manifest.integrity().into(),
                size: manifest.size,
            };
            return Ok(Arc::new(cache.reader(
                identity,
                source,
                Arc::new(move |offset, data| manifest.verify(offset, data)),
            )?));
        }
        Ok(Arc::new(VerifiedPostings { source, manifest }))
    }
}

#[async_trait]
impl IndexProvider for SpFreshProvider {
    fn id(&self) -> &str {
        SPFRESH_ID
    }
    fn supports_version(&self, version: u32) -> bool {
        matches!(
            version,
            SPFRESH_FORMAT_VERSION | SPFRESH_RABITQ_FORMAT_VERSION
        )
    }

    fn local_materialization_limit(&self) -> Option<u64> {
        Some(self.limits.max_materialized_bytes)
    }

    fn builder(&self) -> Option<&dyn IndexBuilder> {
        self.builder
            .as_ref()
            .map(|builder| builder as &dyn IndexBuilder)
    }

    async fn open(
        &self,
        metadata: &IndexMetadata,
        store: Arc<dyn IndexStore>,
    ) -> VortexResult<Arc<dyn Index>> {
        validate_metadata(metadata)?;
        let raw = metadata.backend_version == SPFRESH_FORMAT_VERSION;
        let posting = metadata
            .artifacts
            .iter()
            .find(|entry| entry.path == "spfresh/native/postings.bin")
            .ok_or_else(|| vortex_err!("Missing posting object"))?;
        let external = if raw {
            store.range_reader(posting)?
        } else {
            None
        };
        let read_authorization = external
            .as_ref()
            .and_then(|source| source.read_authorization());
        #[cfg(feature = "tiered-cache")]
        let read_authorization = combine_read_authorization(
            external
                .as_ref()
                .and(self.posting_cache.as_ref())
                .map(|(_, scope)| scope.read_authorization()),
            read_authorization,
        );
        authorize_query(read_authorization.as_ref()).await?;
        let _fixed_bytes = validate_inventory(metadata, self.limits, external.is_some())?;
        let local = store
            .as_local_files()
            .ok_or_else(|| vortex_err!("SPFresh requires a local-file store"))?;
        let materialized = metadata
            .artifacts
            .iter()
            .filter(|entry| external.is_none() || entry.path != posting.path)
            .cloned()
            .collect::<Vec<_>>();
        let (backend, files) = if raw {
            #[cfg(feature = "tiered-cache")]
            let slot = self.routing_slot(metadata, external.as_deref(), _fixed_bytes);
            #[cfg(feature = "tiered-cache")]
            let hit = slot.as_ref().and_then(routing::Slot::lookup);
            #[cfg(not(feature = "tiered-cache"))]
            let hit: Option<RawRouting> = None;
            #[cfg(feature = "tiered-cache")]
            let publish = slot.filter(|_| hit.is_none());
            let routing = match hit {
                Some(routing) => {
                    local.validate_materialization(
                        &materialized,
                        self.limits.max_materialized_bytes,
                    )?;
                    if routing.files.bundle.rows > self.limits.max_rows {
                        vortex_bail!("SPFresh row count exceeds provider limit");
                    }
                    routing
                }
                None => self.load_routing(metadata, local, posting, &materialized)?,
            };
            let reader = if let Some(source) = external {
                if source.size().await? != posting.size {
                    vortex_bail!("Pinned posting object has a different length");
                }
                self.remote_postings(source, Arc::clone(&routing.manifest))?
            } else {
                RawIndex::local_postings(&routing.files.lease.path().join("spfresh/native"))?
            };
            authorize_query(read_authorization.as_ref()).await?;
            #[cfg(feature = "tiered-cache")]
            if let Some(slot) = publish {
                slot.publish(&routing);
            }
            let index = RawIndex::bind(routing.native, reader, posting.size);
            (SearchBackend::Raw(index), routing.files)
        } else {
            let files = self.materialize(metadata, local, &materialized)?;
            let bundle = files.bundle;
            let root = files.lease.path().join("spfresh/native");
            validate::native_files(&root, bundle)?;
            let backend = SearchBackend::RaBitQ {
                heads: Native::open(&root, bundle)?,
                index: QuantizedIndex::open(&root, &files.lease.path().join(SIDECAR), bundle)?,
            };
            (backend, files)
        };
        let Files {
            lease,
            rows,
            bundle,
        } = files;
        let dimension = NonZeroUsize::new(bundle.dimension as usize)
            .ok_or_else(|| vortex_err!("Zero SPFresh dimension"))?;
        Ok(Arc::new(SpFreshIndex {
            backend,
            _lease: lease,
            metadata: metadata.clone(),
            bundle,
            rows,
            limits: self.limits,
            read_authorization,
            spec: VectorSpec {
                dimension,
                metric: DistanceMetric::SquaredL2,
            },
        }))
    }
}

fn validate_inventory(
    metadata: &IndexMetadata,
    limits: SpFreshLimits,
    external_postings: bool,
) -> VortexResult<u64> {
    let mut expected = NATIVE_FILES
        .iter()
        .map(|name| format!("spfresh/native/{name}"))
        .collect::<Vec<_>>();
    expected.extend([DESCRIPTOR.to_owned(), ROWS.to_owned()]);
    if metadata.backend_version == SPFRESH_RABITQ_FORMAT_VERSION {
        expected.push(SIDECAR.to_owned());
    } else {
        expected.extend([HASHES.to_owned(), ROUTING.to_owned()]);
    }
    expected.sort_unstable();
    let mut actual = metadata
        .artifacts
        .iter()
        .map(|artifact| artifact.path.clone())
        .collect::<Vec<_>>();
    actual.sort_unstable();
    if actual != expected {
        vortex_bail!("SPFresh requires exactly the closed native bundle artifact inventory");
    }
    let mut total = 0u64;
    for artifact in &metadata.artifacts {
        if external_postings && artifact.path == "spfresh/native/postings.bin" && artifact.size != 0
        {
            continue;
        }
        total = total
            .checked_add(artifact.size)
            .ok_or_else(|| vortex_err!("Artifact size overflow"))?;
        let limit = match artifact.path.as_str() {
            DESCRIPTOR => 1024 * 1024,
            ROWS => 16 + 16 * u64::from(limits.max_rows),
            _ => limits.max_materialized_bytes,
        };
        if artifact.size == 0 || artifact.size > limit {
            vortex_bail!("SPFresh artifact exceeds size limit: {}", artifact.path);
        }
    }
    if total > limits.max_materialized_bytes {
        vortex_bail!("SPFresh bundle exceeds materialization budget");
    }
    Ok(total)
}

#[derive(Debug)]
enum SearchBackend {
    Raw(RawIndex),
    RaBitQ {
        heads: Native,
        index: QuantizedIndex,
    },
}

struct SpFreshIndex {
    // Rust drops fields in declaration order: close native IO before releasing files.
    backend: SearchBackend,
    _lease: Arc<dyn LocalArtifactLease>,
    metadata: IndexMetadata,
    bundle: SpFreshBundle,
    rows: Arc<Vec<RowAddress>>,
    limits: SpFreshLimits,
    read_authorization: Option<Arc<ReadAuthorization>>,
    spec: VectorSpec,
}

impl fmt::Debug for SpFreshIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpFreshIndex")
            .field("metadata", &self.metadata)
            .finish_non_exhaustive()
    }
}

async fn authorize_query(authorize: Option<&Arc<ReadAuthorization>>) -> VortexResult<()> {
    if let Some(authorize) = authorize {
        authorize().await?;
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QueryOptions {
    max_check: u32,
    internal_results: u32,
    search_pages: u32,
    #[serde(default)]
    rabitq: Option<RaBitQErrorBound>,
}

impl SpFreshIndex {
    fn options(
        &self,
        options: &VectorSearchOptions,
        filter: &RowFilter,
    ) -> VortexResult<(u32, QueryOptions)> {
        if filter.snapshot() != &self.metadata.snapshot {
            vortex_bail!("SPFresh filter snapshot mismatch");
        }
        if options.mode != SearchMode::Approximate {
            vortex_bail!("SPFresh supports only approximate search");
        }
        if options.k.get() > 4096 {
            vortex_bail!("SPFresh k exceeds 4096");
        }
        let k = u32::try_from(options.k.get())
            .map_err(|err| vortex_err!("{err}"))?
            .min(self.bundle.rows);
        let native = if options.backend_options.is_empty() {
            QueryOptions {
                max_check: 4096,
                internal_results: k.max(64),
                search_pages: self.bundle.posting_page_limit,
                rabitq: None,
            }
        } else {
            if options.backend_options.len() > 4096 {
                vortex_bail!("SPFresh query options exceed 4096 bytes");
            }
            serde_json::from_slice(&options.backend_options)
                .map_err(|err| vortex_err!("SPFresh query options: {err}"))?
        };
        if native.internal_results < k
            || native.internal_results > 4096
            || native.max_check < native.internal_results
            || native.max_check > 1_048_576
            || native.search_pages != self.bundle.posting_page_limit
        {
            vortex_bail!("Invalid SPFresh native query options");
        }
        let raw = matches!(self.backend, SearchBackend::Raw(_));
        if native.rabitq.is_some() && raw {
            vortex_bail!("RaBitQ query options require a quantized generation");
        }
        native.rabitq.unwrap_or_default().validate()?;
        // Each selected extent fits the sealed page limit. Bound the full plan before routing.
        let pages = u64::from(self.bundle.posting_page_limit);
        if raw
            && pages * u64::from(native.internal_results) * 4096
                > self.limits.max_posting_buffer_bytes
        {
            vortex_bail!("SPFresh query exceeds posting buffer budget");
        }
        Ok((k, native))
    }

    fn validate_query(&self, query: &[f32]) -> VortexResult<()> {
        if query.len() != self.spec.dimension.get() || query.iter().any(|value| !value.is_finite())
        {
            vortex_bail!("SPFresh query must have the declared dimension and finite components");
        }
        Ok(())
    }

    async fn run(
        &self,
        queries: &[f32],
        k: u32,
        options: QueryOptions,
        filter: &RowFilter,
    ) -> VortexResult<Vec<Vec<SearchHit>>> {
        authorize_query(self.read_authorization.as_ref()).await?;
        let raw = match &self.backend {
            SearchBackend::Raw(raw) => raw,
            SearchBackend::RaBitQ { heads, index } => {
                return queries
                    .chunks_exact(self.spec.dimension.get())
                    .map(|query| {
                        let heads = heads.search_heads(
                            query,
                            options.max_check,
                            options.internal_results,
                        )?;
                        let (hits, stats) = index.search(
                            query,
                            &heads,
                            &self.rows,
                            filter,
                            k as usize,
                            options.rabitq.unwrap_or_default(),
                        )?;
                        tracing::debug!(
                            scanned_vectors = stats.scanned,
                            reranked_vectors = stats.reranked,
                            original_vector_bytes = stats.original_bytes,
                            "SPFresh RaBitQ refinement"
                        );
                        Ok(hits)
                    })
                    .collect();
            }
        };
        // Convert once per batch, using the validated native-ID -> row dictionary.
        let allowed = filter.is_restricted().then(|| {
            let mut mask = vec![0u8; self.rows.len().div_ceil(8)];
            for (id, row) in self.rows.iter().enumerate() {
                if filter.includes(*row) {
                    mask[id / 8] |= 1 << (id % 8);
                }
            }
            mask
        });
        if allowed
            .as_ref()
            .is_some_and(|mask| mask.iter().all(|byte| *byte == 0))
        {
            authorize_query(self.read_authorization.as_ref()).await?;
            return Ok(vec![Vec::new(); queries.len() / self.spec.dimension.get()]);
        }
        let results = raw
            .search_filtered(
                queries,
                k,
                options.max_check,
                options.internal_results,
                options.search_pages,
                allowed.as_deref(),
            )
            .await?
            .into_iter()
            .map(|hits| {
                let mut unique: BTreeMap<RowAddress, f32> = BTreeMap::new();
                for (id, distance) in hits {
                    let row = self
                        .rows
                        .get(id as usize)
                        .ok_or_else(|| vortex_err!("SPFresh ID outside mapping"))?;
                    if !filter.includes(*row) {
                        vortex_bail!("SPFresh returned a row outside the filter");
                    }
                    unique
                        .entry(*row)
                        .and_modify(|best| *best = best.min(distance))
                        .or_insert(distance);
                }
                let mut hits = unique
                    .into_iter()
                    .map(|(row, distance)| SearchHit { row, distance })
                    .collect::<Vec<_>>();
                hits.sort_unstable_by(|left, right| {
                    left.distance
                        .total_cmp(&right.distance)
                        .then(left.row.cmp(&right.row))
                });
                Ok(hits)
            })
            .collect::<VortexResult<_>>()?;
        authorize_query(self.read_authorization.as_ref()).await?;
        Ok(results)
    }
}

impl Index for SpFreshIndex {
    fn metadata(&self) -> &IndexMetadata {
        &self.metadata
    }
    fn as_vector(&self) -> Option<&dyn VectorIndex> {
        Some(self)
    }
}

#[async_trait]
impl VectorIndex for SpFreshIndex {
    fn spec(&self) -> VectorSpec {
        self.spec
    }
    fn supports_exact(&self) -> bool {
        false
    }
    fn supports_filter(&self) -> bool {
        true
    }

    async fn search(
        &self,
        query: &[f32],
        options: &VectorSearchOptions,
        filter: &RowFilter,
    ) -> VortexResult<Vec<SearchHit>> {
        let (k, native_options) = self.options(options, filter)?;
        self.validate_query(query)?;
        self.run(query, k, native_options, filter)
            .await?
            .pop()
            .ok_or_else(|| vortex_err!("Missing SPFresh result"))
    }

    async fn search_batch(
        &self,
        queries: &[Buffer<f32>],
        options: &VectorSearchOptions,
        filter: &RowFilter,
    ) -> VortexResult<Vec<Vec<SearchHit>>> {
        let (k, native_options) = self.options(options, filter)?;
        if queries.len() as u64 > u64::from(self.limits.max_batch_vectors) {
            vortex_bail!("SPFresh batch exceeds provider limit");
        }
        for query in queries {
            self.validate_query(query)?;
        }
        if queries.is_empty() {
            authorize_query(self.read_authorization.as_ref()).await?;
            return Ok(Vec::new());
        }
        let flat = queries
            .iter()
            .flat_map(|query| query.iter().copied())
            .collect::<Vec<_>>();
        self.run(&flat, k, native_options, filter).await
    }
}
