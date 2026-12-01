# SPFresh Index Provider

Experimental static backend for `vortex-index`, with immutable readers and an
opt-in initial builder. This is not a SQL integration, an online SPFresh writer,
or a stable portable native file format.

## Build

Default features do not compile, download or link SPFresh. Native support is
explicit and currently qualified on Linux x86_64 with GCC:

```sh
# Debian/Ubuntu build prerequisites, in addition to the Vortex Rust toolchain.
sudo apt-get install cmake g++ libzstd-dev libclang-dev pkg-config
bash vortex-index-spfresh/native/build.sh
export VORTEX_SPFRESH_NATIVE="$PWD/target/spfresh-native/build"
cargo test --locked -p vortex-index-spfresh --all-features
cargo clippy --locked -p vortex-index-spfresh --all-targets --all-features -- -D warnings
```

The explicit build script fetches SPFresh/SPFresh revision
`5893eb61ee3b18610b6b00f1939be7dae1af8904`, checks it, and applies
`native/static-only.patch`. It refuses unexpected existing source changes.
Use a fresh build directory when changing the revision/patch. Cargo never fetches
native sources. The patch disables dynamic/SPDK/RocksDB branches and the external
delete-map load, makes NUMA optional, and fixes destruction of uninitialized
datasets. It selects upstream's checked synchronous posting reader (the AIO
completion path ignores read errors) and makes query-result ownership exception
safe. Float atomic accumulation during construction uses a correctly sized
OpenMP operation rather than a platform-dependent `long` cast; an ordinary native
test checks neighboring data and concurrent increments. SIMD intrinsics have
per-function ISA targets; dispatch checks CPU and OS
support without applying AVX flags to baseline code. No SPDK memory shim,
RocksDB, TBB, Boost or git submodules are needed.
K-means starts with zero cluster counts and clears center accumulators before
each initialization attempt. It saves the first sampled centers before
comparing later batch scores, which sum the sample's distances. Native CI
checks construction and querying with Memcheck, including workspace reuse and
concurrent handle lifetimes.
The upstream MIT notice is in `native/SPFresh.LICENSE`.

Core archives are PIC and a shared bridge is actually linked with no unresolved
symbols during qualification. The fixture executable is a test-only builder, not
an exposed `IndexBuilder`. Native source revision and patch fingerprints are
checked by Cargo. CMake/system dependencies are not hermetically vendored.

## Frozen Bundle Contract

Backend ID: `spfresh.static`. Backend format version: `1`.

Only unquantized Float32 squared L2, BKT heads, excluded heads, **one** local static
posting file, no deleted vectors, and no compression, posting rearrangement or
delta encoding are supported. Native IDs must be dense from zero. This uses
SPFresh's static SPANN search path, not its online incremental-update path.

The source directory passed to `import_bundle` contains:

| Name | Contents |
|---|---|
| `vectors.bin` | BKT head vectors |
| `tree.bin` | BKT search trees |
| `graph.bin` | BKT neighborhood graph |
| `deletes.bin` | BKT delete labels, with no deleted heads |
| `head_ids.bin` | Head-to-full-native-ID translation |
| `postings.bin` | Single uncompressed static posting file |

The first four normally come from SPFresh's `HeadIndex` directory; the last two
are its head-vector-ID and SSD-index outputs, renamed as above. An arbitrary
SPFresh configuration or dynamic-store checkpoint is **not** a supported import.
The producer must assert the pinned revision, format, dimension, L2 metric,
original native ID order and frozen source snapshot. Native binaries do not
reliably encode all of those semantics, so the importer cannot infer them.

All writers must be stopped throughout import. Import copies the six files into
`spfresh/native/` and writes two additional artifacts:

- `spfresh/bundle.json`: closed, versioned descriptor including the pinned
  revision, Float32/L2 shape, snapshot, field and whole-file coverage binding.
- `spfresh/rows.bin`: eight-byte `VXSFROW1` magic, little-endian u64 row count,
  then pairs of little-endian u64 file ID and u64 physical offset, in native ID
  order. This is a backend format, not a new Vortex file-format extension.

Mapping must be a bijection over **all physical rows** in the covered files.
Sparse native IDs, nullable/invalid vectors and excluded/deleted source rows
require a future format/eligibility contract. File IDs need not be contiguous.
Mapping validation takes O(rows log rows) time and O(rows) memory.

The owner calls `LocalIndexStore::seal`, retains its trusted `LocalGeneration`,
and opens the backend successfully before catalog publication. Import alone
does not open/qualify native binaries, seal or publish anything. It is usable
without the native feature. Providers advertise no builder unless explicitly
configured with `SpFreshProvider::with_builder`.

## Initial Static Build

`SpFreshIndexBuilder::try_new(scratch_root, session, limits)` implements the common
`IndexBuilder` trait. It requires the `native` feature, an existing absolute
symlink-free scratch directory, a session supporting the source encodings, and a
local-file-capable private store. The supplied metadata must match the source's
pinned snapshot, declare one top-level vector field, and have no artifacts.

Serialize `SpFreshBuildOptions` into `IndexBuildRequest.backend_options`. All
fields are required; unknown fields and versions fail:

```json
{"format_version":1,"dimension":8,"head_count":64,"posting_page_limit":12,"replicas":4}
```

This version accepts at least 64 covered rows, 32 <= head_count < rows,
1 <= dimension <= 4096, 1 <= posting_page_limit <= 4096 and 1 <= replicas <= 8.
It uses random head selection, BKT heads, one static posting file and fixed
single-threaded native construction. The metric is always squared L2. Source
batches must be non-nullable structs projecting exactly the requested field as
non-nullable FixedSizeList<Float32>, with no non-finite components. Nullable
schemas are rejected even if their current values are all valid.

The builder scans only the requested files, checks row/data alignment and full
physical coverage, and preserves scan order in the dense native-ID mapping.
Missing/deleted/duplicate rows are errors, not silently renumbered exclusions.
It constructs in a fresh private scratch directory, closes native writers,
validates native structure and coverage, and reopens the native index before
importing the closed files. If posting truncation loses any source row, the build
fails; increase head_count or posting_page_limit and retry in a fresh generation.

Successful build returns durable artifact metadata, **not** a sealed store or a
published index. The owner calls `LocalIndexStore::seal`, opens through the
provider, and publishes only against the expected snapshot. Scan/native failures
do not import artifacts. Failed imports can leave unreferenced partial artifacts;
retry in a fresh generation without overwriting existing files. Scratch is
removed on success, ordinary errors and cancellation between scan batches;
process-crash cleanup belongs to the owner.

The first builder buffers vectors and the row map in memory. Default limits are
1,000,000 rows, 256 MiB of flattened Float32 input, and 1 GiB of the six native
output files. Output size is checked after construction, before validation/import.
These are **not** native RSS or temporary-disk quotas; source batch execution,
head graphs, replica selection, temporary files and metadata need additional
resources. The builder is not out-of-core. Native build is synchronous, cannot
be interrupted by dropping an async future mid-call, and serializes with searches.

### SIFT Benchmark Fixture

The native-only `bench_sift_fixture` example converts a complete, ordered fvecs
corpus to two Vortex files and builds one sealed generation through the public
source, builder, store and provider APIs. It preserves original positional IDs
as `id`, original Float32 embeddings, and `row-ID` labels; it does not normalize
vectors or generate ground truth. The destination must be new and absolute.

```json
{
  "base": "/absolute/path/sift_base.fvecs",
  "output_dir": "/absolute/path/new-fixture",
  "rows": 1000000,
  "options": {
    "format_version": 1,
    "dimension": 128,
    "head_count": 16384,
    "posting_page_limit": 128,
    "replicas": 1
  }
}
```

```sh
cargo run --locked --release -p vortex-index-spfresh \
  --example bench_sift_fixture --features native -- fixture-config.json
```

This benchmark tool explicitly allows 512 MiB of flattened vector input so a
complete SIFT1M corpus can be measured. It does not change the production
builder's 256 MiB default, SQL factory budgets, or provider limits. Private
scratch directories are removed after construction. `index.json` is published
only after sealing and a successful provider open; `build.json` records options,
the explicit input budget, and build/seal/reopen time. Corpus conversion and
initial source pinning are outside that timer. RSS and temporary-disk use must
be measured separately.

## Open, Search And Lifetime

Register `SpFreshProvider` explicitly. It requires `IndexStore::as_local_files`
and an absolute owner-managed scratch directory. Every open materializes exactly
the eight declared, checksum-verified artifacts. It rejects missing/extra files,
descriptor/snapshot/coverage mismatches, invalid mappings, malformed dimensions,
non-finite stored vectors, invalid posting IDs and incomplete native coverage.
Binary shape checks precede native allocation.

The bridge constructs configuration internally. It never reads imported INI
files, an original source directory, external delete maps, SPDK environment
variables or dynamically named posting shards. Only fixed files exist in the
lease. The opened native handle is destroyed before its lease. Deleting the
source or canonical generation cannot change an already-open reader.

Search supports Approximate with allow/exclude filters bound to exactly the
indexed snapshot. Exact search and unknown backend options fail explicitly. k is 1..=4096 and is capped to the covered row count. Results are
deduplicated and sorted by squared distance then physical row address.
Batch search preserves query order; empty batches still validate options/filter.

Empty backend options use max_check=4096, internal_results=max(64,k), and the
bundle's page limit. Explicit JSON must specify exactly:

```json
{"max_check":4096,"internal_results":64,"search_pages":12}
```

Require k <= internal_results <= 4096, internal_results <= max_check <= 1048576,
and search_pages == the bundle page limit. Posting reads are truncated by the
bundle page limit when the index is opened; in this static path a smaller
per-query search_pages would shrink the native read buffers without reducing
IO, so values below the page limit are rejected.

At open, the static reader indexes the validated head IDs and posting
memberships by native row. The first owner of each row has the fewest posting
pages, with ties broken by head ordinal. This reverse table retains a `size_t`
offset per row plus a final offset and a 32-bit head ordinal per placement.

The allow bitmap is admitted for direct routing if it has at most `max_check`
allowed rows and their preferred owners fit within `internal_results`. For
larger preferred sets, ranked routing requires all distinct matching heads,
including replicas, to fit within `max_check`. It scores each one once and
starts with the `internal_results` preferred heads ordered by squared distance
and head ordinal. A head uses a slot when it covers a still-uncovered allowed
row. The closest remaining heads with new coverage fill the free slots, and
selected head rows reuse the cached scores. Both routes use the existing
visibility, posting-page and top-k rules. If allowed rows exceed `max_check`
or a ranked plan would score more than `max_check` heads, the query takes the
existing bounded filter-aware BKT route. Unfiltered searches use BKT.

The provider limits
materialized bytes, mapping rows, batch vectors and posting-buffer allocation
separately. Those are not a total native RSS limit or global disk quota. Each
handle costs a full artifact copy and retains its own in-memory head index,
row map, and at most one SPANN/BKT search workspace pair after a successful call.
Posting-buffer limits bound that pair's posting buffers, not its BKT/hash overhead
or the combined retained memory of all open handles.

Open/import/search are **blocking**, despite common async trait signatures.
Run them on blocking workers. The bridge serializes all native calls across
handles. Search temporarily lends the owning handle's workspace pair to the
current thread, then detaches it from upstream's shared Float32 TLS at return.
Unchanged options reuse the pair; changes to max_check or internal_results
discard it before searching, since upstream does not resize existing buffers.
Failed native searches discard borrowed workspaces. Dimension, page limit and
hash configuration cannot change on an opened handle. No global pointer-keyed
cache or worker-specific copies survive handle destruction, even on another
thread; a handle can migrate between serialized synchronous worker calls.
Posting reads are synchronous; there are no outstanding native IO tasks when a
call returns. This conservative
version favors isolation over concurrent throughput. Open and build calls still
clear their temporary upstream workspaces at both call boundaries.
Do not link another incompatible SPTAG build into the same process.

### Read-Only Posting Views

The static bridge maps the private lease's posting file with `PROT_READ` and
processes uncompressed, non-delta, non-rearranged postings directly from bounded
views. It does not copy each posting into the query's page buffer. A file-size
check before each view detects sequential truncation, preserving ordinary IO
failure behavior without touching a truncated map. The owning
native reader keeps the mapping alive until close; no view is retained in TLS,
query results or a global cache. A mapped reader's copying fallback uses those
same mapped bytes, not a second path-based open. Extent/alignment errors fail
before processing. Writable delta decoding and truth diagnostics keep copying
into their existing workspace buffers. This does not expand the frozen bundle
format contract or remove its structural/checksum validation.

`VORTEX_SPFRESH_POSTING_VIEW=0` selects the original checked synchronous file
reader for new handles; `1` or an unset variable selects posting views. Other
values fail open. This process-level qualification/rollback switch is captured
at native open, not read per query. Do not change the process environment while
other threads are opening handles. It is independent of SQL's validation mode:
strict validation remains the default, and snapshot reuse still requires an
explicit SQL opt-in.

Whole-file mappings reserve address space and touched file-backed pages count
toward RSS, even though they use the OS page cache rather than a second anonymous
copy. Materialization and posting-buffer budgets are unchanged; they are not
total RSS limits. Workspace buffers are retained for the copying fallback.
Mapping failure is an open error; select the copying reader before opening to
roll back. A posting file must not be rewritten or truncated while mapped:
`MAP_PRIVATE` is not a snapshot of mutable files, and concurrent truncation
after the size check can still fault.
The provider already requires an owner-managed, immutable private lease.

[Posting view qualification](POSTING_VIEW_BENCHMARK.md) records same-binary
SIFT100K/SIFT1M Native, Provider and prepared SQL A/B results, file-backed RSS,
copying rollback and the explicitly benchmark-only SIFT1M SQL cache budget.

Artifacts and their producer remain trusted: checksums and structural checks
are not authentication or a sandbox for upstream C++ parsers. Scratch directories
must not be changed by another same-user process while a reader is alive.
Crash-left scratch cleanup belongs to the owner, not this provider.

## Qualification

Native tests build actual indexes, compare C ABI IDs/distances to mapped provider
results, check recall against FlatIndex, and use ranked addresses to retrieve
rows from two Vortex files. They exercise independent build/read processes after
deleting original native inputs, multiple handles with changing probe counts,
lease cleanup, checksum corruption and semantic corruption with valid checksums.
Initial-builder tests cover actual multi-file Vortex input, Flat recall, ranked
take, independent build/read processes, invalid source/options, byte limits and
real multipage postings from 30,000 eight-dimensional vectors. CI runs these
ordinary tests and all-target Clippy after the pinned native build.
Native workspace tests verify actual retention and reuse, isolation between
different dimensions/page limits, increasing/decreasing capacity options with
fresh-open parity, partial-batch error cleanup, thread migration, concurrent
serialized calls, cross-thread destruction and complete workspace release.
Native posting tests verify multi-page zero-copy processing with counted view
and copying calls, exact IDs/distances against the original reader, bounded
views, nonblocking rejection of non-regular files, path replacement with an
already-owned mapping, reader cleanup/reinitialization, invalid extents and
alignment, native open-toggle parity, and writable/diagnostic copying fallback.
These are ordinary tests; no new sanitizer setup is required.
This is correctness qualification, not a large-scale latency/recall benchmark
or NVMe/SPDK qualification.

## Layered Search Benchmark

Two opt-in executables measure one query per call on an already-qualified,
frozen generation. Build native support with the command above from this
checkout, then build the benchmark-only CMake target and Rust example:

```sh
cmake --build "$VORTEX_SPFRESH_NATIVE" --target spfresh_benchmark
cargo build --locked -p vortex-index-spfresh --release \
  --example bench_provider --features native
```

`spfresh_benchmark` is excluded from the default native build. Its direct-index
accessor is compiled only into benchmark/test executables, not the production bridge. It
supports three modes on the same static index:

| Mode | Timed work |
|---|---|
| `cpp-reset` | Direct SPANN search with SPANN/BKT workspace reset at both call boundaries |
| `cpp-reuse` | Direct SPANN search retaining workspace on one fixed handle and thread |
| `bridge` | Current C bridge, including per-call configuration, serialization and handle-owned workspace reuse |

The native CLI is:

```text
spfresh_benchmark MODE NATIVE_ROOT QUERIES.f32bin ROWS K MAX_CHECK INTERNAL_RESULTS POSTING_PAGES WARMUP_ROUNDS ROUNDS OUTPUT.csv
```

`NATIVE_ROOT` contains the six imported native files. The little-endian query
file contains u32 query count, u32 dimension, then contiguous Float32 components.
Native open/close are reported separately from `steady_clock` query times. Result
allocation, search, copying and destruction are inside the timer; CSV output is
outside it. Direct modes configure the index once, whereas the bridge configures
it per call. `cpp-reuse` is a direct single-handle/thread lower bound without the
bridge's option and lifecycle guards; it is not a supported multi-handle entrypoint.

`bench_provider CONFIG.json OUTPUT.json` opens a SQL reference's generation
through `LocalIndexStore` and `SpFreshProvider`, then times public
`VectorIndex::search` calls with `Instant`. Its closed configuration contains:

```json
{"format_version":1,"reference":"/absolute/path/index.json","queries":[[0.0,1.0]],"k":10,"max_check":4096,"internal_results":64,"search_pages":256,"warmup_rounds":1,"rounds":3}
```

The dimension and page limit must match the generation. The example verifies
and materializes artifacts at open, includes Provider validation/FFI/hit mapping
in query times, and removes its private scratch after closing. It does not
perform SQL's per-execution source/store checks or fetch original rows. Stop
all writers for the entire comparison. Native IDs must be translated through
`spfresh/rows.bin`; they are not dataset IDs.

The outer `duckdb-vortex` repository's `scripts/bench_index_layers.py` reuses a
completed prepared SQL benchmark fixture, qualifies SQL's effective Float32
query inputs, runs these executables and full SQL sequentially, and checks ranked
IDs/distances and all input/artifact hashes. Match the compiler, release profile,
SDK and native cache across layers. The Vortex workspace release profile and
frame-pointer flags can differ from the outer extension's profile; default builds
are not automatically comparable. OS page caches are not evicted. These targets
do not qualify dynamic SPFresh updates, concurrent throughput or NVMe/SPDK.


## External attribute filtering

Use the existing `vortex-fts::TantivyProvider` for both text and attribute
inverted indexes. [Tantivy prefilters](../vortex-fts/README.md#tantivy-prefilters-for-vector-search)
produce complete `RowFilter` allow-lists from typed attribute predicates or
full-text queries. Pass the filter to `VectorIndex::search` or `search_batch`;
`supports_filter()` is true. Text and attributes share a Tantivy generation;
SPFresh retains a separate vector generation on the identical source snapshot.

The provider converts allowed physical addresses to a dense native-ID bitmap
once per batch, using this generation's validated `rows.bin` mapping. This takes
O(index rows × row-filter lookup) time and ceil(rows / 8) temporary bytes.
An empty intersection returns no hits after validating the request. The C ABI
borrows the bitmap only for the synchronous call. Unrestricted calls use no mask.

For the raw Float32 backend, BKT admits a head into the shortlist when its
translated head row or a member of its posting is allowed. Other centroids
can still guide tree and graph traversal. Both mapped and copying posting paths
check the row bitmap before deduplication, vector decoding and distance
calculation. A scope guard clears the borrowed row bitmap on success and failure,
including retained workspaces. `vortex_spfresh_search_filtered` takes exactly
ceil(rows / 8) bytes with unused high bits zero, or null/zero for unrestricted
search.

Tree leaves and graph neighbors share the SDK's checked-leaf counter. A filtered
search stops adding new checks at `max_check` and can still return candidates
already in the queue. Tree-center distance evaluations are separate traversal
work. Posting selection is limited to `internal_results` and the bundle's page
cap.

Native open reuses the loaded posting directory and head ID translation. It
retains one 32-bit row ID per posting record, including replicas. Each list's
offset fits in its existing directory entry. Before allocation, the loader
bounds the total entry count by the posting file size divided by the record
stride, including when file ranges overlap. One buffer sized for the largest
posting payload is used during open. During a query, eligibility checks use
the borrowed row bitmap and the members of visited heads.

Static searches retain all valid postings selected by the existing head budget.
They do not apply the nearest head's distance cutoff: a head's distance does not
bound the distance to rows in other postings, even without a filter. With a mask,
the nearest head can also be excluded. The same `internal_results`, `max_check`
and page limits still bound the search; queries may visit more postings within
them. A regression covers the unrestricted C ABI with all 64 heads inside its
unchanged budget and verifies the exact top ten for 128 offset queries.

Filtering restricts candidates in the postings reached by ANN. Selective
queries can return fewer than k hits or miss nearer matching rows in unvisited
postings. Static generations remain snapshot-bound.

The native patch changed, so build in a **new** native directory before enabling
`native`. Tests in `workspace_tests.cpp` cover mapped/copying paths, rejected
nearest neighbors, empty/singleton masks, malformed bitmap lengths and workspace
reuse. A near-head regression also excludes all head rows and allows only farther
posting rows, checking the exact top four across 64 queries with 64 head probes.
An 8,192-head fixture covers the 4,096th checked leaf, subsequent graph and tree
work, empty and posting-only masks, the 64-posting limit, and the resident member
table's file-derived bound. It also covers replacement of a redundant preferred
slot by a closer replica and admission at 4,096 and 4,097 distinct matching heads.
The Rust native tests build and reopen a real Tantivy attribute generation,
then exercise Tantivy -> row filter -> native search across multiple files whose
Tantivy document order differs from SPFresh's native ID order.

```sh
bash vortex-index-spfresh/native/build.sh /absolute/new/spfresh-filter-native
export VORTEX_SPFRESH_NATIVE=/absolute/new/spfresh-filter-native/build
cargo test -p vortex-index-spfresh --features native
cargo clippy -p vortex-index-spfresh --all-targets --all-features
```

The wide-filter recall regression reuses the sealed 30,000-row SIFT generation
and 24 query vectors at DuckLake snapshot 130, index revision 2.
[DuckLake owner-boundary fixture](https://github.com/AstroVela/ducklake/pull/116)

To extend its masks, sort the native rows by squared distance to the first
query for the clustered layout. For the dispersed layout, sort by SHA-256 of
the bytes `ranked-owner-spot-check:` followed by the four-byte little-endian
row ordinal. Break ties by ordinal for both layouts. Keep the first row per
preferred owner in each ordering independently. The regression uses the first
4,096 clustered rows at query 22, the first 512 dispersed rows at query 6, and
the first 4,096 dispersed rows at query 12, with zero-based query ordinals.
Each result must reach Recall@10 0.8 against exact scoring of the same masked
Float32 rows with 4,096 checks, 64 posting slots and 12 pages per posting.

The existing native benchmark also accepts `bridge-filter` with a final
`FILTER_STRIDE` argument: 1 allows all IDs, 10 allows every tenth ID, and 100
allows every hundredth ID. The bitmap is prepared outside the timed section.
Compare `bridge` against `bridge-filter ... 1` for all-allowed overhead, then
measure selective filters separately and evaluate filtered recall independently.
These synthetic native-ID masks are benchmark inputs, not attribute predicates.

```text
spfresh_benchmark bridge-filter NATIVE_ROOT QUERIES.f32bin ROWS K MAX_CHECK INTERNAL_RESULTS POSTING_PAGES WARMUP_ROUNDS ROUNDS OUTPUT.csv FILTER_STRIDE
```

## RaBitQ coarse search and lazy reranking (bundle version 2)

The static builder can retain the existing SPFresh BKT navigation and original
Float32 postings while adding a persisted RaBitQ sidecar. Set metadata
`backend_version` to `SPFRESH_RABITQ_FORMAT_VERSION` (2), and pass:

```json
{"format_version":2,"dimension":1536,"head_count":64,"posting_page_limit":128,"replicas":4,"rabitq":{"seed":42}}
```

The provider reads both versions. Existing version-1 bundles and build JSON keep
their behavior. The common vector API remains squared L2; f16, i8, cosine and
negative-dot source formats are not added by this change. `import_bundle` remains
a version-1 importer; use the initial builder to produce a version-2 generation.
The SQL integration must explicitly allow version 2 before it can consume it.

A version-2 generation contains the original eight artifacts plus
`spfresh/rabitq.bin`. The sidecar stores a global center, a Haar orthogonal
rotation, packed sign codes, norm/projection corrections, compact posting IDs,
head IDs and offsets into the original files. Its magic `VXSRBQ01`, shape,
reserved field, exact length, rotation, corrections, padding and routing binding
are validated on open. The complete artifact inventory is still checksum-verified
and materialized under the existing generation lease. No format or hash check is
skipped. All original files remain immutable until the reader closes.

Search runs in three stages:

1. BKT navigation returns `internal_results` head ordinals without scanning
   posting payloads. Every returned head's complete posting is considered. The
   old full-search distance-ratio posting cutoff is not used on this path.
2. Allowed native IDs from those compact lists are deduplicated. RaBitQ estimates
   squared L2 and an error radius using the correction ratio from the paper.
   Full precision rotated queries use 4-bit lookup tables; no query scalar
   quantization error is introduced. Interval upper bounds initialize a threshold,
   and lower bounds prune vectors that cannot beat it.
3. Only surviving candidates are fetched through positional reads on owned
   `vectors.bin` / `postings.bin` file descriptors. Distances accumulate from the
   original f32 values in f64, then round to the common f32 result type. The exact
   top-k heap tightens the threshold. Row-address tie ordering, exclusions,
   deduplication, empty filters and batch ordering follow the common contract.
   Missing, truncated or non-finite original vectors fail the search.

Empty backend options use **deterministic** Cauchy-Schwarz bounds with numerical
slack. They preserve the exact top-k within the probed candidate set; BKT routing
is still approximate, so `SearchMode::Exact` is rejected. To use narrower RaBitQ
confidence intervals, opt in explicitly:

```json
{"max_check":4096,"internal_results":64,"search_pages":128,"rabitq":{"kind":"probabilistic","epsilon":4.0}}
```

The probability bound scales by `min(1, epsilon / sqrt(d - 1))`; dimension 1 uses
the deterministic bound. Epsilon must be finite and positive. These are
per-comparison probabilistic bounds, not a dataset-wide recall guarantee. Tune
and measure recall before choosing this mode. Explicit
`"rabitq":{"kind":"deterministic"}` selects the conservative path. Version-1
indexes reject RaBitQ query options. `search_pages` still must match the bundle.

At 1536 dimensions the **code alone** is 192 bytes instead of 6144 bytes for f32.
Each vector additionally stores three f64 correction values and an 8-byte original
location; routing, row mapping and the shared rotation also consume space. The
original vectors are retained, including existing SPFresh replicas. This is a
query-bandwidth optimization, not 32x total-storage compression. The code buffer
is compact on disk; the initial reader uses per-vector allocations in memory.

The implementation uses Gaussian Householder reflectors to retain the Haar
rotation distribution assumed by [RaBitQ](https://arxiv.org/abs/2405.12497).
The shared rotation occupies O(d²) space and preparation costs O(d²) per vector
or query. Data codes are evaluated with O(d/4) table lookups. This portable first
implementation has no SIMD, BLAS build acceleration, parallel scatter/gather,
query quantization or asynchronous IO. Builds retain the existing input limits;
sidecar output counts toward `max_native_artifact_bytes`. Opens still copy/hash
and validate the full generation, including originals. Only steady-state
candidate refinement uses lazy original IO; cold open is not optimized.

Debug tracing emits `scanned_vectors`, `reranked_vectors` and
`original_vector_bytes` for each RaBitQ query. The byte count is logical payload
requested by positional reads, not physical disk sectors or page-cache traffic.

Neither the pruning fraction nor end-to-end speedup is guaranteed. In particular,
turbopuffer's reported <1% refinement fraction is not a benchmark result for this
backend. The standalone `rabitq` module and its tests run without native support:

```sh
cargo test -p vortex-index-spfresh --no-default-features
cargo bench -p vortex-index-spfresh --bench rabitq --no-default-features
# Linux x86_64, after the native build described above:
cargo test -p vortex-index-spfresh --all-features
```

The microbenchmark separates prepared code scoring from exact f64-accumulated f32
distance scoring; it excludes rotation, disk IO and ANN navigation. Tests cover
code size, error intervals, zero residuals, non-byte-aligned dimensions, original
read counts, filters, ties, replica deduplication, truncated/replaced files and
sidecar corruption. The native suite additionally covers head-only workspace
lifetime and version-2 build/seal/reopen/filter/batch searches against FlatIndex.

### Native thread-pool shutdown

Closing a native handle also closes SPFresh's BKT thread pools while the bridge
holds its shared native mutex. Shutdown must wake every idle worker before
joining it, or index build validation and queries can stop together. The pinned
static patch uses an atomic abort flag and publishes stop plus notification
under the queue mutex, then releases it before joining workers.

`spfresh_thread_pool_tests` repeatedly starts and closes idle pools using the real
SPFresh helper. CTest bounds this regression at 30 seconds; CI also runs its
100-iteration form under strict Helgrind. The preceding code reports a stop-flag
data race and can hang with the closer joining a worker still on its condition
variable. The native ABI, artifact format and search budgets are unchanged.
