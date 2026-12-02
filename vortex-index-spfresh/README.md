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
datasets. The static SDK and synchronous bridge use the same checked positional
reader. After CTest passes, the build records SHA-256 digests of the compiled
reader header and core archive. Cargo verifies both before linking. The bridge
exposes CPU routing and scoring separately and checks posting extents before use.
The patch also makes query-result ownership exception safe. Float atomic
accumulation during construction uses a correctly sized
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

The raw Float32 backend uses ID `spfresh.static` and artifact version `3`. Rebuild old raw generations before upgrading readers.

Only unquantized Float32 squared L2, BKT heads, excluded heads, **one** immutable static
posting object, no deleted vectors, and no compression, posting rearrangement or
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
`spfresh/native/` and seals the following metadata alongside them.

- `spfresh/bundle.json` holds a closed, versioned descriptor including the pinned
  revision, Float32/L2 shape, snapshot, field and whole-file coverage binding.
- `spfresh/rows.bin` starts with eight-byte `VXSFROW1` magic, little-endian u64 row count,
  then pairs of little-endian u64 file ID and u64 physical offset, in native ID
  order. This is a backend format, not a new Vortex file-format extension.

- `spfresh/native/routing.bin` starts with the native 16-byte posting header and
  12-byte directory entry per head. Its trailer contains `VXROUTE1`, the posting
  length (u64), the ordered member IDs (u32), row-owner offsets (u64, rows + 1)
  and owner head ordinals (u32). Counts come from the checked directory. Integers
  use little-endian encoding. Replicas keep their placement and first-owner order.
- `spfresh/posting-pages.sha256` contains `VXSPH001`, the posting length (u64),
  the SHA-256 of the whole posting, the SHA-256 of the routing file, and one
  SHA-256 per 4 KiB native page. The final page covers the remaining bytes.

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
{"format_version":3,"dimension":8,"head_count":64,"posting_page_limit":12,"replicas":4}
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
1,000,000 rows, 256 MiB of flattened Float32 input, and 1 GiB of native outputs including the sealed routing directory and page hashes. The builder checks output sizes before accepting the generation.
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
    "format_version": 3,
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

Register `SpFreshProvider` with an absolute scratch directory and a generation
store that supports verified local leases. Raw v3 opens the sealed directory and
owner tables. It checks the descriptor, row map, head files and the binding between
the posting, routing and page hashes. The builder validates posting IDs, finite
vectors and full physical coverage while sealing.

For an S3-backed posting, authenticate the catalog's generation descriptor with
`LocalIndexStore::prepare_open`. Bind its declared posting artifact using
`LocalIndexOpen::with_external_artifact` and a reader constructed with
`ObjectStoreReadAt::with_version(canonical_object_url, version_id, posting_size)`.
The normal provider open copies the nine metadata artifacts into its private lease.
Each query issues bounded Range GETs with the captured VersionId and checks the
response version, object size, range, byte count and page hashes before scoring.
Missing versions and corrupt pages fail the query. A local generation copies all
ten artifacts and uses the checksum-verified posting descriptor.

Enable the `tiered-cache` feature and configure `SpFreshProvider::with_posting_cache`
to share a node cache across versioned posting reads. Pass a `TieredReadScope`
with the read view's authorization and sharing domain. The authorization callback
captures the view so scan and I/O workers can check it. Use the same
`TieredReadCache` with Vortex's file opener for other verified object ranges.
Give the node a private, exclusive cache directory under a trusted Unix path
and set explicit RAM, disk and in-flight budgets. Use real directories owned by
the process or root as ancestors. Shared writable ancestors require the sticky bit.
A dispatched origin read keeps its permits until the source
finishes, including when its caller cancels. The cache shares blocks across reads and joins adjacent
missing blocks into ranges within the same read batch. Each origin GET is at
most 1 MiB, subject to the configured limits. Every block in a response passes
verification before the cache publishes any of them.

The bridge constructs configuration internally. It never reads imported INI
files, an original source directory, external delete maps, SPDK environment
variables or dynamically named posting shards. Only fixed files exist in the
lease. The opened native handle is destroyed before its lease. A remote read view must retain its captured object version through the last query.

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
and search_pages == the bundle page limit. The builder fixes this page limit
when writing the directory. Each planned extent must fit the published limit.

The builder indexes the validated head IDs and posting memberships by native row. The first owner of each row has the fewest posting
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
handle retains a copy of its locally materialized artifacts, an in-memory head index,
row map, and at most one SPANN/BKT search workspace pair after a successful call.
The posting budget bounds the bytes of one pending query vector. Concurrent
queries have independent plans and buffers. Head-index and deduplication memory
are owned by the handle. The raw scorer allocates its visited-row bitmap on the
first score with postings. It uses one 64-bit word per 64 rows and tracks the
words touched by the last score. Its allocation is independent of `max_check`.

Opening, importing and native CPU phases are blocking. The raw provider awaits
posting I/O outside the process-wide native mutex. Each CPU call detaches its
handle's workspaces from upstream TLS before returning. Another caller can use
the same handle with different routing budgets while a read is pending.

### Planned posting reads

1. `vortex_spfresh_prepare` copies one query and its filter, routes to heads,
   and returns an owned plan with its head-result heap, deduplication seeds and
   4096-byte-page extents in probe order. The plan retains its originating
   handle through the Rust borrow. TLS retains no borrowed input or data pages.
2. Rust submits positional reads through `VortexReadAt` on the pinned posting source.
   It coalesces overlapping and adjacent extents up to 1 MiB, leaves gaps unread,
   and restores probe order with shared slices. Within one query the number
   of outstanding reads is limited by the source concurrency and a cap of 32. The local
   file reader splits the batch across at most four workers in a dedicated blocking
   I/O pool shared by raw indexes. A caller can therefore drive a search from its
   own blocking pool even when all of that pool's workers are busy. Each I/O worker
   reads its ranges into one aligned allocation and checks cancellation between reads.
3. `vortex_spfresh_score` checks the count, lengths and alignment before reading
   any posting buffer. It clears previously touched bitmap words, seeds the bitmap
   with the plan's admitted head rows, applies the owned filter
   and scores in probe order. Dropping a pending Rust future destroys its
   plan. An already-dispatched OS read owns its descriptor and buffer until it
   returns. Synchronous C callers use the same prepare and score functions.

With an external posting, open finishes without issuing a posting GET. Routing,
owner tables, row mappings and page hashes are still fully resident. The node's
RAM and disk cache uses the same version-pinned reader.

To exercise replacement on a versioned MinIO bucket, set
`VORTEX_TEST_MINIO_ENDPOINT`, `VORTEX_TEST_MINIO_BUCKET`,
`VORTEX_TEST_MINIO_ACCESS_KEY` and `VORTEX_TEST_MINIO_SECRET_KEY`, and run
`cargo test -p vortex-index-spfresh --features native minio_replacement -- --ignored`.
The test writes two versions under a unique key and requires each query to read
only its selected range. Use an isolated test bucket with lifecycle cleanup.
With the same settings, run
`cargo test -p vortex-index-spfresh --features tiered-cache minio_static_base -- --ignored --nocapture`
for a 30,000-row static generation. The test stages versioned metadata in an
empty directory, checks ranked results against the local seal, and records
cold and hot posting reads across a cache reopen.

The earlier mmap implementation's measurements are archived in the
[posting view benchmark](POSTING_VIEW_BENCHMARK.md).

Artifacts and their producer remain trusted: checksums and structural checks
are not authentication or a sandbox for upstream C++ parsers. Scratch directories
must not be changed by another same-user process while a reader is alive.
Crash-left scratch cleanup belongs to the owner, not this provider.

## Qualification

Native tests build actual indexes, compare C ABI IDs/distances to row-mapped provider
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
Native posting tests compare batched multi-page reads with independent positional
reads and check the public bridge's all-probe top-k against brute force. They
record physical extents for overlapping, duplicate, adjacent and disjoint requests.
They exercise descriptor lifetime, truncation, invalid bounds and alignment and
verify that read failures stop scoring.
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
An empty intersection returns no hits after validating the request. Each
pending filtered plan owns a copy of its bitmap. Unrestricted plans use no mask.

For the raw Float32 backend, BKT admits a head into the shortlist when its
translated head row or a member of its posting is allowed. Other centroids
can still guide tree and graph traversal. Posting scoring checks the row bitmap
before deduplication, vector decoding and distance calculation. A scope guard clears the
borrowed row bitmap on success and failure,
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
stride, including when file ranges overlap. The raw provider loads member IDs from the sealed routing file. During a query, eligibility checks use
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
`native`. Tests in `workspace_tests.cpp` cover rejected nearest neighbors, empty/singleton
masks, malformed bitmap lengths and workspace reuse. A near-head regression also excludes all head rows and allows only farther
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

### Bounded weighted posting replacements for clustered filters

The opt-in replay opens the sealed 30,000-row SIFT input at DuckLake snapshot
130 and index revision 2. Its native control reproduced the ordered hits,
posting IDs and counters for all 408 queries. The control report SHA-256 was
`9796b8545346eae3666eed74f1b9abc463e9a93b6adbd694e71cbe5193be1749`.
[Signed input and control](https://github.com/AstroVela/ducklake/pull/119)

The native control runs the existing search. The reference replays reuse its
scored heads and apply the same weighted policy to each of the 211 full ranked
shortlists, with a limit of two or ten replacements. Each replacement
preserves every already reachable matching row. It prioritizes the sum of
new row weights, breaks ties by head distance and ID, and picks the farthest
eligible outgoing head. The weight of a row is its inverse number of owning
heads times the inverse square of `1 + nearest owning head rank / 64`, using
zero-based ranks. The replay checks the exact Recall@10 of each reachable
set against the visible Float32 rows. All 408 cases use the same limits of
4,096 checks, 64 postings and 12 pages per posting.

The owner-indexed replay preserves the ten-replacement policy. For each
outgoing head it finds rows covered only by that head. It uses the owners of
the first such row to enumerate incoming candidates, then checks the full
loss mask against each candidate. A redundant outgoing head makes every
head that adds coverage eligible. The replay calculates weighted gain on
demand and invalidates cached gains only for the owners of newly covered
rows. It checks the ordered replacements, Recall@10, logical pages and
posting counts against the ten-replacement reference for every query.

The opt-in native probe applies the indexed policy during SPFresh routing.
It stages the full ranked shortlist, replaces postings using the loaded
reverse owner table, and admits head hits only after the shortlist is final.
The existing prepare, read and score path then reads those posting ranges.
The matrix alternates control and indexed queries on the same open handle.
It checks the ordered replacements, final posting IDs, ordered hit IDs and
scores, head check counts and logical pages against the replay for all 408
queries. The 197 queries outside the full ranked shortlist case reproduce
the control records.

| Policy | Mean Recall@10 | Below 0.8 | New below 0.8 | Logical posting pages | Member entries visited |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native control | 0.9801 | 5 | 0 | 88,504 | 1,467,220 |
| At most 2 weighted replacements | 0.9843 | 3 | 0 | 89,314 | 3,455,348 |
| At most 10 weighted replacements | 0.9892 | 0 | 0 | 91,607 | 4,479,261 |
| Owner-indexed, at most 10 | 0.9892 | 0 | 0 | 91,607 | 2,640,638 |
| Native owner-indexed, at most 10 | 0.9892 | 0 | 0 | 91,607 | 2,640,638 |

Logical pages sum the page counts of the selected postings. The membership
column counts table entries read by ranked owner admission and coverage
selection and reads of matched memberships during replay. The indexed replay
counts reverse owner entries read to build masks and weights, find candidate
owners and invalidate cached gains. It also counts each matched row visited
when calculating a candidate's gain. The other native routes reuse the control
outcome in the full matrix.

The indexed replay reduces replacement visits from 3,012,041 to 1,173,418.
With ranked selection included, total visits fall by 41.1% and the maximum
per query falls from 48,293 to 32,147. Its peak bitmap allocation is
1,604,096 bytes (1.53 MiB), measured from the allocated buffer in the 4,096-row
overlap groups. The buffer holds one bitmap per scored head and four reused
work bitmaps. Each bitmap is padded to a 64-bit word over the matching rows.
The native probe records the same 1,173,418 replacement member visits on
this input. Its allocated bitmap buffer peaks at 1,603,584 bytes with one
bitmap per scored head and three reused work bitmaps.

| Clustered rows and zero-based query | Native Recall@10 | At most 2 | At most 10 |
| --- | ---: | ---: | ---: |
| 256, 21 | 0.6 | 0.7 | 0.8 |
| 512, 8 | 0.5 | 0.5 | 0.9 |
| 512, 11 | 0.7 | 0.8 | 0.8 |
| 512, 18 | 0.6 | 0.8 | 0.8 |
| 512, 22 | 0.5 | 0.5 | 0.9 |

Both ten-replacement replays pass the gate of five targets at or above 0.8
and zero new failures across the matrix. The five targets use 1,063 logical
pages, with 103,412 member visits in the reference and 40,367 in the indexed
replay. The initial study also measured the two-slot exact and
distance-and-coverage frontier bounds.
[Initial two-slot evidence](https://github.com/AstroVela/vortex/blob/f8ec41075eb5af968331af82856ab1e6e605ea70/vortex-index-spfresh/README.md#two-slot-replacements-for-clustered-filters)

The replay requires Python 3.11 or later, NumPy, and the archived native plan
from the signed input. Use a separate `PROBE_BUILD` directory and a pinned
`SPFRESH_SOURCE` checkout with the current `native/static-only.patch` applied.
The plan records the ordered `points`, the little-endian hex allow bitmaps in
`masks` and the `affinity` list. A JSON null mask denotes the unrestricted
group. Use the matching sealed `native` directory for `NATIVE_ROOT`.

```sh
taskset -c 6-11 cmake -S vortex-index-spfresh/native -B "$PROBE_BUILD" \
  -DSPFRESH_SOURCE="$SPFRESH_SOURCE" -DCMAKE_BUILD_TYPE=Release \
  -DVORTEX_SPFRESH_POSTING_SWAP_PROBE=ON
taskset -c 6-11 cmake --build "$PROBE_BUILD" --target spfresh_posting_swap_probe
taskset -c 6-11 python -I -B vortex-index-spfresh/native/replay_posting_swaps.py \
  --plan "$NATIVE_PLAN" --native-root "$NATIVE_ROOT" \
  --probe "$PROBE_BUILD/libspfresh_posting_swap_probe.so" > native-indexed-posting-matrix.json
```

The report records per-query recall hits out of ten, logical pages, member
visits, ordered replacements, bitmap bytes and actual native hits and
posting IDs, along with the six sealed file digests. Two independent native
opens produced the same report SHA-256
`02747b3caaf52629879e9aedd1d08e50fa43c1a18e90984cb1b7159540ada2b8`.
The indexed native records have SHA-256
`6978c25c8fa5af4e38e214065f418d1b3dce2ebfde99bc3ff4606db0f7494124`.

#### Routed posting ranges

Use the same six archived native files and row mapping with `import_bundle`
at `SPFRESH_FORMAT_VERSION` to produce the routed artifacts. Pass the
`spfresh` artifact directory as `ROUTED_BUNDLE`. The replay copies the
verified head files and `native/routing.bin` into a private routing
directory and opens it with the original posting object's length. The caller
uses `posting-pages.sha256` to authenticate each page read from the original
posting object before calling the existing native scorer.

```sh
taskset -c 6-11 python -I -B vortex-index-spfresh/native/replay_posting_swaps.py \
  --plan "$NATIVE_PLAN" --native-root "$NATIVE_ROOT" \
  --probe "$PROBE_BUILD/libspfresh_posting_swap_probe.so" \
  --routed-bundle "$ROUTED_BUNDLE" > routed-indexed-posting-matrix.json
```

The routed control and indexed probe reproduce all 408 corresponding native
records, including hit order, replacements and logical pages. The replay
checks each range's offset, length, record offset and count in posting order.
The caller issues one authenticated `pread` per returned range, including
each occurrence of an overlapping range.

| Routed policy | Range reads | Bytes read | Logical posting pages |
| --- | ---: | ---: | ---: |
| Native control | 25,518 | 362,512,384 | 88,504 |
| Native owner-indexed, at most 10 | 25,518 | 375,222,272 | 91,607 |

The routing and page manifest were derived with the existing Vortex sealing
logic. Two independent seals and opens produced the same report SHA-256
`336e8fac4e6a6d6af75345f15bb2ef78e37ab1b90ba94280fd1328dc2e80eac4`.

## RaBitQ coarse search and lazy reranking (bundle version 2)

The static builder can retain the existing SPFresh BKT navigation and original
Float32 postings while adding a persisted RaBitQ sidecar. Set metadata
`backend_version` to `SPFRESH_RABITQ_FORMAT_VERSION` (2), and pass:

```json
{"format_version":2,"dimension":1536,"head_count":64,"posting_page_limit":128,"replicas":4,"rabitq":{"seed":42}}
```

`import_bundle` produces raw version 3. The initial builder produces either
raw version 3 or RaBitQ version 2 according to its configuration. SQL initial
construction requests the artifact version selected by that builder.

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
`"rabitq":{"kind":"deterministic"}` selects the conservative path for version 2.
Raw Float32 version 3 accepts the shared search options. `search_pages` must
match the bundle.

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
