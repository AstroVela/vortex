// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include "bridge.h"
#include "posting_io.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "inc/Core/BKT/Index.h"
#include "inc/Core/SPANN/Index.h"
#include "inc/Core/SPANN/ExtraStaticSearcher.h"
#include "inc/Helper/SimpleIniReader.h"

namespace SPTAG::SPANN {
extern std::function<std::shared_ptr<Helper::DiskIO>()> f_createAsyncIO;
}

namespace {
std::mutex native_mutex;
std::once_flag logger_initialized;

// The native boundary serializes this temporary loader-factory override.
struct PostingReaderFactory {
    decltype(SPTAG::SPANN::f_createAsyncIO) previous;
    PostingReaderFactory(const PostingReaderFactory &) = delete;
    PostingReaderFactory &operator=(const PostingReaderFactory &) = delete;
    explicit PostingReaderFactory(std::shared_ptr<vortex_spfresh::PostingFileIO> &reader)
        : previous(SPTAG::SPANN::f_createAsyncIO) {
        SPTAG::SPANN::f_createAsyncIO = [&reader] {
            reader = std::make_shared<vortex_spfresh::PostingFileIO>();
            return reader;
        };
    }
    ~PostingReaderFactory() {
        SPTAG::SPANN::f_createAsyncIO = std::move(previous);
    }
};

// Both upstream workspaces are shared by every Float32 handle on this thread.
struct Workspaces {
    Workspaces() {
        clear();
    }
    ~Workspaces() {
        clear();
    }
    static void clear() {
        SPTAG::SPANN::Index<float>::m_workspace.reset();
        SPTAG::BKT::Index<float>::m_workspace.reset();
    }
};

struct Handle {
    SPTAG::SPANN::Index<float> index;
    std::shared_ptr<vortex_spfresh::PostingFileIO> reader;
    uint32_t dimension;
    uint32_t rows;
    uint32_t posting_pages;
    std::shared_ptr<SPTAG::SPANN::ExtraWorkSpace> spann_workspace;
    std::shared_ptr<SPTAG::COMMON::WorkSpace> bkt_workspace;
    std::optional<SPTAG::SPANN::PostingVisitedRows> scoring_rows;
    uint32_t workspace_max_check = 0;
    uint32_t workspace_internal_results = 0;
#ifdef VORTEX_SPFRESH_TESTING
    uint32_t scoring_table_allocations = 0;
    uint64_t posting_member_bytes = 0;
    uint64_t posting_owner_bytes = 0;
    SPTAG::SPANN::SearchStats search_stats;
#endif
};

// A serialized, synchronous call lends this handle's buffers to the current TLS.
// Keeping only one pair per handle also bounds retention when worker threads change.
struct SearchWorkspaces {
    Handle &handle;

    SearchWorkspaces(Handle &owner, uint32_t max_check, uint32_t internal_results) : handle(owner) {
        // Dimension, page size and hash configuration are fixed by the owning handle.
        // Upstream only initializes capacities when TLS is empty, not on option changes.
        if (handle.workspace_max_check != max_check ||
            handle.workspace_internal_results != internal_results) {
            handle.spann_workspace.reset();
            handle.bkt_workspace.reset();
        }
        handle.workspace_max_check = max_check;
        handle.workspace_internal_results = internal_results;
        SPTAG::SPANN::Index<float>::m_workspace = std::move(handle.spann_workspace);
        SPTAG::BKT::Index<float>::m_workspace = std::move(handle.bkt_workspace);
    }

    SearchWorkspaces(const SearchWorkspaces &) = delete;
    SearchWorkspaces &operator=(const SearchWorkspaces &) = delete;

    ~SearchWorkspaces() {
        Workspaces::clear();
    }

    void retain() noexcept {
        handle.spann_workspace = std::move(SPTAG::SPANN::Index<float>::m_workspace);
        handle.bkt_workspace = std::move(SPTAG::BKT::Index<float>::m_workspace);
    }
};

void check(SPTAG::ErrorCode result, const char *operation) {
    if (result != SPTAG::ErrorCode::Success) {
        throw std::runtime_error(std::string(operation) + " failed (" +
                                 std::to_string(static_cast<int>(result)) + ")");
    }
}

template <class F>
int checked(char *error, F &&function) noexcept {
    try {
        function();
        return 0;
    } catch (const std::exception &exception) {
        std::snprintf(error, 1024, "%s", exception.what());
    } catch (...) {
        std::snprintf(error, 1024, "Unknown SPFresh exception");
    }
    return -1;
}

template <class F>
int boundary(char *error, F &&function) noexcept {
    return checked(error, [&] {
        std::lock_guard<std::mutex> lock(native_mutex);
        std::call_once(logger_initialized, [] {
            SPTAG::g_pLogger =
                std::make_shared<SPTAG::Helper::SimpleLogger>(SPTAG::Helper::LogLevel::LL_Warning);
        });
        Workspaces workspaces;
        function();
    });
}

struct QueryPlan {
    Handle &handle;
    std::vector<float> query;
    std::vector<uint8_t> allowed;
    SPTAG::COMMON::QueryResultSet<float> heap;
    std::vector<SpFreshPostingRange> ranges;
    std::vector<SPTAG::SizeType> admitted_heads;
    uint32_t k;
    bool scored = false;
#ifdef VORTEX_SPFRESH_TESTING
    SPTAG::SPANN::SearchStats stats;
#endif

    QueryPlan(Handle &owner, const float *vector, uint32_t top_k, uint32_t probe_limit)
        : handle(owner), query(vector, vector + owner.dimension), heap(query.data(), probe_limit),
          k(top_k) {}
    QueryPlan(const QueryPlan &) = delete;
    QueryPlan &operator=(const QueryPlan &) = delete;
};
} // namespace

extern "C" int vortex_spfresh_build(const char *root,
                                    const float *vectors,
                                    uint32_t dimension,
                                    uint32_t rows,
                                    uint32_t heads,
                                    uint32_t posting_pages,
                                    uint32_t replicas,
                                    char *error) {
    return boundary(error, [&] {
        const uint64_t components = static_cast<uint64_t>(dimension) * rows;
        if (vectors == nullptr || dimension == 0 || dimension > 4096 || rows < 64 || rows > INT32_MAX ||
            heads < 32 || heads >= rows || posting_pages == 0 || posting_pages > 4096 || replicas == 0 ||
            replicas > 8 || components * sizeof(float) > INT32_MAX) {
            throw std::runtime_error("Invalid SPFresh static build options");
        }
        for (uint64_t component = 0; component < components; ++component) {
            if (!std::isfinite(vectors[component])) {
                throw std::runtime_error("Non-finite build vector component");
            }
        }
        const std::filesystem::path directory(root);
        if (!directory.is_absolute() || !std::filesystem::create_directory(directory)) {
            throw std::runtime_error("SPFresh build requires a new absolute directory");
        }
        {
            SPTAG::SPANN::Index<float> index;
            const auto set = [&](const char *section, const char *name, const std::string &value) {
                check(index.SetParameter(name, value.c_str(), section), name);
            };
            set("Base", "IndexAlgoType", "BKT");
            set("Base", "ValueType", "Float");
            set("Base", "DistCalcMethod", "L2");
            set("Base", "IndexDirectory", directory.string());
            set("Base", "HeadVectorIDs", "head_ids.bin");
            set("Base", "SSDIndex", "postings.bin");
            set("Base", "SSDIndexFileNum", "1");
            set("Base", "DataBlockSize", "1024");
            set("Base", "DataCapacity", std::to_string(rows));
            set("SelectHead", "isExecute", "true");
            set("SelectHead", "SelectHeadType", "Random");
            set("SelectHead", "Count", std::to_string(heads));
            set("SelectHead", "NumberOfThreads", "1");
            set("BuildHead", "isExecute", "true");
            set("BuildHead", "DistCalcMethod", "L2");
            set("BuildHead", "NumberOfThreads", "1");
            set("BuildHead", "BKTKmeansK", "4");
            set("BuildHead", "TPTNumber", "4");
            set("BuildHead", "TPTLeafSize", "32");
            set("BuildHead", "NeighborhoodSize", "16");
            set("BuildHead", "RefineIterations", "2");
            set("BuildHead", "DataBlockSize", "1024");
            set("BuildHead", "DataCapacity", std::to_string(rows));
            set("BuildSSDIndex", "isExecute", "true");
            set("BuildSSDIndex", "BuildSsdIndex", "true");
            set("BuildSSDIndex", "NumberOfThreads", "1");
            set("BuildSSDIndex", "IOThreadsPerHandler", "1");
            set("BuildSSDIndex", "UseKV", "false");
            set("BuildSSDIndex", "UseSPDK", "false");
            set("BuildSSDIndex", "ExcludeHead", "true");
            set("BuildSSDIndex", "EnableDataCompression", "false");
            set("BuildSSDIndex", "EnableDeltaEncoding", "false");
            set("BuildSSDIndex", "EnablePostingListRearrange", "false");
            set("BuildSSDIndex", "OutputEmptyReplicaID", "false");
            set("BuildSSDIndex", "PostingPageLimit", std::to_string(posting_pages));
            set("BuildSSDIndex", "SearchPostingPageLimit", std::to_string(posting_pages));
            set("BuildSSDIndex", "ReplicaCount", std::to_string(replicas));
            set("BuildSSDIndex", "InternalResultNum", "32");
            set("BuildSSDIndex", "SearchInternalResultNum", "32");
            set("BuildSSDIndex", "TmpDir", directory.string());
            // The synchronous L2 build borrows the immutable input without normalization.
            check(index.BuildIndex(vectors, rows, dimension, false, true), "BuildIndex");
        }
        for (const auto *name : {"vectors.bin", "tree.bin", "graph.bin", "deletes.bin"}) {
            std::filesystem::rename(directory / "HeadIndex" / name, directory / name);
        }
    });
}

static int open_index(const char *root, uint32_t dimension, uint32_t rows, uint32_t posting_pages,
                      bool sealed, uint64_t external_posting_bytes, void **output, char *error) {
    *output = nullptr;
    return boundary(error, [&] {
        if ((sealed && external_posting_bytes == 0) || dimension == 0 || dimension > 4096 ||
            rows == 0 || rows > INT32_MAX || posting_pages == 0 || posting_pages > 4096) {
            throw std::runtime_error("Invalid SPFresh bundle dimensions or page limit");
        }
        auto handle = std::make_unique<Handle>();
        PostingReaderFactory posting_reader(handle->reader);
        handle->dimension = dimension;
        handle->rows = rows;
        handle->posting_pages = posting_pages;
        SPTAG::Helper::IniReader config;
        const auto set = [&](const char *section, const char *name, const std::string &value) {
            config.SetParameter(section, name, value);
        };
        set("Base", "IndexAlgoType", "BKT");
        set("Base", "ValueType", "Float");
        set("Base", "DistCalcMethod", "L2");
        set("Base", "Dim", std::to_string(dimension));
        set("Base", "VectorSize", std::to_string(rows));
        set("Base", "IndexDirectory", root);
        set("Base", "SSDIndex", sealed ? "routing.bin" : "postings.bin");
        set("Base", "DataBlockSize", "1024");
        set("Base", "DataCapacity", std::to_string(rows));
        set("BuildHead", "DistCalcMethod", "L2");
        set("BuildHead", "DataBlockSize", "1024");
        set("BuildHead", "DataCapacity", std::to_string(rows));
        set("BuildHead", "NumberOfThreads", "1");
        set("BuildSSDIndex", "NumberOfThreads", "1");
        set("BuildSSDIndex", "IOThreadsPerHandler", "1");
        set("BuildSSDIndex", "UseKV", "false");
        set("BuildSSDIndex", "UseSPDK", "false");
        set("BuildSSDIndex", "ExcludeHead", "true");
        set("BuildSSDIndex", "PostingPageLimit", std::to_string(posting_pages));
        set("BuildSSDIndex", "SearchPostingPageLimit", std::to_string(posting_pages));
        set("BuildSSDIndex", "EnableDataCompression", "false");
        set("BuildSSDIndex", "EnableDeltaEncoding", "false");
        set("BuildSSDIndex", "EnablePostingListRearrange", "false");
        check(handle->index.LoadConfig(config), "LoadConfig");
        std::vector<std::shared_ptr<SPTAG::Helper::DiskIO>> streams;
        for (const auto *name : {"vectors.bin", "tree.bin", "graph.bin", "deletes.bin", "head_ids.bin"}) {
            auto stream = SPTAG::f_createIO();
            const auto path = (std::filesystem::path(root) / name).string();
            if (!stream || !stream->Initialize(path.c_str(), std::ios::binary | std::ios::in)) {
                throw std::runtime_error("Cannot open native bundle file: " + path);
            }
            streams.push_back(std::move(stream));
        }
        check(handle->index.LoadIndexData(streams), "LoadIndexData");
        if (handle->index.GetFeatureDim() != static_cast<int>(dimension) ||
            handle->index.GetMemoryIndex()->GetNumDeleted() != 0) {
            throw std::runtime_error("Native schema mismatch or deleted heads");
        }
        const auto directory = std::filesystem::path(root);
        const auto posting_bytes = sealed ? external_posting_bytes
                                          : std::filesystem::file_size(directory / "postings.bin");
        const auto routing_bytes = sealed ? std::filesystem::file_size(directory / "routing.bin") : 0;
        [[maybe_unused]] const auto [member_bytes, owner_bytes] =
            handle->index.LoadPostingMembers(rows, posting_bytes, routing_bytes);
        if (sealed) handle->reader.reset();
#ifdef VORTEX_SPFRESH_TESTING
        handle->posting_member_bytes = member_bytes;
        handle->posting_owner_bytes = owner_bytes;
#endif
        handle->index.SetReady(true);
        *output = handle.release();
    });
}

extern "C" int vortex_spfresh_open(const char *root, uint32_t dimension, uint32_t rows, uint32_t pages,
                                   void **output, char *error) {
    return open_index(root, dimension, rows, pages, false, 0, output, error);
}

extern "C" int vortex_spfresh_open_routed(const char *root, uint32_t dimension, uint32_t rows, uint32_t pages,
                                          uint64_t posting_bytes, void **output, char *error) {
    return open_index(root, dimension, rows, pages, true, posting_bytes, output, error);
}

extern "C" int vortex_spfresh_prepare(void *opaque, const float *query, uint32_t dimension, uint32_t k,
                                      uint32_t max_check, uint32_t probes, uint32_t pages,
                                      const uint8_t *allowed, uint32_t allowed_bytes, void **output,
                                      const SpFreshPostingRange **ranges, uint32_t *range_count, char *error) {
    return boundary(error, [&] {
        if (!output || !ranges || !range_count) {
            throw std::runtime_error("Missing SPFresh plan outputs");
        }
        *output = nullptr;
        *ranges = nullptr;
        *range_count = 0;
        if (!opaque || !query) {
            throw std::runtime_error("Missing SPFresh query or handle");
        }
        auto &handle = *static_cast<Handle *>(opaque);
        if (dimension != handle.dimension || k == 0 || k > handle.rows || probes < k || probes > 4096 ||
            max_check < probes || max_check > 1048576 || pages != handle.posting_pages) {
            throw std::runtime_error("Invalid SPFresh query options");
        }
        const uint32_t mask_bytes = (handle.rows + 7) / 8;
        if ((allowed == nullptr && allowed_bytes != 0) ||
            (allowed != nullptr && (allowed_bytes != mask_bytes ||
             (handle.rows % 8 && (allowed[mask_bytes - 1] >> (handle.rows % 8)) != 0)))) {
            throw std::runtime_error("Invalid SPFresh allowed-ID bitmap");
        }
        SearchWorkspaces workspaces(handle, max_check, probes);
        for (uint32_t i = 0; i < dimension; ++i) {
            if (!std::isfinite(query[i])) {
                throw std::runtime_error("Non-finite query component");
            }
        }
        auto plan = std::make_unique<QueryPlan>(handle, query, k, probes);
        if (allowed) {
            plan->allowed.assign(allowed, allowed + allowed_bytes);
        }
        const auto set = [&](const char *key, uint32_t value, const char *section) {
            check(handle.index.SetParameter(key, std::to_string(value).c_str(), section), key);
        };
        set("MaxCheck", max_check, "BuildHead");
        set("MaxCheck", max_check, "BuildSSDIndex");
        set("SearchInternalResultNum", probes, "BuildSSDIndex");
        set("SearchPostingPageLimit", pages, "BuildSSDIndex");
        const auto postings = std::static_pointer_cast<SPTAG::SPANN::ExtraStaticSearcher<float>>(
            handle.index.GetDiskIndex());
        const auto capture = [&](SPTAG::SPANN::ExtraWorkSpace &workspace, auto &, const auto &admitted) {
            plan->admitted_heads = admitted;
            plan->ranges.reserve(workspace.m_postingIDs.size());
            for (auto id : workspace.m_postingIDs) {
                const auto extent = postings->DescribePosting(id);
                if (extent.bytes > uint64_t(pages) * 4096) {
                    throw std::runtime_error("Posting exceeds page limit");
                }
                plan->ranges.push_back({extent.offset, static_cast<uint32_t>(extent.bytes),
                                        static_cast<uint32_t>(extent.recordOffset), static_cast<uint32_t>(extent.records)});
            }
        };
#ifdef VORTEX_SPFRESH_TESTING
        auto *stats = &plan->stats;
#else
        constexpr auto stats = nullptr;
#endif
        auto &routing = SPTAG::SPANN::Index<float>::m_workspace;
        if (!routing) routing = std::make_shared<SPTAG::SPANN::ExtraWorkSpace>(probes);
        check(handle.index.RoutePostings(plan->heap, plan->allowed.empty() ? nullptr : plan->allowed.data(),
                                         handle.rows, stats, capture), "RoutePostings");
        workspaces.retain();
        *range_count = static_cast<uint32_t>(plan->ranges.size());
        *ranges = plan->ranges.data();
        *output = plan.release();
    });
}

extern "C" int vortex_spfresh_score(void *opaque, const SpFreshPostingBuffer *buffers, uint32_t count,
                                    uint32_t k, int32_t *ids, float *distances, char *error) {
    return boundary(error, [&] {
        if (!opaque || !ids || !distances || (count && !buffers)) {
            throw std::runtime_error("Missing SPFresh score buffer");
        }
        auto &plan = *static_cast<QueryPlan *>(opaque);
        auto &handle = plan.handle;
        if (plan.scored || k != plan.k || count != plan.ranges.size()) {
            throw std::runtime_error("Invalid SPFresh score plan");
        }
        for (size_t i = 0; i < count; ++i) {
            if (buffers[i].length != plan.ranges[i].length || !buffers[i].data ||
                reinterpret_cast<uintptr_t>(buffers[i].data) % alignof(float) != 0) {
                throw std::runtime_error("Invalid SPFresh posting buffer length or alignment");
            }
        }
        plan.scored = true;
        if (count) {
            if (handle.scoring_rows) {
                handle.scoring_rows->Clear();
            } else {
                handle.scoring_rows.emplace(handle.rows);
#ifdef VORTEX_SPFRESH_TESTING
                ++handle.scoring_table_allocations;
#endif
            }
            for (const auto row : plan.admitted_heads) handle.scoring_rows->CheckAndSet(row);
        }
#ifdef VORTEX_SPFRESH_TESTING
        auto *stats = &plan.stats;
#else
        SPTAG::SPANN::SearchStats *const stats = nullptr;
#endif
        const auto *allowed = plan.allowed.empty() ? nullptr : plan.allowed.data();
        for (size_t i = 0; i < count; ++i) {
            const auto &range = plan.ranges[i];
            if (stats) {
                stats->m_diskAccessCount += range.length / 4096;
            }
            handle.index.ScorePostingRecords(plan.heap, *handle.scoring_rows, buffers[i].data + range.record_offset,
                                             range.records, allowed, handle.rows, stats);
        }
        plan.heap.SortResult();
        for (uint32_t rank = 0; rank < k; ++rank) {
            const auto &hit = *plan.heap.GetResult(rank);
            if (hit.VID < -1 || hit.VID >= static_cast<int>(handle.rows) ||
                (hit.VID >= 0 && (!std::isfinite(hit.Dist) || hit.Dist < 0 ||
                 (!plan.allowed.empty() && !(plan.allowed[hit.VID / 8] & (1u << (hit.VID % 8))))))) {
                throw std::runtime_error("Invalid native search result");
            }
            ids[rank] = hit.VID;
            distances[rank] = hit.Dist;
        }
#ifdef VORTEX_SPFRESH_TESTING
        handle.search_stats = plan.stats;
#endif
    });
}

extern "C" void vortex_spfresh_free_plan(void *opaque) {
    delete static_cast<QueryPlan *>(opaque);
}

extern "C" int vortex_spfresh_search(void *opaque,
                                     const float *queries,
                                     uint32_t dimension,
                                     uint32_t count,
                                     uint32_t k,
                                     uint32_t max_check,
                                     uint32_t internal_results,
                                     uint32_t search_pages,
                                     int32_t *ids,
                                     float *distances,
                                     char *error) {
    return vortex_spfresh_search_filtered(opaque,
                                          queries,
                                          dimension,
                                          count,
                                          k,
                                          max_check,
                                          internal_results,
                                          search_pages,
                                          nullptr,
                                          0,
                                          ids,
                                          distances,
                                          error);
}

extern "C" int vortex_spfresh_search_filtered(void *opaque,
                                              const float *queries,
                                              uint32_t dimension,
                                              uint32_t count,
                                              uint32_t k,
                                              uint32_t max_check,
                                              uint32_t internal_results,
                                              uint32_t search_pages,
                                              const uint8_t *allowed,
                                              uint32_t allowed_bytes,
                                              int32_t *ids,
                                              float *distances,
                                              char *error) {
    return checked(error, [&] {
        if (!opaque || !queries || !ids || !distances || !count) {
            throw std::runtime_error("Invalid SPFresh batch");
        }
        auto &handle = *static_cast<Handle *>(opaque);
        for (uint32_t q = 0; q < count; ++q) {
            void *raw = nullptr;
            const SpFreshPostingRange *ranges = nullptr;
            uint32_t size = 0;
            if (vortex_spfresh_prepare(opaque, queries + size_t(q) * dimension, dimension, k, max_check,
                                       internal_results, search_pages, allowed, allowed_bytes, &raw, &ranges, &size, error)) {
                throw std::runtime_error(error);
            }
            std::unique_ptr<QueryPlan> plan(static_cast<QueryPlan *>(raw));
            size_t bytes = 0;
            for (size_t i = 0; i < size; ++i) {
                if (ranges[i].length > std::numeric_limits<size_t>::max() - bytes) {
                    throw std::runtime_error("SPFresh posting batch size overflow");
                }
                bytes += ranges[i].length;
            }
            std::unique_ptr<uint8_t[]> storage(new uint8_t[bytes]);
            std::vector<SPTAG::Helper::AsyncReadRequest> requests(size);
            std::vector<SpFreshPostingBuffer> buffers(size);
            auto *next = storage.get();
            for (size_t i = 0; i < size; ++i) {
                requests[i].m_offset = ranges[i].offset;
                requests[i].m_readSize = ranges[i].length;
                requests[i].m_buffer = reinterpret_cast<char *>(next);
                buffers[i] = {next, ranges[i].length};
                next += ranges[i].length;
            }
            if (!handle.reader) throw std::runtime_error("Sealed routing requires external posting buffers");
            if (size && !handle.reader->BatchReadFile(requests.data(), size)) {
                throw std::runtime_error("Static posting batch read failed");
            }
            if (vortex_spfresh_score(raw, buffers.data(), size, k, ids + size_t(q) * k,
                                     distances + size_t(q) * k, error)) {
                throw std::runtime_error(error);
            }
        }
    });
}

extern "C" int vortex_spfresh_search_heads(void *opaque,
                                           const float *query,
                                           uint32_t dimension,
                                           uint32_t max_check,
                                           uint32_t probes,
                                           int32_t *heads,
                                           char *error) {
    return boundary(error, [&] {
        if (opaque == nullptr || query == nullptr || heads == nullptr) {
            throw std::runtime_error("Null SPFresh head search buffer");
        }
        auto &handle = *static_cast<Handle *>(opaque);
        if (dimension != handle.dimension || probes == 0 || probes > 4096 || max_check < probes ||
            max_check > 1048576) {
            throw std::runtime_error("Invalid SPFresh head search options");
        }
        for (uint32_t component = 0; component < dimension; ++component) {
            if (!std::isfinite(query[component])) {
                throw std::runtime_error("Non-finite SPFresh head query");
            }
        }
        SearchWorkspaces workspaces(handle, max_check, probes);
        check(handle.index.SetParameter("MaxCheck", std::to_string(max_check).c_str(), "BuildHead"),
              "MaxCheck");
        const auto memory = handle.index.GetMemoryIndex();
        SPTAG::QueryResult result(query, static_cast<int>(probes), false);
        check(memory->SearchIndex(result), "Search head index");
#ifdef VORTEX_SPFRESH_TESTING
        handle.search_stats.m_directHeadCount = -1;
        handle.search_stats.m_directHeadDistances = 0;
        handle.search_stats.m_exCheck = 0;
        handle.search_stats.m_diskAccessCount = 0;
#endif
        for (uint32_t rank = 0; rank < probes; ++rank) {
            const auto &hit = *result.GetResult(static_cast<int>(rank));
            if (hit.VID < -1 || hit.VID >= memory->GetNumSamples() ||
                (hit.VID >= 0 && (!std::isfinite(hit.Dist) || hit.Dist < 0))) {
                throw std::runtime_error("Invalid SPFresh head result");
            }
            heads[rank] = hit.VID;
        }
        workspaces.retain();
    });
}

extern "C" void vortex_spfresh_close(void *opaque) {
    std::lock_guard<std::mutex> lock(native_mutex);
    Workspaces workspaces;
    delete static_cast<Handle *>(opaque);
}

#ifdef VORTEX_SPFRESH_BENCHMARK
SPTAG::SPANN::Index<float> &vortex_spfresh_benchmark_index(void *opaque) {
    return static_cast<Handle *>(opaque)->index;
}
#endif

#ifdef VORTEX_SPFRESH_TESTING
SpFreshWorkspaceStats vortex_spfresh_test_workspaces(void *opaque) {
    std::lock_guard<std::mutex> lock(native_mutex);
    SpFreshWorkspaceStats stats;
    stats.thread_detached =
        !SPTAG::SPANN::Index<float>::m_workspace && !SPTAG::BKT::Index<float>::m_workspace;
    stats.live_posting_workspaces = SPTAG::SPANN::ExtraWorkSpace::g_spaceCount.load();
    if (opaque != nullptr) {
        const auto &handle = *static_cast<Handle *>(opaque);
        stats.postings = handle.spann_workspace.get();
        stats.heads = handle.bkt_workspace.get();
        stats.posting_member_bytes = handle.posting_member_bytes;
        stats.posting_owner_bytes = handle.posting_owner_bytes;
        stats.scoring_table_allocations = handle.scoring_table_allocations;
        stats.direct_heads = handle.search_stats.m_directHeadCount;
        stats.direct_head_distances = handle.search_stats.m_directHeadDistances;
        stats.posting_distances = handle.search_stats.m_exCheck;
        stats.posting_pages = handle.search_stats.m_diskAccessCount;
        if (handle.bkt_workspace) {
            stats.head_check_capacity = handle.bkt_workspace->nodeCheckStatus.MaxCheck();
            if (stats.direct_heads < 0) {
                stats.checked_leaves = handle.bkt_workspace->m_iNumberOfCheckedLeaves;
            }
        }
        if (handle.spann_workspace) {
            auto &workspace = *handle.spann_workspace;
            stats.internal_results = handle.workspace_internal_results;
            stats.routing_max_check = handle.workspace_max_check;
            stats.posting_buffer_bytes = workspace.m_pageBuffers.empty() ? 0 : workspace.m_pageBuffers[0].GetPageSize();
            stats.selected_postings = static_cast<uint32_t>(workspace.m_postingIDs.size());
        }
    }
    return stats;
}
#endif
