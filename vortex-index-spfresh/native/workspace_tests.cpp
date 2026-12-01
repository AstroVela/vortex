// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include "bridge.h"
#include "inc/Core/SPANN/Index.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
void require(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct Scratch {
    std::filesystem::path path;
    Scratch() {
        const auto pattern = (std::filesystem::temp_directory_path() / "spfresh-workspace-XXXXXX").string();
        std::vector<char> name(pattern.begin(), pattern.end());
        name.push_back('\0');
        require(mkdtemp(name.data()) != nullptr, "Cannot create private test scratch");
        path = name.data();
    }
    ~Scratch() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};

struct Close {
    void operator()(void *handle) const {
        vortex_spfresh_close(handle);
    }
};
using NativeHandle = std::unique_ptr<void, Close>;
using Hits = std::pair<std::vector<int32_t>, std::vector<float>>;

struct Fixture {
    std::filesystem::path path;
    uint32_t dimension;
    uint32_t rows;
    uint32_t pages;
    std::vector<float> vectors;

    Fixture(const std::filesystem::path &root, uint32_t dimension_, uint32_t rows_, uint32_t pages_)
        : path(root), dimension(dimension_), rows(rows_), pages(pages_), vectors(size_t(rows) * dimension) {
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t component = 0; component < dimension; ++component) {
                vectors[size_t(row) * dimension + component] = float((row * 17 + component * 31) % 1009);
            }
        }
        char error[1024] = {};
        if (vortex_spfresh_build(path.c_str(), vectors.data(), dimension, rows, 64, pages, 4, error) != 0) {
            throw std::runtime_error(error);
        }
    }

    NativeHandle open() const {
        char error[1024] = {};
        void *handle = nullptr;
        if (vortex_spfresh_open(path.c_str(), dimension, rows, pages, &handle, error) != 0) {
            throw std::runtime_error(error);
        }
        return NativeHandle(handle);
    }

    Hits search(void *handle,
                uint32_t row,
                uint32_t max_check = 4096,
                uint32_t internal_results = 64,
                uint32_t k = 5) const {
        Hits hits {std::vector<int32_t>(k), std::vector<float>(k)};
        char error[1024] = {};
        if (vortex_spfresh_search(handle,
                                  vectors.data() + size_t(row) * dimension,
                                  dimension,
                                  1,
                                  k,
                                  max_check,
                                  internal_results,
                                  pages,
                                  hits.first.data(),
                                  hits.second.data(),
                                  error) != 0) {
            throw std::runtime_error(error);
        }
        require(hits.first[0] == static_cast<int32_t>(row) && hits.second[0] == 0.0F,
                "Search did not return the original nearest row");
        return hits;
    }
};

SpFreshWorkspaceStats
cached(void *handle, const Fixture &fixture, uint32_t max_check = 4096, uint32_t internal_results = 64) {
    const auto stats = vortex_spfresh_test_workspaces(handle);
    require(stats.thread_detached, "Upstream TLS retained a workspace after return");
    require(stats.postings && stats.heads, "Search did not retain handle-owned workspaces");
    // Upstream rounds the hash capacity to the next strictly larger power of two.
    require(stats.check_capacity > max_check && stats.check_capacity <= max_check * 2 &&
                stats.internal_results == internal_results &&
                stats.posting_buffer_bytes == 0,
            "Retained workspace has the wrong query capacity");
    return stats;
}

void same_workspace(const SpFreshWorkspaceStats &first, const SpFreshWorkspaceStats &second) {
    require(first.postings == second.postings && first.heads == second.heads,
            "Unchanged query options reallocated workspaces");
}

void test_reuse_and_handle_isolation(const Fixture &first, const Fixture &second) {
    auto a = first.open();
    auto b = second.open();
    const auto expected = first.search(a.get(), 7);
    const auto original = cached(a.get(), first);
    require(first.search(a.get(), 7) == expected, "Repeated search changed ranked hits");
    same_workspace(original, cached(a.get(), first));
    second.search(b.get(), 9);
    const auto other = cached(b.get(), second);
    require(other.postings != original.postings && other.heads != original.heads,
            "Different handles shared workspaces");
    require(first.search(a.get(), 7) == expected, "Another handle contaminated results");
    same_workspace(original, cached(a.get(), first));
    same_workspace(other, cached(b.get(), second));
    first.search(a.get(), 11, 4096, 64, 10);
    same_workspace(original, cached(a.get(), first));
}

void test_option_changes(const Fixture &fixture) {
    auto handle = fixture.open();
    for (const auto [max_check, probes] : std::array<std::pair<uint32_t, uint32_t>, 9> {{{1024, 16},
                                                                                         {8192, 16},
                                                                                         {8192, 128},
                                                                                         {65536, 128},
                                                                                         {8192, 128},
                                                                                         {8192, 32},
                                                                                         {4096, 64},
                                                                                         {4096, 128},
                                                                                         {1024, 128}}}) {
        auto control = fixture.open();
        const auto expected = fixture.search(control.get(), 7, max_check, probes);
        const auto control_state = cached(control.get(), fixture, max_check, probes);
        require(fixture.search(handle.get(), 7, max_check, probes) == expected,
                "Changed query options differ from a freshly opened control");
        const auto state = cached(handle.get(), fixture, max_check, probes);
        require(state.head_check_capacity == control_state.head_check_capacity,
                "Changed max_check retained a stale BKT hash capacity");
        require(fixture.search(handle.get(), 7, max_check, probes) == expected,
                "Changed query options do not repeat");
        same_workspace(state, cached(handle.get(), fixture, max_check, probes));
    }
}

void test_error_cleanup(const Fixture &fixture) {
    auto handle = fixture.open();
    const auto expected = fixture.search(handle.get(), 7);
    cached(handle.get(), fixture);
    std::vector<float> queries(fixture.vectors.begin() + 7 * fixture.dimension,
                               fixture.vectors.begin() + 9 * fixture.dimension);
    queries[fixture.dimension] = std::numeric_limits<float>::quiet_NaN();
    std::array<int32_t, 10> ids {};
    std::array<float, 10> distances {};
    char error[1024] = {};
    require(vortex_spfresh_search(handle.get(),
                                  queries.data(),
                                  fixture.dimension,
                                  2,
                                  5,
                                  4096,
                                  64,
                                  fixture.pages,
                                  ids.data(),
                                  distances.data(),
                                  error) != 0 &&
                std::string(error).find("Non-finite") != std::string::npos,
            "Invalid later batch vector was accepted");
    const auto failed = vortex_spfresh_test_workspaces(handle.get());
    require(!failed.postings && !failed.heads && failed.thread_detached,
            "Failed search retained a partially used workspace");
    require(fixture.search(handle.get(), 7) == expected, "Failed search contaminated the next call");
    const auto before = cached(handle.get(), fixture);
    require(vortex_spfresh_search(handle.get(),
                                  queries.data(),
                                  fixture.dimension,
                                  1,
                                  5,
                                  4096,
                                  64,
                                  fixture.pages - 1,
                                  ids.data(),
                                  distances.data(),
                                  error) != 0,
            "A smaller posting buffer page limit was accepted");
    same_workspace(before, cached(handle.get(), fixture));
}

void test_thread_migration_and_destruction(const Fixture &fixture) {
    auto handle = fixture.open();
    const auto expected = fixture.search(handle.get(), 7);
    const auto original = cached(handle.get(), fixture);
    std::exception_ptr error;
    std::thread worker([&] {
        try {
            require(fixture.search(handle.get(), 7) == expected, "Thread migration changed hits");
            same_workspace(original, cached(handle.get(), fixture));
        } catch (...) {
            error = std::current_exception();
        }
    });
    worker.join();
    if (error) {
        std::rethrow_exception(error);
    }
    require(fixture.search(handle.get(), 7) == expected, "Worker TLS contaminated the caller");
    same_workspace(original, cached(handle.get(), fixture));
    const auto live = original.live_posting_workspaces;
    std::thread closer([owned = std::move(handle)]() mutable { owned.reset(); });
    closer.join();
    require(vortex_spfresh_test_workspaces(nullptr).live_posting_workspaces == live - 1,
            "Closing on another thread leaked the handle workspace");
    for (int repeat = 0; repeat < 8; ++repeat) {
        auto fresh = fixture.open();
        const auto unopened = vortex_spfresh_test_workspaces(fresh.get());
        require(!unopened.postings && !unopened.heads, "New handle inherited a previous cache");
        require(fixture.search(fresh.get(), 7) == expected, "Reopened handle changed hits");
        cached(fresh.get(), fixture);
    }
}

void test_filtered_search(const Fixture &fixture) {
    auto handle = fixture.open();
    const auto all = fixture.search(handle.get(), 7, 4096, 256, 256);
    std::vector<uint8_t> allowed((fixture.rows + 7) / 8, 0xff);
    if (fixture.rows % 8) {
        allowed.back() = (1u << (fixture.rows % 8)) - 1;
    }
    for (size_t rank = 0; rank < 5; ++rank) {
        const auto id = all.first[rank];
        require(id >= 0, "Fixture returned too few neighbors");
        allowed[id / 8] &= ~(uint8_t(1) << (id % 8));
    }
    std::array<int32_t, 5> ids {};
    std::array<float, 5> distances {};
    char error[1024] = {};
    auto search = [&](uint32_t bytes) {
        return vortex_spfresh_search_filtered(handle.get(),
                                              fixture.vectors.data() + 7 * fixture.dimension,
                                              fixture.dimension,
                                              1,
                                              ids.size(),
                                              4096,
                                              256,
                                              fixture.pages,
                                              allowed.data(),
                                              bytes,
                                              ids.data(),
                                              distances.data(),
                                              error);
    };
    require(search(allowed.size()) == 0, error);
    for (size_t rank = 0; rank < ids.size(); ++rank) {
        require(ids[rank] == all.first[rank + 5] && distances[rank] == all.second[rank + 5],
                "Filtered search did not retrieve farther eligible neighbors");
    }
    require(search(allowed.size() - 1) != 0, "Truncated filter bitmap was accepted");
    std::fill(allowed.begin(), allowed.end(), 0);
    require(search(allowed.size()) == 0, error);
    for (auto id : ids) {
        require(id == -1, "Empty filter admitted a head or posting");
    }
    // Head IDs and posting IDs must be tested in the same global ID domain.
    for (uint32_t row : {0u, 7u, 32u, 64u, 129u, 242u}) {
        allowed[row / 8] |= uint8_t(1) << (row % 8);
        require(search(allowed.size()) == 0, error);
        for (auto id : ids) {
            require(id == -1 || id == int32_t(row), "Filter leaked a native ID");
        }
        allowed[row / 8] = 0;
    }
    require(fixture.search(handle.get(), 7, 4096, 256, 256) == all,
            "Retained workspace leaked its previous filter");
    require(vortex_spfresh_test_workspaces(handle.get()).thread_detached, "Filtered call leaked TLS");
}

void test_detached_plan(const Fixture &fixture) {
    auto handle = fixture.open();
    std::vector<float> query(fixture.vectors.begin() + 7 * fixture.dimension,
                             fixture.vectors.begin() + 8 * fixture.dimension);
    std::vector<uint8_t> mask((fixture.rows + 7) / 8, 0x55);
    if (fixture.rows % 8) mask.back() &= (1u << (fixture.rows % 8)) - 1;
    std::array<int32_t, 5> expected_ids {}, ids {};
    std::array<float, 5> expected_distances {}, distances {};
    char error[1024] = {};
    require(vortex_spfresh_search_filtered(handle.get(), query.data(), fixture.dimension, 1, 5, 4096, 64,
                                            fixture.pages, mask.data(), mask.size(), expected_ids.data(),
                                            expected_distances.data(), error) == 0, error);

    // No indexed row has this ID. Preparing another plan must leave the scorer's table alone.
    auto *workspace = static_cast<SPTAG::SPANN::ExtraWorkSpace *>(
        const_cast<void *>(vortex_spfresh_test_workspaces(handle.get()).postings));
    require(workspace && !workspace->m_deduper.CheckAndSet(fixture.rows), "Unexpected visited row");
    void *raw = nullptr;
    const SpFreshPostingRange *ranges = nullptr;
    uint32_t count = 0;
    require(vortex_spfresh_prepare(handle.get(), query.data(), fixture.dimension, 5, 4096, 64,
                                    fixture.pages, mask.data(), mask.size(), &raw, &ranges, &count, error) == 0, error);
    std::unique_ptr<void, decltype(&vortex_spfresh_free_plan)> plan(raw, vortex_spfresh_free_plan);
    require(vortex_spfresh_test_workspaces(handle.get()).postings == workspace, "Prepare replaced the workspace");
    require(workspace->m_deduper.CheckAndSet(fixture.rows), "Preparing a plan reset the scoring table");
    require(count > 0 && count <= 64, "Detached query did not select postings");
    std::fill(query.begin(), query.end(), 0);
    std::fill(mask.begin(), mask.end(), 0);
    fixture.search(handle.get(), 11, 1024, 32);

    std::ifstream file(fixture.path / "postings.bin", std::ios::binary);
    std::vector<std::vector<uint32_t>> blocks(count);
    std::vector<SpFreshPostingBuffer> buffers(count);
    for (size_t i = 0; i < count; ++i) {
        blocks[i].resize(ranges[i].length / sizeof(uint32_t));
        file.seekg(ranges[i].offset);
        file.read(reinterpret_cast<char *>(blocks[i].data()), ranges[i].length);
        require(bool(file), "Cannot read a planned test extent");
        buffers[i] = {reinterpret_cast<const uint8_t *>(blocks[i].data()), ranges[i].length};
    }
    const auto score = [&](uint32_t n) {
        return vortex_spfresh_score(plan.get(), buffers.data(), n, ids.size(), ids.data(), distances.data(), error);
    };
    require(score(count - 1) != 0, "Score accepted missing ranges");
    --buffers[0].length;
    require(score(count) != 0, "Score accepted a short buffer");
    ++buffers[0].length;
    ++buffers[0].data;
    require(score(count) != 0, "Score accepted a misaligned buffer");
    --buffers[0].data;
    require(score(count) == 0, error);
    require(ids == expected_ids && distances == expected_distances,
            "An interleaved search or mutated caller buffers changed the detached plan");
    require(score(count) != 0, "A consumed query plan was scored twice");
}

void test_unfiltered_posting_radius(const Fixture &fixture) {
    require(fixture.dimension == 1 && fixture.rows == 128, "Invalid unfiltered routing fixture");
    auto handle = fixture.open();
    for (uint32_t row = 0; row < fixture.rows; ++row) {
        const float query = fixture.vectors[row] + 0.125F;
        std::vector<std::pair<double, uint32_t>> expected;
        for (uint32_t candidate = 0; candidate < fixture.rows; ++candidate) {
            const auto delta = double(fixture.vectors[candidate]) - query;
            expected.emplace_back(delta * delta, candidate);
        }
        std::sort(expected.begin(), expected.end());
        std::array<int32_t, 10> ids {};
        std::array<float, 10> distances {};
        char error[1024] = {};
        require(vortex_spfresh_search(handle.get(),
                                      &query,
                                      fixture.dimension,
                                      1,
                                      ids.size(),
                                      4096,
                                      64,
                                      fixture.pages,
                                      ids.data(),
                                      distances.data(),
                                      error) == 0,
                error);
        for (size_t rank = 0; rank < ids.size(); ++rank) {
            require(ids[rank] == int32_t(expected[rank].second),
                    "Nearest head radius pruned a closer unfiltered posting");
        }
        cached(handle.get(), fixture);
    }
}

void test_masked_posting_radius(const Fixture &fixture) {
    require(fixture.dimension == 1 && fixture.rows == 128, "Invalid masked routing fixture");
    std::array<uint64_t, 64> heads {};
    std::ifstream input(fixture.path / "head_ids.bin", std::ios::binary);
    input.read(reinterpret_cast<char *>(heads.data()), sizeof(heads));
    require(bool(input) && input.peek() == std::ifstream::traits_type::eof(), "Invalid fixture head IDs");
    std::vector<bool> is_head(fixture.rows, false);
    for (auto head : heads) {
        require(head < fixture.rows && !is_head[head], "Invalid fixture head ID");
        is_head[head] = true;
    }
    auto handle = fixture.open();
    for (auto head : heads) {
        const float query = fixture.vectors[head] + 0.125F;
        std::vector<std::pair<double, uint32_t>> eligible;
        for (uint32_t row = 0; row < fixture.rows; ++row) {
            if (!is_head[row]) {
                const auto delta = double(fixture.vectors[row]) - query;
                eligible.emplace_back(delta * delta, row);
            }
        }
        std::sort(eligible.rbegin(), eligible.rend());
        eligible.resize(16);
        std::sort(eligible.begin(), eligible.end());
        std::vector<uint8_t> allowed((fixture.rows + 7) / 8, 0);
        for (const auto &entry : eligible) {
            allowed[entry.second / 8] |= uint8_t(1) << (entry.second % 8);
        }
        std::array<int32_t, 4> ids {};
        std::array<float, 4> distances {};
        char error[1024] = {};
        require(vortex_spfresh_search_filtered(handle.get(),
                                               &query,
                                               fixture.dimension,
                                               1,
                                               ids.size(),
                                               4096,
                                               64,
                                               fixture.pages,
                                               allowed.data(),
                                               allowed.size(),
                                               ids.data(),
                                               distances.data(),
                                               error) == 0,
                error);
        for (size_t rank = 0; rank < ids.size(); ++rank) {
            require(ids[rank] == int32_t(eligible[rank].second),
                    "Filtered search missed an eligible posting");
        }
        const auto stats = vortex_spfresh_test_workspaces(handle.get());
        require(stats.thread_detached && stats.postings && !stats.heads && stats.direct_heads > 0 && stats.direct_heads <= 16,
                "Sparse route did not retain a private posting workspace");
    }
    fixture.search(handle.get(), 7);
}

template <typename Value>
void write_value(std::ofstream &out, Value value) {
    out.write(reinterpret_cast<const char *>(&value), sizeof(value));
}

std::ofstream fixture_file(const std::filesystem::path &path) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    return out;
}

struct RoutingFixture {
    static constexpr int32_t heads = 8192;
    static constexpr int32_t probes = 64;
    static constexpr int32_t check = 4096;
    static constexpr int32_t rows = heads + probes + 2;
    static constexpr int32_t pages = 12;
    static constexpr int32_t boundary_member = rows - 1;
    static constexpr int32_t near_replica = probes + 2;
    static constexpr int32_t header_pages = (16 + heads * 12 + 4095) / 4096;
    std::filesystem::path path;

    explicit RoutingFixture(const std::filesystem::path &path_) : path(path_) {
        require(std::filesystem::create_directory(path), "Cannot create routing fixture");
        auto vectors = fixture_file(path / "vectors.bin");
        auto ids = fixture_file(path / "head_ids.bin");
        auto deletes = fixture_file(path / "deletes.bin");
        auto tree = fixture_file(path / "tree.bin");
        for (int32_t value : {heads, 1}) write_value(vectors, value);
        for (int32_t value : {0, heads, 1}) write_value(deletes, value);
        // A single root with leaves ordered by their distance to query zero.
        for (int32_t value : {1, 0, heads + 2, heads, 1, heads + 1}) write_value(tree, value);
        for (int32_t head = 0; head < heads; ++head) {
            write_value(vectors, static_cast<float>(head));
            write_value(ids, static_cast<uint64_t>(head));
            write_value(deletes, int8_t(-1));
            for (int32_t value : {head, -1, -1}) write_value(tree, value);
        }
        for (int32_t value : {-1, -1, -1}) write_value(tree, value);
        graph(false);
        postings(false);
    }

    void graph(bool expand_at_boundary) const {
        auto out = fixture_file(path / "graph.bin");
        write_value(out, heads);
        write_value(out, int32_t(4));
        for (int32_t head = 0; head < heads; ++head) {
            const auto neighbors = expand_at_boundary && head == check - 3
                ? std::array<int32_t, 4>{heads - 3, heads - 2, heads - 1, -1}
                : std::array<int32_t, 4>{-1, -1, -1, -1};
            for (auto node : neighbors) write_value(out, node);
        }
    }

    void postings(bool alias_payload, bool extra_replica = false) const {
        auto out = fixture_file(path / "postings.bin");
        constexpr uint16_t extra_offset = (rows - heads) * 8;
        for (int32_t value : {heads, rows, 1, header_pages}) write_value(out, value);
        for (int32_t head = 0; head < heads; ++head) {
            const bool replica = extra_replica && head == near_replica;
            const bool covers_head_one = extra_replica && head == 2;
            const int32_t slot = head >= 1 && head <= probes + 1 ? head - 1
                : (head == check - 1 || head == check || replica ? probes + 1 : -1);
            const int32_t count = alias_payload || covers_head_one ? 2 : (slot >= 0 ? 1 : 0);
            const bool crosses_page = !alias_payload && (head == check - 1 || replica);
            const uint16_t offset = crosses_page ? 4092 : covers_head_one ? extra_offset
                : (alias_payload || slot < 0 ? 0 : slot * 8);
            write_value(out, int32_t(0));
            write_value(out, offset);
            write_value(out, count);
            const uint16_t page_count = count == 0 ? 0 : (crosses_page ? 2 : 1);
            write_value(out, page_count);
        }
        out.seekp(header_pages * 4096);
        for (int32_t slot = 0; slot < rows - heads; ++slot) {
            write_value(out, heads + slot);
            write_value(out, static_cast<float>(slot) + 0.25F);
        }
        if (extra_replica) {
            write_value(out, heads + 1);
            write_value(out, 1.25F);
            write_value(out, int32_t(1));
            write_value(out, 1.0F);
        }
        out.seekp(header_pages * 4096 + 4092);
        write_value(out, boundary_member);
        write_value(out, static_cast<float>(boundary_member - heads) + 0.25F);
        out.seekp((header_pages + 2) * 4096 - 1);
        write_value(out, uint8_t(0));
    }

    NativeHandle open() const {
        char error[1024] = {};
        void *handle = nullptr;
        require(vortex_spfresh_open(path.c_str(), 1, rows, pages, &handle, error) == 0, error);
        return NativeHandle(handle);
    }
};

void test_filtered_routing_budget(const std::filesystem::path &path) {
    const RoutingFixture fixture(path);
    constexpr auto heads = RoutingFixture::heads;
    constexpr auto check = RoutingFixture::check;
    constexpr auto rows = RoutingFixture::rows;
    constexpr auto pages = RoutingFixture::pages;
    constexpr auto probes = RoutingFixture::probes;
    // The boundary member is replicated in two lists, so it contributes two slots.
    uint64_t member_bytes = (rows - heads + 1) * sizeof(int32_t);
    const auto run = [&](void *handle, const std::vector<int32_t> &allowed,
                         std::array<int32_t, 4> expected,
                         uint32_t limit = RoutingFixture::check, uint32_t shortlist = RoutingFixture::probes,
                         float query = 0) {
        std::vector<uint8_t> mask((rows + 7) / 8);
        for (auto row : allowed) mask[row / 8] |= uint8_t(1) << (row % 8);
        std::array<int32_t, 4> ids {};
        std::array<float, 4> distances {};
        char error[1024] = {};
        require(vortex_spfresh_search_filtered(handle, &query, 1, 1, ids.size(), limit, shortlist,
                                               pages, mask.data(), mask.size(), ids.data(), distances.data(), error) == 0,
                error);
        require(ids == expected, "Sparse filter changed the budget boundary's ranked hits");
        for (size_t rank = 0; rank < ids.size() && ids[rank] >= 0; ++rank) {
            const auto id = ids[rank];
            const float value = id < heads ? static_cast<float>(id) : static_cast<float>(id - heads) + 0.25F;
            const float delta = value - query;
            require(distances[rank] == delta * delta, "Incorrect boundary candidate distance");
        }
        const auto stats = vortex_spfresh_test_workspaces(handle);
        require(stats.checked_leaves + stats.direct_head_distances <= limit,
                "Filtered search exceeded the head-check budget");
        require(stats.selected_postings <= shortlist && stats.posting_buffer_bytes == 0,
                "Filtered routing changed the posting or page budget");
        const auto owner_bytes = (rows + 1) * sizeof(size_t) + heads * sizeof(int32_t) + member_bytes;
        require(stats.posting_member_bytes == member_bytes && stats.posting_owner_bytes == owner_bytes,
                "Routing metadata did not meet the posting and owner bounds");
        return stats;
    };
    const auto with_far_heads = [&](std::vector<int32_t> allowed, uint32_t row_limit) {
        std::vector<bool> included(heads);
        for (auto head : allowed) included[head] = true;
        for (int32_t head = heads - row_limit; head < heads && allowed.size() <= row_limit; ++head) {
            if (!included[head]) allowed.push_back(head);
        }
        require(allowed.size() > row_limit, "Fixture must exceed the allowed-row budget");
        return allowed;
    };

    {
        auto handle = fixture.open();
        require(vortex_spfresh_test_workspaces(handle.get()).posting_member_bytes == member_bytes,
                "Routing membership must be prepared before querying");
        const auto empty = run(handle.get(), {}, {-1, -1, -1, -1});
        require(empty.direct_heads == 0 && !empty.heads && empty.posting_pages == 0, "Empty filter did search work");

        const auto member = run(handle.get(), {RoutingFixture::boundary_member},
                                {RoutingFixture::boundary_member, -1, -1, -1});
        require(member.direct_heads == 1 && member.posting_distances == 1 && member.posting_pages == 1,
                "Routing did not choose the replica with fewer pages");

        const auto mixed = run(handle.get(), {check - 1, RoutingFixture::boundary_member, heads - 1},
                               {RoutingFixture::boundary_member, check - 1, heads - 1, -1});
        require(mixed.direct_heads == 3 && mixed.direct_head_distances == 2 && mixed.selected_postings == 2 &&
                    mixed.posting_distances == 1 && mixed.posting_pages == 3,
                "Direct routing lost a head row or scored a replica twice");

        std::vector<int32_t> posting_rows;
        for (int32_t id = heads; id < heads + probes; ++id) posting_rows.push_back(id);
        const std::array<int32_t, 4> top {heads, heads + 1, heads + 2, heads + 3};
        const auto exactly = run(handle.get(), posting_rows, top);
        require(exactly.direct_heads == probes && exactly.selected_postings == probes &&
                    exactly.posting_distances == probes && exactly.posting_pages == probes && !exactly.heads,
                "64 distinct owners did not use the bounded direct route");
        posting_rows.push_back(heads + probes);
        posting_rows.push_back(probes + 1);
        const auto ranked = run(handle.get(), posting_rows,
                                {probes + 1, heads + probes, heads + probes - 1, heads + probes - 2},
                                check, probes, probes + 1);
        require(ranked.direct_heads == probes && ranked.checked_leaves == 0 && ranked.selected_postings == probes &&
                    ranked.direct_head_distances == probes + 1,
                "Ranked owners did not score each preferred head exactly once");

        const auto tied = run(handle.get(), posting_rows, {heads + 33, heads + 32, heads + 34, heads + 31},
                              check, probes, 33);
        const auto& selected = static_cast<const SPTAG::SPANN::ExtraWorkSpace*>(tied.postings)->m_postingIDs;
        require(selected.size() == probes && selected.back() == 1,
                "The ranked owner cutoff did not break an equal-distance tie by head ordinal");

        std::vector<int32_t> allowed_at_limit;
        for (int32_t head = check; head < heads; ++head) allowed_at_limit.push_back(head);
        const auto at_row_limit = run(handle.get(), allowed_at_limit, {check, check + 1, check + 2, check + 3});
        require(at_row_limit.direct_heads == probes && at_row_limit.checked_leaves == 0 &&
                    at_row_limit.direct_head_distances == check,
                "An exact allowed-row budget did not admit all preferred head scores");

        const auto at_boundary = run(handle.get(), with_far_heads({check - 1, check}, check),
                                     {check - 1, -1, -1, -1});
        require(at_boundary.direct_heads == -1 && at_boundary.checked_leaves == check &&
                    at_boundary.selected_postings == 1,
                "BKT lost the last admitted tree leaf");
        require(run(handle.get(), {}, {-1, -1, -1, -1}).checked_leaves == 0,
                "Direct search reported stale BKT checks from the same handle");
        const auto small = run(handle.get(), with_far_heads({3, 4}, 4), {3, -1, -1, -1}, 4, 4);
        require(small.direct_heads == -1 && small.checked_leaves == 4 && small.selected_postings == 1,
                "BKT exceeded the shortened initial tree budget");
        const auto row_limit = run(handle.get(), {1, 2, 3, heads, heads + 1}, {heads, 1, heads + 1, 2}, 4, 4);
        require(row_limit.direct_heads == -1 && row_limit.checked_leaves == 4,
                "Direct owner lookups exceeded the row-check budget");
    }

    // Two graph neighbors spend the last two checks. A third neighbor and the
    // next tree leaf would exceed the same budget. Keep the two queued hits.
    fixture.graph(true);
    {
        auto handle = fixture.open();
        const auto queued = run(handle.get(), with_far_heads({check - 3, check - 2, heads - 3, heads - 2, heads - 1}, check),
                                {check - 3, heads - 3, heads - 2, -1});
        require(queued.direct_heads == -1 && queued.checked_leaves == check && queued.selected_postings == 0,
                "BKT did not finish only the admitted graph neighbors at the cap");
    }

    // Head 2 already covers row 1. Reuse that redundant slot for the nearer
    // replica of the boundary row, whose preferred posting is far away.
    fixture.postings(false, true);
    member_bytes += 2 * sizeof(int32_t);
    {
        auto handle = fixture.open();
        constexpr auto member = RoutingFixture::boundary_member;
        constexpr float query = float(probes + 1) + 0.25F;
        std::vector<int32_t> allowed = {member};
        for (int32_t head = 1; head <= probes; ++head) allowed.push_back(head);
        const auto replica = run(handle.get(), allowed, {member, probes, probes - 1, probes - 2}, check, probes, query);
        const auto& selected = static_cast<const SPTAG::SPANN::ExtraWorkSpace*>(replica.postings)->m_postingIDs;
        require(replica.direct_head_distances == probes + 3 && replica.checked_leaves == 0 &&
                    selected.size() == probes && selected.back() == RoutingFixture::near_replica &&
                    std::find(selected.begin(), selected.end(), 1) == selected.end(),
                "Ranked routing did not consider the closer replica");

        for (int32_t head = probes + 1; head < check - 1; ++head) allowed.push_back(head);
        const std::array<int32_t, 4> exact = {member, probes + 1, probes + 2, probes};
        const auto full = run(handle.get(), allowed, exact, check, probes, query);
        require(allowed.size() == check - 1 && full.direct_head_distances == check && full.checked_leaves == 0,
                "Exactly MaxCheck distinct matching heads did not use ranked routing");

        allowed.push_back(heads - 1);
        const auto overflow = run(handle.get(), allowed, exact, check, probes, query);
        require(allowed.size() == check && overflow.direct_heads == -1 && overflow.direct_head_distances == 0 &&
                    overflow.checked_leaves > 0,
                "An excess matching head did not select the bounded BKT route before scoring");
    }

    fixture.postings(true);
    char error[1024] = {};
    void *output = nullptr;
    const int status = vortex_spfresh_open(fixture.path.c_str(), 1, rows, pages, &output, error);
    const NativeHandle handle(output);
    require(status != 0 && !handle && std::string(error).find("posting file bound") != std::string::npos,
            "Aliased posting ranges enlarged the member table past the file-derived bound");
}

void test_large_initialization_score(const std::filesystem::path &path) {
    constexpr uint32_t rows = 128;
    constexpr uint32_t dimension = rows;
    std::vector<float> vectors(size_t(rows) * dimension);
    // Each pairwise distance fits in a float. The initialization score can exceed MaxDist.
    for (uint32_t row = 0; row < rows; ++row) {
        vectors[size_t(row) * dimension + row] = 8e17F;
    }
    char error[1024] = {};
    require(vortex_spfresh_build(path.c_str(), vectors.data(), dimension, rows, 64, 12, 1, error) == 0, error);
}

void test_head_navigation(const Fixture &fixture) {
    auto handle = fixture.open();
    char error[1024] = {};
    std::vector<int32_t> heads(64, -1);
    const auto query = fixture.vectors.data() + 7 * fixture.dimension;
    require(
        vortex_spfresh_search_heads(handle.get(), query, fixture.dimension, 4096, 64, heads.data(), error) ==
            0,
        error);
    for (auto id : heads) {
        require(id >= 0 && id < 64, "Head navigation returned a full vector ID");
    }
    const auto first = heads;
    const auto stats = vortex_spfresh_test_workspaces(handle.get());
    require(stats.thread_detached && stats.postings == nullptr && stats.heads != nullptr,
            "Head-only navigation allocated posting workspace or leaked TLS");
    fixture.search(handle.get(), 7, 4096, 64);
    require(
        vortex_spfresh_search_heads(handle.get(), query, fixture.dimension, 8192, 64, heads.data(), error) ==
            0,
        error);
    require(heads == first, "Head search changed after a full search");
    require(vortex_spfresh_search_heads(handle.get(),
                                        query,
                                        fixture.dimension + 1,
                                        4096,
                                        64,
                                        heads.data(),
                                        error) != 0,
            "Head search accepted a mismatched dimension");
    require(vortex_spfresh_test_workspaces(handle.get()).thread_detached, "Head search failure leaked TLS");
}

void test_concurrent_handles(const Fixture &first, const Fixture &second) {
    auto a = first.open();
    auto b = second.open();
    std::array<std::exception_ptr, 4> errors {};
    std::vector<std::thread> threads;
    for (size_t worker = 0; worker < errors.size(); ++worker) {
        threads.emplace_back([&, worker] {
            try {
                const auto &fixture = worker % 2 == 0 ? first : second;
                auto *handle = worker % 2 == 0 ? a.get() : b.get();
                for (uint32_t repeat = 0; repeat < 20; ++repeat) {
                    fixture.search(handle,
                                   7 + worker,
                                   repeat % 3 == 0 ? 8192 : 4096,
                                   repeat % 2 == 0 ? 16 : 128);
                    require(vortex_spfresh_test_workspaces(handle).thread_detached,
                            "Concurrent call left a workspace in its worker TLS");
                }
            } catch (...) {
                errors[worker] = std::current_exception();
            }
        });
    }
    for (auto &thread : threads) {
        thread.join();
    }
    for (const auto &error : errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
}
} // namespace

int main() {
    try {
        Scratch scratch;
        const Fixture first(scratch.path / "first", 8, 256, 12);
        const Fixture second(scratch.path / "second", 16, 320, 4);
        const Fixture masked(scratch.path / "masked", 1, 128, 12);
        test_reuse_and_handle_isolation(first, second);
        test_option_changes(first);
        test_error_cleanup(first);
        test_filtered_search(first);
        test_detached_plan(first);
        test_unfiltered_posting_radius(masked);
        test_masked_posting_radius(masked);
        test_filtered_routing_budget(scratch.path / "routing-budget");
        test_large_initialization_score(scratch.path / "large-initialization-score");
        test_thread_migration_and_destruction(first);
        test_concurrent_handles(first, second);
        test_head_navigation(first);
        const auto final = vortex_spfresh_test_workspaces(nullptr);
        require(final.thread_detached && final.live_posting_workspaces == 0,
                "Tests leaked thread-local or handle-owned workspaces");
        std::cout << "11 workspace, filter and head checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
