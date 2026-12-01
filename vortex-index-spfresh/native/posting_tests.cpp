// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include "bridge.h"
#include "posting_io.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "inc/Core/SPANN/Index.h"
#include "inc/Core/SPANN/ExtraStaticSearcher.h"

namespace {
void require(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <class F>
void rejects(F &&function, const char *message) {
    try {
        function();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error(message);
}

struct Scratch {
    std::filesystem::path path;
    Scratch() {
        const auto pattern = (std::filesystem::temp_directory_path() / "spfresh-posting-XXXXXX").string();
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

void write_bytes(const std::filesystem::path &path, const std::string &bytes) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(bytes.data(), bytes.size());
}

std::string read_bytes(const std::filesystem::path &path) {
    std::ifstream file(path, std::ios::binary);
    require(bool(file), "Cannot read test file");
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void test_posting_cut_preserves_coverage() {
    const std::array<SPTAG::SizeType, 9> rows {0, 1, 2, 3, 0, 2, 4, 5, 5};
    std::vector<SPTAG::Edge> edges(rows.size());
    std::vector<std::atomic_int> replicas(6);
    for (auto &count : replicas) {
        count = 0;
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        edges[i].node = i / 4;
        edges[i].distance = static_cast<float>(i % 4);
        edges[i].tonode = rows[i];
        ++replicas[rows[i]];
    }

    const auto second = edges.begin() + 4;
    const auto third = edges.begin() + 8;
    require(SPTAG::SPANN::CutPostingKeepingCoverage(edges.begin(), second, 2, replicas),
            "Posting cut failed despite having enough redundant replicas");
    require(edges[0].tonode == 1 && edges[1].tonode == 3,
            "Posting cut lost a sole replica or changed the retained order");

    require(SPTAG::SPANN::CutPostingKeepingCoverage(second, third, 3, replicas),
            "Posting cut failed to remove a redundant tail entry");
    require(edges[4].tonode == 0 && edges[5].tonode == 2 && edges[6].tonode == 4 && edges[8].tonode == 5,
            "Posting cut changed the safe prefix or a neighboring posting");
    require(std::all_of(replicas.begin(), replicas.end(), [](const auto &count) { return count == 1; }),
            "Posting cut did not track the remaining replicas across postings");
    require(!SPTAG::SPANN::CutPostingKeepingCoverage(second, second + 3, 2, replicas),
            "Posting cut accepted a capacity that would drop a sole replica");
}

using Range = std::pair<uint64_t, uint64_t>; // (offset, length)
using Request = SPTAG::Helper::AsyncReadRequest;

struct Counters {
    std::vector<Range> logical;
    std::vector<Range> physical;
    std::vector<std::pair<void *, size_t>> destinations;
    unsigned batches = 0;
    int live = 0;
    bool fail_batch = false;
    bool short_read = false;
};

class CountingReader : public vortex_spfresh::PostingFileIO {
public:
    explicit CountingReader(std::shared_ptr<Counters> counters) : counters_(std::move(counters)) {
        ++counters_->live;
    }
    ~CountingReader() override {
        --counters_->live;
    }
    bool BatchReadFile(Request *requests, uint32_t count) override {
        ++counters_->batches;
        for (uint32_t i = 0; i < count; ++i) {
            counters_->logical.emplace_back(requests[i].m_offset, requests[i].m_readSize);
        }
        return !counters_->fail_batch && PostingFileIO::BatchReadFile(requests, count);
    }
protected:
    uint64_t read_at(uint64_t offset, const iovec *parts, int count) override {
        size_t size = 0;
        for (int i = 0; i < count; ++i) {
            size += parts[i].iov_len;
            counters_->destinations.emplace_back(parts[i].iov_base, parts[i].iov_len);
        }
        counters_->physical.emplace_back(offset, size);
        const auto actual = PostingFileIO::read_at(offset, parts, count);
        return counters_->short_read && actual ? actual - 1 : actual;
    }

private:
    std::shared_ptr<Counters> counters_;
};

Request request(uint64_t offset, uint64_t size, char *destination) {
    Request r;
    r.m_offset = offset;
    r.m_readSize = size;
    r.m_buffer = destination;
    return r;
}

void test_reader(const std::filesystem::path &root) {
    const auto path = root / "bytes.bin";
    const auto next = root / "next.bin";
    const std::string bytes("posting\0bytes\n", 14);
    write_bytes(path, bytes);
    write_bytes(next, "next");
    auto counters = std::make_shared<Counters>();
    CountingReader reader(counters);
    require(reader.Initialize(path.c_str(), std::ios::binary | std::ios::in), "Cannot open test file");

    std::array<std::array<char, 4>, 6> out {};
    std::array<Request, 7> requests {
        request(10, 4, out[0].data()), request(2, 4, out[1].data()), request(0, 4, out[2].data()),
        request(4, 2, out[3].data()), request(6, 2, out[4].data()), request(2, 4, out[5].data()),
        request(bytes.size(), 0, nullptr)};
    require(reader.BatchReadFile(requests.data(), requests.size()), "Posting batch failed");
    require(counters->physical == std::vector<Range>{{0, 8}, {10, 4}},
            "Shared and adjacent ranges must coalesce without reading the gap");
    for (size_t i = 0; i < out.size(); ++i) {
        const auto &r = requests[i];
        require(std::string(out[i].data(), r.m_readSize) == bytes.substr(r.m_offset, r.m_readSize),
                "Physical IO order changed a logical result");
    }
    counters->physical.clear();
    require(reader.BatchReadFile(nullptr, 0), "Empty batch failed");
    for (const auto [offset, size] : std::array<Range, 4>{
             {{bytes.size(), 1}, {bytes.size() + 1, 0}, {1, UINT64_MAX}, {UINT64_MAX, 1}}}) {
        std::array<Request, 2> bad {requests.front(), request(offset, size, out[0].data())};
        rejects([&] { reader.BatchReadFile(bad.data(), bad.size()); }, "Invalid batch range was accepted");
    }
    require(counters->physical.empty(), "A batch with a bad extent started reading");
    rejects([&] { reader.ReadBinary(1, nullptr, 0); }, "Read accepted a missing buffer");
    rejects([&] { reader.ReadBinary(1, out[0].data()); }, "Implicit stream position was accepted");
    rejects([&] { reader.WriteBinary(1, "x", 0); }, "Read-only file accepted writes");

    std::filesystem::remove(path);
    write_bytes(path, "replacement");
    require(reader.ReadBinary(4, out[0].data(), 2) == 4 && std::string(out[0].data(), 4) == bytes.substr(2, 4),
            "Posting read reopened a replaced path");
    reader.ShutDown();
    reader.ShutDown();
    rejects([&] { reader.ReadBinary(1, out[0].data(), 0); }, "Closed reader accepted a read");
    require(reader.Initialize(next.c_str(), std::ios::binary | std::ios::in), "Reader failed to reopen");
    require(::truncate(next.c_str(), 2) == 0, "Cannot truncate test file");
    rejects([&] { reader.ReadBinary(4, out[0].data(), 0); }, "Short read was accepted");
    auto prefix = request(0, 2, out[0].data());
    rejects([&] { reader.BatchReadFile(&prefix, 1); }, "Batch accepted a truncated file");
    write_bytes(next, "next");
    write_bytes(root / "empty", "");
    std::filesystem::create_symlink(next, root / "symlink");
    require(::mkfifo((root / "fifo").c_str(), 0600) == 0, "Cannot create test FIFO");
    for (const char *name : {"empty", "symlink", "fifo", "absent"}) {
        require(!reader.Initialize((root / name).c_str(), std::ios::binary | std::ios::in),
                "Invalid posting file was accepted");
        rejects([&] { reader.ReadBinary(1, out[0].data(), 0); }, "Failed open retained a stale descriptor");
    }
    require(!reader.Initialize(root.c_str(), std::ios::binary | std::ios::in), "Directory was accepted");
    require(!reader.Initialize(next.c_str(), std::ios::binary | std::ios::out), "Write mode was accepted");

    constexpr size_t limit = 1 << 20;
    const auto large = root / "large";
    write_bytes(large, std::string(limit + 2, 'x'));
    require(reader.Initialize(large.c_str(), std::ios::binary | std::ios::in), "Cannot open large file");
    std::array<char, 4096> page_a{}, page_b{};
    for (uint64_t second : {0u, 4096u}) {
        std::array<Request, 2> pages{request(0, 4096, page_a.data()), request(second, 4096, page_b.data())};
        counters->destinations.clear();
        counters->physical.clear();
        require(reader.BatchReadFile(pages.data(), pages.size()), "Page batch failed");
        require(counters->physical == std::vector<Range>{{0, second + 4096}},
                "Shared or adjacent pages did not use one physical read");
        require(std::all_of(counters->destinations.begin(), counters->destinations.end(), [&](auto dest) {
                    return (dest.first == page_a.data() || dest.first == page_b.data()) && dest.second == 4096;
                }), "Posting payload was read into storage outside the 8 KiB workspace");
        counters->short_read = true;
        rejects([&] { reader.BatchReadFile(pages.data(), 1); }, "Single range accepted a short physical read");
        rejects([&] { reader.BatchReadFile(pages.data(), 2); }, "Merged ranges accepted a short physical read");
        counters->short_read = false;
    }
    std::vector<char> tiny(IOV_MAX + 1);
    std::vector<Request> adjacent;
    for (size_t i = 0; i < tiny.size(); ++i) {
        adjacent.push_back(request(i, 1, &tiny[i]));
    }
    counters->physical.clear();
    require(reader.BatchReadFile(adjacent.data(), adjacent.size()) &&
                counters->physical == std::vector<Range>{{0, IOV_MAX}, {IOV_MAX, 1}} &&
                std::all_of(tiny.begin(), tiny.end(), [](char value) { return value == 'x'; }),
            "Vectored read crossed the platform segment limit or lost data");
    std::vector<char> body(limit + 1);
    std::array<Request, 3> bounded {request(1, limit - 1, body.data()), request(limit, 1, out[0].data()),
                                    request(limit + 1, 1, out[1].data())};
    counters->physical.clear();
    require(reader.BatchReadFile(bounded.data(), bounded.size()) &&
                counters->physical == std::vector<Range>{{1, limit}, {limit + 1, 1}},
            "Merging adjacent reads exceeded the physical read limit");
    std::array<Request, 2> oversized {request(0, body.size(), body.data()), request(limit + 1, 1, out[0].data())};
    counters->physical.clear();
    require(reader.BatchReadFile(oversized.data(), oversized.size()) &&
                counters->physical == std::vector<Range>{{0, body.size()}, {limit + 1, 1}} && body.back() == 'x',
            "A large independent range must read directly into its destination");
}

// Independent IO oracle for the same probe order and scoring code.
class ReferenceReader : public SPTAG::Helper::SimpleFileIO {
public:
    bool BatchReadFile(Request *requests, uint32_t count) override {
        for (uint32_t i = 0; i < count; ++i) {
            const auto &r = requests[i];
            if (ReadBinary(r.m_readSize, r.m_buffer, r.m_offset) != r.m_readSize) {
                return false;
            }
        }
        return true;
    }
};

struct ReaderFactory {
    using Factory = decltype(SPTAG::SPANN::f_createAsyncIO);
    Factory previous = SPTAG::SPANN::f_createAsyncIO;
    explicit ReaderFactory(Factory factory) {
        SPTAG::SPANN::f_createAsyncIO = std::move(factory);
    }
    ~ReaderFactory() {
        SPTAG::SPANN::f_createAsyncIO = std::move(previous);
    }
};

struct Close {
    void operator()(void *handle) const {
        vortex_spfresh_close(handle);
    }
};
using NativeHandle = std::unique_ptr<void, Close>;
using Hits = std::vector<std::pair<int, float>>;

struct Fixture {
    std::filesystem::path path;
    std::vector<float> vectors;
    static constexpr uint32_t dimension = 8;
    static constexpr uint32_t rows = 4096;
    static constexpr uint32_t pages = 12;
    static constexpr uint32_t heads = 32;

    explicit Fixture(const std::filesystem::path &root) : path(root), vectors(size_t(rows) * dimension) {
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t component = 0; component < dimension; ++component) {
                vectors[size_t(row) * dimension + component] = float((row * 37 + component * 31) % 65521);
            }
        }
        char error[1024] = {};
        require(vortex_spfresh_build(path.c_str(), vectors.data(), dimension, rows, heads, pages, 4, error) ==
                    0,
                error);
    }

    NativeHandle open() const {
        void *handle = nullptr;
        char error[1024] = {};
        require(vortex_spfresh_open(path.c_str(), dimension, rows, pages, &handle, error) == 0, error);
        return NativeHandle(handle);
    }

    Hits search(void *handle, uint32_t row) const {
        std::array<int32_t, 10> ids {};
        std::array<float, 10> distances {};
        char error[1024] = {};
        require(vortex_spfresh_search(handle,
                                      vectors.data() + size_t(row) * dimension,
                                      dimension,
                                      1,
                                      ids.size(),
                                      8192,
                                      64,
                                      pages,
                                      ids.data(),
                                      distances.data(),
                                      error) == 0,
                error);
        Hits hits;
        for (size_t rank = 0; rank < ids.size(); ++rank) {
            hits.emplace_back(ids[rank], distances[rank]);
        }
        return hits;
    }
};

Hits search_postings(const Fixture &fixture,
                     const std::filesystem::path &root,
                     const std::shared_ptr<SPTAG::VectorIndex> &head,
                     const std::shared_ptr<Counters> &counters,
                     bool delta = false,
                     bool truth = false,
                     int posting_stride = 1) {
    std::optional<ReaderFactory> factory;
    if (counters) {
        factory.emplace([counters] { return std::make_shared<CountingReader>(counters); });
    }
    SPTAG::SPANN::ExtraStaticSearcher<float> searcher;
    SPTAG::SPANN::Options options;
    options.m_indexDirectory = root;
    options.m_ssdIndex = "postings.bin";
    options.m_ioThreads = 1;
    options.m_searchPostingPageLimit = Fixture::pages;
    options.m_searchInternalResultNum = Fixture::heads;
    options.m_enableDataCompression = false;
    options.m_enableDeltaEncoding = delta;
    options.m_enablePostingListRearrange = false;
    SPTAG::COMMON::VersionLabel versions;
    require(searcher.LoadIndex(options, versions), "Cannot load posting test index");
    if (counters) {
        require(counters->live == 1, "Posting reader did not belong to the live searcher");
    }
    SPTAG::SPANN::ExtraWorkSpace workspace;
    workspace.Initialize(8192, 4, Fixture::heads, Fixture::pages * 4096, false);
    for (int posting = 0; posting < int(Fixture::heads); posting += posting_stride) {
        if (searcher.CheckValidPosting(posting)) {
            workspace.m_postingIDs.push_back(posting);
        }
    }
    require(!workspace.m_postingIDs.empty(), "Fixture has no populated postings");
    std::reverse(workspace.m_postingIDs.begin(), workspace.m_postingIDs.end());
    if (counters) {
        counters->physical.clear();
    }
    SPTAG::COMMON::QueryResultSet<float> query(fixture.vectors.data() + 7 * Fixture::dimension, 10);
    SPTAG::SPANN::SearchStats stats;
    std::set<int> targets {7, 8, 9};
    std::map<int, std::set<int>> found;
    if (counters && (counters->fail_batch || counters->short_read)) {
        rejects([&] { searcher.SearchIndex(&workspace, query, head, &stats, nullptr, nullptr); },
                "Search accepted a failed batch");
        require(query.GetResult(0)->VID == -1 && stats.m_exCheck == 0, "Search scored a failed batch");
        return {};
    }
    searcher.SearchIndex(&workspace, query, head, &stats, truth ? &targets : nullptr, &found);
    require(stats.m_diskIOCount == workspace.m_postingIDs.size() && stats.m_diskAccessCount > 0,
            "Batched search changed logical read statistics");
    if (counters) {
        require(counters->batches == 1 && counters->logical.size() == workspace.m_postingIDs.size(),
                "Query must submit exactly one request for each selected posting in one batch");
    }
    query.SortResult();
    Hits hits;
    for (int rank = 0; rank < query.GetResultNum(); ++rank) {
        const auto &hit = *query.GetResult(rank);
        hits.emplace_back(hit.VID, hit.Dist);
    }
    return hits;
}

void test_processing(const Fixture &fixture) {
    auto handle = fixture.open();
    auto head = vortex_spfresh_benchmark_index(handle.get()).GetMemoryIndex();
    const auto original_bytes = read_bytes(fixture.path / "postings.bin");
    auto counters = std::make_shared<Counters>();
    const auto expected = [&] {
        ReaderFactory reference([] { return std::make_shared<ReferenceReader>(); });
        return search_postings(fixture, fixture.path, head, nullptr);
    }();
    require(search_postings(fixture, fixture.path, head, nullptr) == expected,
            "The unmodified static SDK factory failed to search the posting file");
    require(search_postings(fixture, fixture.path, head, counters) == expected,
            "Batched reads changed ranked IDs or distances");
    require(std::any_of(counters->logical.begin(), counters->logical.end(),
                        [](auto range) { return range.second > 4096; }) &&
                counters->physical.size() < counters->logical.size(),
            "Real multi-page postings did not share any physical reads");
    require(counters->live == 0, "Posting reader survived its owning searcher");
    counters = std::make_shared<Counters>();
    const auto subset = search_postings(fixture, fixture.path, head, nullptr, false, false, 4);
    require(search_postings(fixture, fixture.path, head, counters, false, false, 4) == subset &&
                counters->logical.size() <= Fixture::heads / 4,
            "A sparse probe plan read an unselected posting or changed ranking");
    for (const auto [delta, truth] : std::array<std::pair<bool, bool>, 2> {{{true, false}, {false, true}}}) {
        const auto control = search_postings(fixture, fixture.path, head, nullptr, delta, truth);
        counters = std::make_shared<Counters>();
        require(search_postings(fixture, fixture.path, head, counters, delta, truth) == control,
                "Writable or diagnostic processing changed ranked results");
    }
    counters = std::make_shared<Counters>();
    counters->fail_batch = true;
    search_postings(fixture, fixture.path, head, counters);
    require(counters->batches == 1 && counters->physical.empty(), "Search retried a failed posting batch");
    counters = std::make_shared<Counters>();
    counters->short_read = true;
    search_postings(fixture, fixture.path, head, counters);
    require(counters->batches == 1 && counters->physical.size() == 1, "Search continued reading after a short read");
    require(read_bytes(fixture.path / "postings.bin") == original_bytes,
            "Search modified immutable postings");
    const auto invalid = fixture.path.parent_path() / "invalid";
    std::filesystem::create_directory(invalid);
    for (bool misaligned : {false, true}) {
        write_bytes(invalid / "postings.bin", original_bytes);
        std::fstream file(invalid / "postings.bin", std::ios::binary | std::ios::in | std::ios::out);
        if (misaligned) {
            const uint16_t offset = 1;
            file.seekp(20);
            file.write(reinterpret_cast<const char *>(&offset), sizeof(offset));
        } else {
            const int page = std::numeric_limits<int>::max() - 1;
            file.seekp(16);
            file.write(reinterpret_cast<const char *>(&page), sizeof(page));
        }
        file.close();
        rejects([&] { search_postings(fixture, invalid, head, std::make_shared<Counters>()); },
                "Malformed posting range was accepted");
    }
}

void test_bridge_ranking(const Fixture &fixture) {
    auto handle = fixture.open();
    for (uint32_t row : {7, 11, 31, 123, 1023, 2047, 4095}) {
        const auto hits = fixture.search(handle.get(), row);
        std::vector<std::pair<float, int>> expected;
        expected.reserve(Fixture::rows);
        for (uint32_t other = 0; other < Fixture::rows; ++other) {
            float distance = 0;
            for (uint32_t d = 0; d < Fixture::dimension; ++d) {
                const float delta = fixture.vectors[row * Fixture::dimension + d] -
                                    fixture.vectors[other * Fixture::dimension + d];
                distance += delta * delta;
            }
            expected.emplace_back(distance, other);
        }
        std::partial_sort(expected.begin(), expected.begin() + hits.size(), expected.end());
        for (size_t rank = 0; rank < hits.size(); ++rank) {
            require(std::make_pair(hits[rank].second, hits[rank].first) == expected[rank],
                    "All-probe bridge query changed a ranked ID or distance");
        }
    }
}
} // namespace

int main() {
    try {
        Scratch scratch;
        test_posting_cut_preserves_coverage();
        test_reader(scratch.path);
        Fixture fixture(scratch.path / "index");
        test_processing(fixture);
        test_bridge_ranking(fixture);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
