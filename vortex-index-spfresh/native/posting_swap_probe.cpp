// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include "bridge.h"
#include "inc/Core/SPANN/Index.h"
#include "inc/Core/SPANN/ExtraStaticSearcher.h"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
constexpr uint32_t max_check = 4096;
constexpr uint32_t probes = 64;
constexpr uint32_t pages = 12;
constexpr size_t max_swaps = 10;
constexpr size_t word_bits = 64;
using Index = SPTAG::SPANN::Index<float>;
using Head = SPTAG::SizeType;
using RankedPosting = Index::RankedPosting;

struct SwapTrace {
    bool eligible = false;
    size_t member_visits = 0;
    size_t duplicate_owners = 0;
    size_t bitmap_bytes = 0;
    std::vector<std::pair<Head, Head>> replacements;
};

template <typename Visit>
void visit_bits(uint64_t bits, size_t first_row, Visit &&visit) {
    while (bits) {
        visit(first_row + __builtin_ctzll(bits));
        bits &= bits - 1;
    }
}

void replace_postings(const SPTAG::SPANN::ExtraStaticSearcher<float> &postings, const uint8_t *allowed,
                      const std::vector<uint8_t> &uncovered_rows, const std::vector<RankedPosting> &ranked,
                      std::vector<RankedPosting> &shortlist, SwapTrace &trace) {
    trace.eligible = true;
    if (std::none_of(uncovered_rows.begin(), uncovered_rows.end(), [](uint8_t bits) { return bits != 0; })) {
        return;
    }

    auto ordered = ranked;
    std::sort(ordered.begin(), ordered.end());
    const size_t heads = ordered.size();
    std::unordered_map<Head, size_t> rank;
    rank.reserve(heads);
    for (size_t i = 0; i < heads; ++i) {
        rank.emplace(ordered[i].second, i);
    }
    std::vector<uint32_t> matching_rows;
    for (size_t byte = 0; byte < uncovered_rows.size(); ++byte) {
        visit_bits(allowed[byte], byte * 8, [&](size_t row) {
            matching_rows.push_back(static_cast<uint32_t>(row));
        });
    }
    if (heads > max_check || matching_rows.size() > max_check || shortlist.size() != probes) {
        throw std::runtime_error("Invalid ranked posting swap input");
    }

    // Keep one bitmap per scored head and reuse three masks throughout the query.
    const size_t words = (matching_rows.size() + word_bits - 1) / word_bits;
    std::vector<uint64_t> bitmaps((heads + 3) * words);
    trace.bitmap_bytes = bitmaps.capacity() * sizeof(uint64_t);
    const auto mask = [&](size_t index) { return bitmaps.data() + index * words; };
    auto *uncovered = mask(heads);
    auto *lost = mask(heads + 1);
    auto *shared = mask(heads + 2);
    std::vector<double> weights(matching_rows.size());
    std::vector<std::vector<size_t>> owners(matching_rows.size());
    for (size_t row = 0; row < matching_rows.size(); ++row) {
        const auto native_row = matching_rows[row];
        const auto [begin, end] = postings.ProbeRowOwners(native_row);
        const size_t word = row / word_bits;
        const auto bit = uint64_t{1} << (row % word_bits);
        if (uncovered_rows[native_row / 8] & (1u << (native_row % 8))) {
            uncovered[word] |= bit;
        }
        size_t nearest = heads;
        trace.member_visits += end - begin;
        for (auto owner = begin; owner != end; ++owner) {
            const size_t head = rank.at(*owner);
            auto &word_mask = mask(head)[word];
            if (word_mask & bit) {
                ++trace.duplicate_owners;
                continue;
            }
            word_mask |= bit;
            owners[row].push_back(head);
            nearest = std::min(nearest, head);
        }
        const double scale = 1.0 + static_cast<double>(nearest) / probes;
        weights[row] = 1.0 / (owners[row].size() * (scale * scale));
    }

    std::vector<size_t> selected;
    for (const auto &posting : shortlist) {
        selected.push_back(rank.at(posting.second));
    }
    std::vector<double> gains(heads, -1.0);
    std::vector<size_t> removals(heads);
    for (size_t attempt = 0; attempt < max_swaps; ++attempt) {
        auto outgoing = selected;
        std::sort(outgoing.begin(), outgoing.end(), std::greater<size_t>());
        std::fill_n(lost, words, 0);
        std::fill_n(shared, words, 0);
        for (const auto old : outgoing) {
            const auto *covered = mask(old);
            for (size_t word = 0; word < words; ++word) {
                shared[word] |= lost[word] & covered[word];
                lost[word] |= covered[word];
            }
        }

        // With a loss, any legal incoming head must own its first row. The full
        // mask checks the rest. Farthest-first iteration preserves the outgoing tie.
        std::fill(removals.begin(), removals.end(), heads);
        size_t redundant = heads;
        for (const auto old : outgoing) {
            const auto *covered = mask(old);
            size_t witness = matching_rows.size();
            for (size_t word = 0; word < words; ++word) {
                lost[word] = covered[word] & ~shared[word];
                if (witness == matching_rows.size() && lost[word]) {
                    witness = word * word_bits + __builtin_ctzll(lost[word]);
                }
            }
            if (witness == matching_rows.size()) {
                redundant = old;
                break;
            }
            trace.member_visits += owners[witness].size();
            for (const auto incoming : owners[witness]) {
                if (removals[incoming] != heads) {
                    continue;
                }
                const auto *candidate = mask(incoming);
                size_t word = 0;
                while (word < words && (lost[word] & ~candidate[word]) == 0) {
                    ++word;
                }
                if (word == words) {
                    removals[incoming] = old;
                }
            }
        }

        size_t best = heads;
        double best_gain = 0.0;
        for (size_t incoming = 0; incoming < heads; ++incoming) {
            if (removals[incoming] == heads && redundant == heads) {
                continue;
            }
            auto &gain = gains[incoming];
            if (gain < 0.0) {
                gain = 0.0;
                const auto *covered = mask(incoming);
                for (size_t word = 0; word < words; ++word) {
                    visit_bits(covered[word] & uncovered[word], word * word_bits, [&](size_t row) {
                        gain += weights[row];
                        ++trace.member_visits;
                    });
                }
            }
            if (gain > best_gain) {
                best = incoming;
                best_gain = gain;
            }
        }
        if (best == heads) {
            break;
        }

        const size_t old = removals[best] == heads ? redundant : removals[best];
        const auto slot = std::find(selected.begin(), selected.end(), old);
        if (slot == selected.end()) {
            throw std::runtime_error("Invalid outgoing posting");
        }
        *slot = best;
        shortlist[slot - selected.begin()] = ordered[best];
        trace.replacements.emplace_back(ordered[old].second, ordered[best].second);

        const auto *covered = mask(best);
        for (size_t word = 0; word < words; ++word) {
            const auto added = covered[word] & uncovered[word];
            uncovered[word] ^= added;
            if (attempt + 1 < max_swaps) {
                visit_bits(added, word * word_bits, [&](size_t row) {
                    trace.member_visits += owners[row].size();
                    for (const auto owner : owners[row]) {
                        gains[owner] = -1.0;
                    }
                });
            }
        }
    }
}

struct ProbeScope {
    const Index::RankedPostingProbe *previous;
    explicit ProbeScope(const Index::RankedPostingProbe &probe)
        : previous(std::exchange(Index::m_rankedPostingProbe, &probe)) {}
    ~ProbeScope() { Index::m_rankedPostingProbe = previous; }
    ProbeScope(const ProbeScope &) = delete;
    ProbeScope &operator=(const ProbeScope &) = delete;
};

template <typename Search>
int with_posting_swaps(int64_t *metrics, int32_t *replacements, char *error, Search &&search) {
    try {
        SwapTrace trace;
        const Index::RankedPostingProbe probe =
            [&](const auto &postings, const auto *allowed, const auto &uncovered, const auto &ranked,
                auto &shortlist) { replace_postings(postings, allowed, uncovered, ranked, shortlist, trace); };
        const ProbeScope scope(probe);
        const int status = search();
        if (status != 0) {
            return status;
        }
        metrics[8] = trace.eligible;
        metrics[9] = trace.member_visits;
        metrics[10] = trace.duplicate_owners;
        metrics[11] = trace.bitmap_bytes;
        metrics[12] = trace.replacements.size();
        for (size_t i = 0; i < trace.replacements.size(); ++i) {
            replacements[i * 2] = trace.replacements[i].first;
            replacements[i * 2 + 1] = trace.replacements[i].second;
        }
        return 0;
    } catch (const std::exception &exception) {
        std::snprintf(error, 1024, "%s", exception.what());
    } catch (...) {
        std::snprintf(error, 1024, "Unknown native posting swap exception");
    }
    return -1;
}
} // namespace

extern "C" int measure_results(void *handle, int64_t *metrics, int32_t *posting_ids, char *error) {
    const auto stats = vortex_spfresh_test_workspaces(handle);
    const auto *workspace = static_cast<const SPTAG::SPANN::ExtraWorkSpace *>(stats.postings);
    if (!stats.thread_detached || !workspace || stats.selected_postings > probes ||
        stats.selected_postings != workspace->m_postingIDs.size()) {
        std::snprintf(error, 1024, "Invalid retained posting shortlist");
        return -1;
    }
    metrics[0] = stats.checked_leaves;
    metrics[1] = stats.selected_postings;
    metrics[2] = stats.direct_heads;
    metrics[3] = stats.direct_head_distances;
    metrics[4] = stats.posting_distances;
    metrics[5] = stats.posting_pages;
    metrics[6] = stats.posting_member_bytes;
    metrics[7] = stats.posting_owner_bytes;
    std::fill_n(posting_ids, probes, -1);
    std::copy(workspace->m_postingIDs.begin(), workspace->m_postingIDs.end(), posting_ids);
    return 0;
}

extern "C" int measure(void *handle, const float *query, uint32_t dimension, uint32_t k,
                       const uint8_t *mask, uint32_t mask_bytes, int32_t *ids, float *distances,
                       int64_t *metrics, int32_t *posting_ids, char *error) {
    const int status = vortex_spfresh_search_filtered(handle, query, dimension, 1, k, max_check, probes,
                                                       pages, mask, mask_bytes, ids, distances, error);
    return status == 0 ? measure_results(handle, metrics, posting_ids, error) : status;
}

extern "C" int measure_indexed(void *handle, const float *query, uint32_t dimension, uint32_t k,
                               const uint8_t *mask, uint32_t mask_bytes, int32_t *ids, float *distances,
                               int64_t *metrics, int32_t *posting_ids, int32_t *replacements, char *error) {
    return with_posting_swaps(metrics, replacements, error, [&] {
        return measure(handle, query, dimension, k, mask, mask_bytes, ids, distances, metrics, posting_ids, error);
    });
}

extern "C" int prepare_indexed(void *handle, const float *query, uint32_t dimension, uint32_t k,
                               const uint8_t *mask, uint32_t mask_bytes, void **plan,
                               const SpFreshPostingRange **ranges, uint32_t *range_count, int64_t *metrics,
                               int32_t *replacements, char *error) {
    return with_posting_swaps(metrics, replacements, error, [&] {
        return vortex_spfresh_prepare(handle, query, dimension, k, max_check, probes, pages, mask,
                                      mask_bytes, plan, ranges, range_count, error);
    });
}
