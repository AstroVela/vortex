// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#pragma once
#include <stdint.h>

// Buffers and handle are caller-owned. Errors are NUL-terminated in 1024 bytes.
// Only trusted, validated static Float32/L2 files in the closed bundle are accepted.
// Native CPU calls serialize. Keep the handle alive until all of its plans are freed.
// The private bundle must remain immutable until close.
#ifdef __cplusplus
extern "C" {
#endif

// Build into a new, private directory. Input remains live and immutable until return.
int vortex_spfresh_build(const char *root,
                         const float *vectors,
                         uint32_t dimension,
                         uint32_t rows,
                         uint32_t heads,
                         uint32_t posting_pages,
                         uint32_t replicas,
                         char *error);
int vortex_spfresh_open(const char *root,
                        uint32_t dimension,
                        uint32_t rows,
                        uint32_t posting_pages,
                        void **handle,
                        char *error);
// Open sealed directory and routing tables. Payloads are supplied to score by the caller.
int vortex_spfresh_open_routed(const char *root, uint32_t dimension, uint32_t rows, uint32_t pages,
                               uint64_t posting_bytes, void **output, char *error);
typedef struct {
    uint64_t offset;
    uint32_t length;
    uint32_t record_offset;
    uint32_t records;
} SpFreshPostingRange;

typedef struct {
    const uint8_t *data;
    uint64_t length;
} SpFreshPostingBuffer;

// One vector per plan. The plan owns the query, filter, head heap and range array.
// The range array stays valid until free. Read it in probe order or restore that order before score.
int vortex_spfresh_prepare(void *handle, const float *query, uint32_t dimension, uint32_t k,
                           uint32_t max_check, uint32_t probes, uint32_t pages,
                           const uint8_t *allowed, uint32_t allowed_bytes, void **plan,
                           const SpFreshPostingRange **ranges, uint32_t *range_count, char *error);
// Supply exactly one Float32-aligned buffer per range. Score a plan once, then free it.
int vortex_spfresh_score(void *plan, const SpFreshPostingBuffer *buffers, uint32_t count,
                         uint32_t k, int32_t *ids, float *distances, char *error);
void vortex_spfresh_free_plan(void *plan);

int vortex_spfresh_search(void *handle,
                          const float *queries,
                          uint32_t dimension,
                          uint32_t count,
                          uint32_t k,
                          uint32_t max_check,
                          uint32_t internal_results,
                          uint32_t search_pages,
                          int32_t *ids,
                          float *distances,
                          char *error);
// Optional dense native-ID bitmask: null/zero permits all; otherwise exactly ceil(rows/8)
// bytes. Bits outside the row domain must be zero. Borrowed only until return.
int vortex_spfresh_search_filtered(void *handle,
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
                                   char *error);
// BKT navigation only: returns head ordinals, with -1 for unused slots.
// Does not read posting payloads or apply visibility (heads are routing centroids).
int vortex_spfresh_search_heads(void *handle,
                                const float *query,
                                uint32_t dimension,
                                uint32_t max_check,
                                uint32_t probes,
                                int32_t *heads,
                                char *error);
void vortex_spfresh_close(void *handle);
#ifdef __cplusplus
}
#endif

#if defined(VORTEX_SPFRESH_BENCHMARK) && defined(__cplusplus)
namespace SPTAG::SPANN {
template <typename T>
class Index;
}
// Benchmark-only access to an opened handle; never built into the production bridge.
SPTAG::SPANN::Index<float> &vortex_spfresh_benchmark_index(void *handle);
#endif

#if defined(VORTEX_SPFRESH_TESTING) && defined(__cplusplus)
struct SpFreshWorkspaceStats {
    const void *postings = nullptr;
    const void *heads = nullptr;
    uint32_t internal_results = 0;
    uint32_t routing_max_check = 0;
    uint32_t scoring_table_allocations = 0;
    uint32_t head_check_capacity = 0;
    uint32_t posting_buffer_bytes = 0;
    uint32_t checked_leaves = 0;
    uint32_t selected_postings = 0;
    int32_t direct_heads = -1;
    uint32_t direct_head_distances = 0;
    uint32_t posting_distances = 0;
    uint32_t posting_pages = 0;
    uint64_t posting_member_bytes = 0;
    uint64_t posting_owner_bytes = 0;
    int live_posting_workspaces = 0;
    bool thread_detached = false;
};
// Test-only inspection; never built into the production bridge.
SpFreshWorkspaceStats vortex_spfresh_test_workspaces(void *handle);
#endif
