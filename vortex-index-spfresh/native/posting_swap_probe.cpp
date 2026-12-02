// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include "bridge.h"
#include "inc/Core/SPANN/Index.h"

#include <algorithm>
#include <cstdio>

extern "C" int measure(void *handle, const float *query, uint32_t dimension, uint32_t k,
                       const uint8_t *mask, uint32_t mask_bytes, int32_t *ids, float *distances,
                       int64_t *metrics, int32_t *posting_ids, char *error) {
    constexpr uint32_t probes = 64;
    const int status = vortex_spfresh_search_filtered(handle, query, dimension, 1, k, 4096, probes, 12,
                                                       mask, mask_bytes, ids, distances, error);
    if (status != 0) {
        return status;
    }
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
