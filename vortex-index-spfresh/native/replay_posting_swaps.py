# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
"""Replay two-slot alternatives on the sealed R5 SIFT control."""

import argparse
import ctypes as ct
import hashlib
import json
import os
import struct
from itertools import combinations, groupby
from pathlib import Path

import numpy as np

MAX_CHECK = 4096
PROBES = 64
PAGES = 12
TOP_K = 10
MIN_RECALL_HITS = 8
CPU_SET = [6, 7, 8, 9, 10, 11]
POLICIES = ("nearest", "coverage", "weighted_coverage")


def union(masks):
    result = 0
    for mask in masks:
        result |= mask
    return result


def distances(vectors, query):
    delta = vectors - query
    return np.sum(delta * delta, axis=1, dtype=np.int64)


def layout(root):
    """Decode the trusted, immutable Float32 SIFT artifact used by the probe."""
    data = (root / "postings.bin").read_bytes()
    heads, rows, dimension, header_pages = struct.unpack_from("<4i", data)
    assert (heads, rows, dimension) == (5040, 30_000, 128)
    head_rows = np.fromfile(root / "head_ids.bin", dtype="<u8").astype(np.int32)
    head_values = np.fromfile(root / "vectors.bin", dtype="<f4", offset=8).reshape(heads, dimension)
    vectors = np.empty((rows, dimension), dtype=np.int32)
    placed = np.zeros(rows, dtype=bool)
    memberships = [set() for _ in range(rows)]
    pages = []
    record = np.dtype([("row", "<i4"), ("vector", "<f4", (dimension,))])

    def add_rows(head, ids, values):
        assert len(ids) == len(set(ids)) and (ids >= 0).all() and (ids < rows).all()
        integral = values.astype(np.int32)
        present = placed[ids]
        assert np.array_equal(integral, values)
        assert np.array_equal(integral[present], vectors[ids[present]])
        vectors[ids] = integral
        placed[ids] = True
        for row in ids:
            memberships[row].add(head)

    for head in range(heads):
        add_rows(head, head_rows[head : head + 1], head_values[head : head + 1])
        page, offset, count, stored_pages = struct.unpack_from("<iHiH", data, 16 + head * 12)
        logical_pages = (offset + count * record.itemsize + 4095) // 4096
        assert page >= 0 and count >= 0 and logical_pages <= stored_pages <= PAGES
        pages.append(logical_pages)
        if count:
            start = (header_pages + page) * 4096 + offset
            entries = np.frombuffer(data, record, count, start)
            add_rows(head, entries["row"], entries["vector"])
    assert placed.all()
    return head_values.astype(np.int32), vectors, memberships, pages


def capture(root, library, plan, rows, dimension):
    probe = ct.CDLL(str(library.resolve()))
    u32, pointer, chars = ct.c_uint32, ct.c_void_p, ct.c_char_p
    ids, values, bytes_ = ct.POINTER(ct.c_int32), ct.POINTER(ct.c_float), ct.POINTER(ct.c_uint8)
    probe.vortex_spfresh_open.argtypes = [chars, u32, u32, u32, ct.POINTER(pointer), chars]
    probe.vortex_spfresh_close.argtypes = [pointer]
    probe.vortex_spfresh_close.restype = None
    probe.measure.argtypes = [
        pointer,
        values,
        u32,
        u32,
        bytes_,
        u32,
        ids,
        values,
        ct.POINTER(ct.c_int64),
        ids,
        chars,
    ]
    handle, error = pointer(), ct.create_string_buffer(1024)
    assert probe.vortex_spfresh_open(os.fsencode(root), dimension, rows, PAGES, ct.byref(handle), error) == 0, (
        error.value
    )
    groups = {}
    try:
        for group, mask in plan["masks"].items():
            raw = bytes.fromhex(mask) if mask is not None else b""
            allowed = (ct.c_uint8 * len(raw)).from_buffer_copy(raw) if raw else None
            samples = []
            for query in plan["points"]:
                assert len(query) == dimension
                hits, scores = (ct.c_int32 * TOP_K)(), (ct.c_float * TOP_K)()
                counters, postings = (ct.c_int64 * 8)(), (ct.c_int32 * PROBES)()
                status = probe.measure(
                    handle,
                    (ct.c_float * dimension)(*query),
                    dimension,
                    TOP_K,
                    allowed,
                    len(raw),
                    hits,
                    scores,
                    counters,
                    postings,
                    error,
                )
                assert status == 0, error.value
                leaves, posted, direct, evaluated, refined, pages, member_bytes, owner_bytes = counters
                selected = [head for head in postings if head >= 0]
                assert posted == len(selected) == len(set(selected)) <= PROBES
                assert evaluated + leaves <= MAX_CHECK
                samples.append(
                    {
                        "checked_leaves": leaves,
                        "direct_heads": direct,
                        "head_scores": evaluated,
                        "posting_scores": refined,
                        "posting_pages": pages,
                        "posting_members_bytes": member_bytes,
                        "owner_bytes": owner_bytes,
                        "posting_ids": selected,
                        "hits": [[row, d] for row, d in zip(hits, scores, strict=True) if row >= 0],
                    }
                )
            groups[group] = samples
    finally:
        probe.vortex_spfresh_close(handle)
    return groups


def recall_counter(scores):
    cutoff = sorted(scores)[TOP_K - 1]
    near = union(1 << i for i, score in enumerate(scores) if score < cutoff)
    tied = union(1 << i for i, score in enumerate(scores) if score == cutoff)
    near_count = near.bit_count()

    def count(mask):
        return (mask & near).bit_count() + min(TOP_K - near_count, (mask & tied).bit_count())

    return count, near | tied


def coverage_weight(mask, weights):
    result = 0.0
    while mask:
        row = mask & -mask
        result += weights[row.bit_length() - 1]
        mask ^= row
    return result


def replay_policy(policy, original, membership, coverage, scores):
    selected = set(original)
    distance_order = sorted(coverage, key=lambda head: (scores[head], head))
    rank = {head: i for i, head in enumerate(distance_order)}
    weights = []
    if policy == "weighted_coverage":
        weights = [
            1.0 / (len(owners) * (1.0 + min(rank[head] for head in owners) / PROBES) ** 2) for owners in membership
        ]
    for _ in range(2):
        covered = union(coverage[head] for head in selected)
        outgoing = sorted(selected, key=lambda head: (scores[head], head), reverse=True)
        lost = {head: covered & ~union(coverage[other] for other in selected if other != head) for head in outgoing}
        additions = []
        for head in distance_order:
            novel = coverage[head] & ~covered
            if head in selected or not novel:
                continue
            if policy == "nearest":
                priority = 0
            elif policy == "coverage":
                priority = novel.bit_count()
            else:
                priority = coverage_weight(novel, weights)
            additions.append((-priority, rank[head], head))
        choice = next(
            ((old, new) for _, _, new in sorted(additions) for old in outgoing if lost[old] & ~coverage[new] == 0), None
        )
        if choice is None:
            break
        old, new = choice
        selected.remove(old)
        selected.add(new)
        assert covered & ~union(coverage[head] for head in selected) == 0
    assert len(selected) == len(original) and len(set(original) - selected) <= 2
    return selected


def frontier(candidates, coverage, scores, covered):
    """Nondominated heads ordered by distance and count of uncovered matches."""
    result = []
    most_new = 0
    for _, heads in groupby(candidates, key=lambda head: scores[head]):
        choices = [(head, (coverage[head] & ~covered).bit_count()) for head in heads]
        most_at_distance = max(count for _, count in choices)
        if most_at_distance > most_new:
            result.extend(head for head, count in choices if count == most_at_distance)
            most_new = most_at_distance
    return result


def bounds(selected, coverage, scores, recall, top):
    covered = union(coverage[head] for head in selected)
    outside = sorted(set(coverage) - set(selected), key=lambda head: (scores[head], head))
    additions = {coverage[head] & top for head in outside}
    pairs = {a | b for a in additions for b in additions}
    keep_one = {a: union(coverage[head] for head in selected if head != a) for a in selected}
    keep_two = {
        (a, b): union(coverage[head] for head in selected if head not in (a, b)) for a, b in combinations(selected, 2)
    }
    keep_two.update({(b, a): mask for (a, b), mask in list(keep_two.items())})
    best = [
        max(recall(kept | new) for kept in options for new in added)
        for options, added in ((keep_one.values(), additions), (keep_two.values(), pairs))
    ]
    redundant = [
        sum(mask == covered for mask in keep_one.values()),
        sum(mask == covered for mask in keep_two.values()) // 2,
    ]
    preserve = [
        max(recall(covered | new) for new in added) if count else None
        for count, added in zip(redundant, (additions, pairs), strict=True)
    ]
    # Allow the oracle to choose removals. Each addition must be nondominated
    # at the moment it is selected. Two replacements use distinct old slots.
    constrained = [recall(covered), recall(covered)]
    for first in frontier(outside, coverage, scores, covered):
        available = [head for head in outside if head != first]
        for old, kept in keep_one.items():
            intermediate = kept | coverage[first]
            constrained[0] = max(constrained[0], recall(intermediate))
            for second in frontier(available, coverage, scores, intermediate):
                added = coverage[first] | coverage[second]
                constrained[1] = max(
                    constrained[1], max(recall(keep_two[old, other] | added) for other in selected if other != old)
                )
    constrained[1] = max(constrained)
    return {
        "one_or_two": best,
        "retained_coverage": preserve,
        "redundant_removals": redundant,
        "frontier_one_or_two": constrained,
    }


def evaluate(plan, raw, head_values, vectors, memberships, pages):
    metrics = {name: {"changed": 0, "new_below": 0, "lower_recall": 0, "target_passed": 0} for name in POLICIES}
    fixed, examined, able_to_swap = [], 0, 0
    for group, samples in raw.items():
        encoded = plan["masks"][group]
        examined += len(samples)
        if encoded is None:
            continue
        bits = bytes.fromhex(encoded)
        assert len(bits) == (len(vectors) + 7) // 8
        allowed = [row for row in range(len(vectors)) if bits[row // 8] & (1 << (row % 8))]
        ordinal = {row: i for i, row in enumerate(allowed)}
        membership = [memberships[row] for row in allowed]
        coverage = {}
        for i, owners in enumerate(membership):
            for head in owners:
                coverage[head] = coverage.get(head, 0) | (1 << i)
        matching_heads = sorted(coverage)
        for qid, sample in enumerate(samples):
            selected = sample["posting_ids"]
            assert sample["posting_pages"] == sum(pages[h] for h in selected)
            query = np.asarray(plan["points"][qid], dtype=np.int32)
            row_scores = distances(vectors[allowed], query)
            recall, top = recall_counter(row_scores)
            hits = sample["hits"]
            assert len(hits) == len({row for row, _ in hits}) <= TOP_K
            assert all(score == row_scores[ordinal[row]] for row, score in hits)
            control = recall(union(1 << ordinal[row] for row, _ in hits))
            if len(selected) != PROBES or sample["direct_heads"] != PROBES or sample["head_scores"] != len(coverage):
                if control < MIN_RECALL_HITS:
                    fixed.append(
                        {
                            "group": group,
                            "query": qid,
                            "control": control,
                            "head_scores": sample["head_scores"],
                            "policies": dict.fromkeys(POLICIES, control),
                        }
                    )
                continue
            able_to_swap += 1
            assert sample["checked_leaves"] == 0 and set(selected) <= coverage.keys()
            head_scores = dict(
                zip(matching_heads, map(int, distances(head_values[matching_heads], query)), strict=True)
            )
            reachable = union(coverage[h] for h in selected)
            expected = sorted((int(row_scores[i]), row) for row, i in ordinal.items() if (1 << i) & reachable)[:TOP_K]
            assert sample["hits"] == [[row, score] for score, row in expected]
            assert control == recall(reachable)
            candidates = {}
            for mode, metric in metrics.items():
                replacement = replay_policy(mode, selected, membership, coverage, head_scores)
                result = recall(union(coverage[h] for h in replacement))
                assert len(replacement) <= PROBES and all(pages[h] <= PAGES for h in replacement)
                metric["changed"] += replacement != set(selected)
                metric["new_below"] += result < MIN_RECALL_HITS <= control
                metric["lower_recall"] += result < control
                metric["target_passed"] += control < MIN_RECALL_HITS <= result
                candidates[mode] = result
            if control < MIN_RECALL_HITS:
                fixed.append(
                    {
                        "group": group,
                        "query": qid,
                        "control": control,
                        "head_scores": len(coverage),
                        "policies": candidates,
                        **bounds(selected, coverage, head_scores, recall, top),
                    }
                )
    return {"queries": examined, "full_ranked_shortlists": able_to_swap, "policies": metrics, "targets": fixed}


def artifact_hashes(root):
    digests = {}
    for name in ("deletes.bin", "graph.bin", "head_ids.bin", "postings.bin", "tree.bin", "vectors.bin"):
        with (root / name).open("rb") as file:
            digests[name] = hashlib.file_digest(file, "sha256").hexdigest()
    return digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    assert sorted(os.sched_getaffinity(0)) == plan["affinity"] == CPU_SET
    digests = artifact_hashes(args.native_root)
    heads, rows, membership, pages = layout(args.native_root)
    native = capture(args.native_root, args.probe, plan, len(rows), rows.shape[1])
    report = evaluate(plan, native, heads, rows, membership, pages)
    assert digests == artifact_hashes(args.native_root)
    report.update(
        cpu=CPU_SET,
        native_artifact_sha256=digests,
        control_native_sha256=hashlib.sha256((json.dumps(native) + "\n").encode()).hexdigest(),
        budgets={"head_checks": MAX_CHECK, "postings": PROBES, "pages_per_posting": PAGES},
        gate_passed=any(
            metrics["target_passed"] == len(report["targets"]) and not metrics["new_below"]
            for metrics in report["policies"].values()
        ),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
