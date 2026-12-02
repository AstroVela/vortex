# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
"""Replay bounded weighted posting replacements on the sealed R5 SIFT control."""

import argparse
import ctypes as ct
import hashlib
import json
import os
import struct
from itertools import chain
from pathlib import Path

import numpy as np

MAX_CHECK = 4096
PROBES = 64
PAGES = 12
TOP_K = 10
MIN_RECALL_HITS = 8
CPU_SET = [6, 7, 8, 9, 10, 11]
SWAP_LIMITS = {"weighted_2": 2, "weighted_10": 10}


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
    placements = np.zeros(rows, dtype=np.int32)
    memberships = [set() for _ in range(rows)]
    pages, posting_counts = [], []
    record = np.dtype([("row", "<i4"), ("vector", "<f4", (dimension,))])

    def add_rows(head, ids, values):
        assert len(ids) == len(set(ids)) and (ids >= 0).all() and (ids < rows).all()
        integral = values.astype(np.int32)
        present = placed[ids]
        assert np.array_equal(integral, values)
        assert np.array_equal(integral[present], vectors[ids[present]])
        vectors[ids] = integral
        placed[ids] = True
        placements[ids] += 1
        for row in ids:
            memberships[row].add(head)

    for head in range(heads):
        add_rows(head, head_rows[head : head + 1], head_values[head : head + 1])
        page, offset, count, stored_pages = struct.unpack_from("<iHiH", data, 16 + head * 12)
        logical_pages = (offset + count * record.itemsize + 4095) // 4096
        assert page >= 0 and count >= 0 and logical_pages <= stored_pages <= PAGES
        pages.append(logical_pages)
        posting_counts.append(count)
        if count:
            start = (header_pages + page) * 4096 + offset
            entries = np.frombuffer(data, record, count, start)
            add_rows(head, entries["row"], entries["vector"])
    assert placed.all()
    return head_values.astype(np.int32), vectors, memberships, pages, placements, posting_counts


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

    return count


def ranked_control(preferred, rank, coverage, posting_counts):
    """Reconstruct native coverage scans, counting even candidates that add no rows."""
    seed = sorted(preferred, key=rank.__getitem__)[:PROBES]
    seeded = set(seed)
    admitted, covered, visits = [], 0, 0
    for head in chain(seed, (head for head in rank if head not in seeded)):
        visits += posting_counts[head]
        if coverage[head] & ~covered:
            admitted.append(head)
            covered |= coverage[head]
            if len(admitted) == PROBES:
                break
    return admitted, covered, visits


def replay_swaps(original, baseline, membership, coverage, rank):
    # Reverse-owner reads build the matched-only head lists and weights in one pass.
    members = {head: [] for head in rank}
    weights = []
    visits = 0
    for row, owners in enumerate(membership):
        nearest = len(rank)
        for head in owners:
            members[head].append(row)
            nearest = min(nearest, rank[head])
        visits += len(owners)
        weights.append(1.0 / (len(owners) * (1.0 + nearest / PROBES) ** 2))

    selected = set(original)
    counts = [0] * len(membership)
    for head in selected:
        for row in members[head]:
            counts[row] += 1
        visits += len(members[head])

    replacements = []
    covered = baseline
    stalled = False
    for name, limit in SWAP_LIMITS.items():
        while len(replacements) < limit and not stalled:
            outgoing, additions = [], []
            for head, rows in members.items():
                visits += len(rows)
                if head in selected:
                    lost = union(1 << row for row in rows if counts[row] == 1)
                    outgoing.append((head, lost))
                else:
                    gain = 0.0
                    for row in rows:
                        if counts[row] == 0:
                            gain += weights[row]
                    if gain:
                        additions.append((-gain, rank[head], head))
            choice = next(
                (
                    (old, new)
                    for _, _, new in sorted(additions)
                    for old, lost in reversed(outgoing)
                    if lost & ~coverage[new] == 0
                ),
                None,
            )
            if choice is None:
                stalled = True
                continue
            old, new = choice
            for row in members[old]:
                counts[row] -= 1
            for row in members[new]:
                counts[row] += 1
            visits += len(members[old]) + len(members[new])
            selected.remove(old)
            selected.add(new)
            replacements.append([old, new])
            reachable = union(coverage[head] for head in selected)
            assert covered & ~reachable == 0
            covered = reachable
        assert len(selected) == len(original) and len(set(original) - selected) <= limit
        yield name, selected.copy(), covered, replacements.copy(), visits


def summarize(cases, name):
    results = [case["results"][name] for case in cases]
    hits = [result["recall_hits"] for result in results]
    control_hits = [case["results"]["control"]["recall_hits"] for case in cases]
    pages = [result["logical_pages"] for result in results]
    member_visits = [result["member_visits"] for result in results]
    return {
        "mean_recall_at_10": sum(hits) / (len(hits) * TOP_K),
        "below_0_8": sum(hit < MIN_RECALL_HITS for hit in hits),
        "new_below_0_8": sum(hit < MIN_RECALL_HITS <= control for hit, control in zip(hits, control_hits, strict=True)),
        "lower_recall": sum(hit < control for hit, control in zip(hits, control_hits, strict=True)),
        "targets_passing": sum(
            control < MIN_RECALL_HITS <= hit for hit, control in zip(hits, control_hits, strict=True)
        ),
        "logical_pages": sum(pages),
        "max_logical_pages": max(pages),
        "member_visits": sum(member_visits),
        "max_member_visits": max(member_visits),
        "swap_member_visits": sum(result["swap_member_visits"] for result in results),
        "changed_shortlists": sum(bool(result["replacements"]) for result in results),
        "replacements": sum(len(result["replacements"]) for result in results),
    }


def evaluate(plan, raw, head_values, vectors, memberships, pages, placements, posting_counts):
    cases = []
    eligible = 0
    for group, samples in raw.items():
        encoded = plan["masks"][group]
        allowed = list(range(len(vectors)))
        membership, preferred, coverage = [], set(), {}
        if encoded is not None:
            bits = bytes.fromhex(encoded)
            assert len(bits) == (len(vectors) + 7) // 8
            allowed = [row for row in allowed if bits[row // 8] & (1 << (row % 8))]
            membership = [memberships[row] for row in allowed]
            preferred = {min(owners, key=lambda head: (pages[head], head)) for owners in membership}
            for row, owners in enumerate(membership):
                for head in owners:
                    coverage[head] = coverage.get(head, 0) | (1 << row)
        ordinal = {row: i for i, row in enumerate(allowed)}
        matching_heads = sorted(coverage)
        allowed_vectors = vectors[allowed]
        for qid, sample in enumerate(samples):
            selected = sample["posting_ids"]
            assert sample["posting_pages"] == sum(pages[h] for h in selected)
            query = np.asarray(plan["points"][qid], dtype=np.int32)
            row_scores = distances(allowed_vectors, query)
            recall = recall_counter(row_scores)
            hits = sample["hits"]
            assert len(hits) == len({row for row, _ in hits}) <= TOP_K
            assert all(score == row_scores[ordinal[row]] for row, score in hits)
            control_hits = recall(union(1 << ordinal[row] for row, _ in hits))
            ranked = sample["direct_heads"] >= 0 and len(preferred) > PROBES
            owner_visits, posting_member_visits = 0, 0
            if ranked:
                assert sample["checked_leaves"] == 0 and sample["head_scores"] == len(coverage) <= MAX_CHECK
                head_scores = dict(
                    zip(matching_heads, map(int, distances(head_values[matching_heads], query)), strict=True)
                )
                order = sorted(matching_heads, key=lambda head: (head_scores[head], head))
                rank = {head: i for i, head in enumerate(order)}
                admitted, reachable, posting_member_visits = ranked_control(preferred, rank, coverage, posting_counts)
                owner_visits = int(placements[allowed].sum())
                assert len(admitted) == sample["direct_heads"]
                assert [head for head in admitted if posting_counts[head]] == selected
                expected = sorted((int(row_scores[i]), row) for row, i in ordinal.items() if (1 << i) & reachable)[
                    :TOP_K
                ]
                assert hits == [[row, score] for score, row in expected]
                assert control_hits == recall(reachable)

            control = {
                "recall_hits": control_hits,
                "logical_pages": sample["posting_pages"],
                "postings": len(selected),
                "member_visits": owner_visits + posting_member_visits,
                "swap_member_visits": 0,
                "replacements": [],
            }
            results = {"control": control, **dict.fromkeys(SWAP_LIMITS, control)}
            if ranked and len(selected) == PROBES:
                eligible += 1
                for name, replacement, covered, swaps, visits in replay_swaps(
                    selected, reachable, membership, coverage, rank
                ):
                    assert len(replacement) <= PROBES and all(pages[head] <= PAGES for head in replacement)
                    assert reachable & ~covered == 0
                    results[name] = {
                        "recall_hits": recall(covered),
                        "logical_pages": sum(pages[head] for head in replacement),
                        "postings": sum(bool(posting_counts[head]) for head in replacement),
                        "member_visits": control["member_visits"] + visits,
                        "swap_member_visits": visits,
                        "replacements": swaps,
                    }
            cases.append(
                {
                    "group": group,
                    "query": qid,
                    "head_scores": sample["head_scores"],
                    "checked_leaves": sample["checked_leaves"],
                    "ranked_owner_visits": owner_visits,
                    "ranked_posting_member_visits": posting_member_visits,
                    "results": results,
                }
            )
    assert len(cases) == 408
    targets = [case for case in cases if case["results"]["control"]["recall_hits"] < MIN_RECALL_HITS]
    return {
        "queries": len(cases),
        "full_ranked_shortlists": eligible,
        "summary": {name: summarize(cases, name) for name in ("control", *SWAP_LIMITS)},
        "targets": targets,
        "cases": cases,
    }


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
    layout_data = layout(args.native_root)
    _, rows, *_ = layout_data
    native = capture(args.native_root, args.probe, plan, len(rows), rows.shape[1])
    report = evaluate(plan, native, *layout_data)
    assert digests == artifact_hashes(args.native_root)
    report.update(
        cpu=CPU_SET,
        native_artifact_sha256=digests,
        control_native_sha256=hashlib.sha256((json.dumps(native) + "\n").encode()).hexdigest(),
        budgets={"head_checks": MAX_CHECK, "postings": PROBES, "pages_per_posting": PAGES},
        gate_passed={
            name: metrics["targets_passing"] == len(report["targets"]) == 5 and metrics["new_below_0_8"] == 0
            for name, metrics in report["summary"].items()
        },
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
