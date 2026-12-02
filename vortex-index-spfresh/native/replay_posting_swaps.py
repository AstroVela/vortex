# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors
"""Replay bounded weighted posting replacements on the sealed R5 SIFT control."""

import argparse
import ctypes as ct
import hashlib
import json
import os
import shutil
import struct
import tempfile
from itertools import chain
from pathlib import Path

import numpy as np

MAX_CHECK = 4096
PAGE_BYTES = 4096
PROBES = 64
PAGES = 12
MAX_SWAPS = 10
TOP_K = 10
MIN_RECALL_HITS = 8
CPU_SET = [6, 7, 8, 9, 10, 11]
SWAP_LIMITS = {"weighted_2": 2, "weighted_10": MAX_SWAPS}
INDEXED_POLICY = "owner_indexed_10"
NATIVE_INDEXED_POLICY = "native_owner_indexed_10"


class PostingRange(ct.Structure):
    _fields_ = [
        ("offset", ct.c_uint64),
        ("length", ct.c_uint32),
        ("record_offset", ct.c_uint32),
        ("records", ct.c_uint32),
    ]


class PostingBuffer(ct.Structure):
    _fields_ = [("data", ct.POINTER(ct.c_uint8)), ("length", ct.c_uint64)]


def union(masks):
    result = 0
    for mask in masks:
        result |= mask
    return result


def bitmap_rows(bitmap):
    for word_index, word in enumerate(bitmap):
        bits = int(word)
        while bits:
            first = bits & -bits
            yield word_index * 64 + first.bit_length() - 1
            bits ^= first


def row_weight(owner_count, nearest_rank):
    return 1.0 / (owner_count * (1.0 + nearest_rank / PROBES) ** 2)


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
    pages, posting_counts, extents = [], [], []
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
        logical_pages = (offset + count * record.itemsize + PAGE_BYTES - 1) // PAGE_BYTES
        assert page >= 0 and count >= 0 and logical_pages <= stored_pages <= PAGES
        pages.append(logical_pages)
        posting_counts.append(count)
        start = (header_pages + page) * PAGE_BYTES
        extents.append([start, logical_pages * PAGE_BYTES, offset, count])
        if count:
            entries = np.frombuffer(data, record, count, start + offset)
            add_rows(head, entries["row"], entries["vector"])
    assert placed.all()
    return head_values.astype(np.int32), vectors, memberships, pages, placements, posting_counts, extents


def capture(root, library, plan, rows, dimension, routed_postings=None):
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
    probe.measure_indexed.argtypes = [*probe.measure.argtypes[:-1], ids, chars]
    handle, error = pointer(), ct.create_string_buffer(1024)
    if routed_postings is None:
        status = probe.vortex_spfresh_open(os.fsencode(root), dimension, rows, PAGES, ct.byref(handle), error)
    else:
        posting_bytes, read_verified = routed_postings
        probe.vortex_spfresh_open_routed.argtypes = [chars, u32, u32, u32, ct.c_uint64, ct.POINTER(pointer), chars]
        prepare_outputs = [ct.POINTER(pointer), ct.POINTER(ct.POINTER(PostingRange)), ct.POINTER(u32)]
        probe.vortex_spfresh_prepare.argtypes = [
            pointer,
            values,
            u32,
            u32,
            u32,
            u32,
            u32,
            bytes_,
            u32,
            *prepare_outputs,
            chars,
        ]
        probe.prepare_indexed.argtypes = [
            pointer,
            values,
            u32,
            u32,
            bytes_,
            u32,
            *prepare_outputs,
            ct.POINTER(ct.c_int64),
            ids,
            chars,
        ]
        probe.vortex_spfresh_score.argtypes = [pointer, ct.POINTER(PostingBuffer), u32, u32, ids, values, chars]
        probe.vortex_spfresh_free_plan.argtypes = [pointer]
        probe.vortex_spfresh_free_plan.restype = None
        probe.measure_results.argtypes = [pointer, ct.POINTER(ct.c_int64), ids, chars]
        status = probe.vortex_spfresh_open_routed(
            os.fsencode(root), dimension, rows, PAGES, posting_bytes, ct.byref(handle), error
        )
    assert status == 0, error.value

    def search(query, allowed, allowed_size, indexed):
        hits, scores = (ct.c_int32 * TOP_K)(), (ct.c_float * TOP_K)()
        counters = (ct.c_int64 * (13 if indexed else 8))()
        postings = (ct.c_int32 * PROBES)()
        query_vector = (ct.c_float * dimension)(*query)
        args = (handle, query_vector, dimension, TOP_K, allowed, allowed_size, hits, scores, counters, postings)
        moves = (ct.c_int32 * (MAX_SWAPS * 2))() if indexed else None
        if routed_postings is not None:
            native_plan, descriptors, count = pointer(), ct.POINTER(PostingRange)(), u32()
            outputs = (ct.byref(native_plan), ct.byref(descriptors), ct.byref(count))
            if indexed:
                status = probe.prepare_indexed(*args[:6], *outputs, counters, moves, error)
            else:
                status = probe.vortex_spfresh_prepare(
                    handle,
                    query_vector,
                    dimension,
                    TOP_K,
                    MAX_CHECK,
                    PROBES,
                    PAGES,
                    allowed,
                    allowed_size,
                    *outputs,
                    error,
                )
            assert status == 0 and native_plan, error.value
            try:
                assert count.value <= PROBES and (count.value == 0 or descriptors)
                posting_ranges = [
                    [extent.offset, extent.length, extent.record_offset, extent.records]
                    for extent in (descriptors[: count.value] if count.value else ())
                ]
                storage = []
                for offset, length, record_offset, records in posting_ranges:
                    assert 0 < length <= PAGES * PAGE_BYTES
                    assert record_offset % 4 == 0 and 0 < records
                    assert record_offset + records * (4 + 4 * dimension) <= length
                    storage.append((ct.c_uint32 * (length // 4)).from_buffer_copy(read_verified(offset, length)))
                buffers = (PostingBuffer * count.value)(
                    *(PostingBuffer(ct.cast(buffer, bytes_), ct.sizeof(buffer)) for buffer in storage)
                )
                status = probe.vortex_spfresh_score(native_plan, buffers, count, TOP_K, hits, scores, error)
                assert status == 0, error.value
                status = probe.measure_results(handle, counters, postings, error)
            finally:
                probe.vortex_spfresh_free_plan(native_plan)
        elif indexed:
            status = probe.measure_indexed(*args, moves, error)
        else:
            status = probe.measure(*args, error)
        assert status == 0, error.value
        leaves, posted, direct, evaluated, refined, pages, member_bytes, owner_bytes = counters[:8]
        selected = [head for head in postings if head >= 0]
        assert posted == len(selected) == len(set(selected)) <= PROBES
        assert evaluated + leaves <= MAX_CHECK
        sample = {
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
        if indexed:
            eligible, visits, duplicate_owners, bitmap_bytes, count = counters[8:]
            assert eligible in (0, 1) and 0 <= count <= MAX_SWAPS
            sample.update(
                swap_eligible=bool(eligible),
                swap_member_visits=visits,
                duplicate_owner_visits=duplicate_owners,
                peak_bitmap_bytes=bitmap_bytes,
                replacements=[moves[2 * i : 2 * i + 2] for i in range(count)],
            )
        if routed_postings is not None:
            sample["posting_ranges"] = posting_ranges
        return sample

    groups, indexed_groups = {}, {}
    try:
        for group, mask in plan["masks"].items():
            raw = bytes.fromhex(mask) if mask is not None else b""
            allowed = (ct.c_uint8 * len(raw)).from_buffer_copy(raw) if raw else None
            samples, indexed_samples = [], []
            for query in plan["points"]:
                assert len(query) == dimension
                samples.append(search(query, allowed, len(raw), indexed=False))
                indexed_samples.append(search(query, allowed, len(raw), indexed=True))
            groups[group] = samples
            indexed_groups[group] = indexed_samples
    finally:
        probe.vortex_spfresh_close(handle)
    return groups, indexed_groups


def capture_routed(root, bundle, library, plan, rows, dimension, digests):
    posting_path = root / "postings.bin"
    manifest = (bundle / "posting-pages.sha256").read_bytes()
    routing = (bundle / "native" / "routing.bin").read_bytes()
    routing_digest = hashlib.sha256(routing).hexdigest()
    with tempfile.TemporaryDirectory(prefix="sealed-route-") as directory, posting_path.open("rb") as posting:
        routing_root = Path(directory)
        posting_bytes = os.fstat(posting.fileno()).st_size
        assert manifest[:80] == struct.pack(
            "<8sQ32s32s",
            b"VXSPH001",
            posting_bytes,
            bytes.fromhex(digests["postings.bin"]),
            bytes.fromhex(routing_digest),
        )
        assert len(manifest) == 80 + 32 * ((posting_bytes + PAGE_BYTES - 1) // PAGE_BYTES)
        for name, digest in digests.items():
            if name == "postings.bin":
                continue
            path = routing_root / name
            shutil.copyfile(bundle / "native" / name, path)
            with path.open("rb") as file:
                assert hashlib.file_digest(file, "sha256").hexdigest() == digest
        (routing_root / "routing.bin").write_bytes(routing)

        def read_verified(offset, length):
            assert offset % PAGE_BYTES == length % PAGE_BYTES == 0 and offset + length <= posting_bytes
            data = os.pread(posting.fileno(), length, offset)
            assert len(data) == length
            first_hash = 80 + 32 * (offset // PAGE_BYTES)
            for pos in range(0, length, PAGE_BYTES):
                digest_start = first_hash + 32 * (pos // PAGE_BYTES)
                assert (
                    hashlib.sha256(data[pos : pos + PAGE_BYTES]).digest() == manifest[digest_start : digest_start + 32]
                ), ("routed posting page checksum mismatch", (offset + pos) // PAGE_BYTES)
            return data

        routed = capture(routing_root, library, plan, rows, dimension, (posting_bytes, read_verified))
    return routed, {"routing_sha256": routing_digest, "page_manifest_sha256": hashlib.sha256(manifest).hexdigest()}


def summarize_routed(routed, native, extents):
    report = {}
    for name, actual, expected in zip(("control", NATIVE_INDEXED_POLICY), routed, native, strict=True):
        cases = []
        total_bytes = total_reads = 0
        for group, samples in actual.items():
            for query, sample in enumerate(samples):
                ranges = sample["posting_ranges"]
                control = expected[group][query]
                assert {key: value for key, value in sample.items() if key != "posting_ranges"} == control, (
                    name,
                    group,
                    query,
                )
                assert ranges == [extents[head] for head in control["posting_ids"]], (name, group, query)
                read_bytes = sum(extent[1] for extent in ranges)
                assert read_bytes == control["posting_pages"] * PAGE_BYTES
                total_bytes += read_bytes
                total_reads += len(ranges)
                cases.append({"group": group, "query": query, "posting_ranges": ranges})
        assert len(cases) == 408
        report[name] = {"range_reads": total_reads, "bytes_read": total_bytes, "cases": cases}
    return report


def recall_counter(scores):
    cutoff = sorted(scores)[TOP_K - 1]
    near = union(1 << i for i, score in enumerate(scores) if score < cutoff)
    tied = union(1 << i for i, score in enumerate(scores) if score == cutoff)
    near_count = near.bit_count()

    def count(mask):
        return (mask & near).bit_count() + min(TOP_K - near_count, (mask & tied).bit_count())

    return count


def exact_hits(allowed, scores, covered):
    hits = sorted((int(scores[i]), row) for i, row in enumerate(allowed) if covered & (1 << i))[:TOP_K]
    return [[row, score] for score, row in hits]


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
        weights.append(row_weight(len(owners), nearest))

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


def replay_owner_indexed(original, baseline, membership, rank):
    """Use the reverse owner table to admit only coverage-preserving pairs."""
    selected = set(original)
    replacements = []
    rows = len(membership)
    assert rows <= MAX_CHECK
    if baseline.bit_count() == rows:
        return selected, replacements, 0, 0

    # One bitmap per scored head, plus four reused work buffers over matched rows.
    bitmaps = np.zeros((len(rank) + 4, (rows + 63) // 64), dtype=np.uint64)
    coverage = bitmaps[: len(rank)]
    uncovered, seen, shared, scratch = bitmaps[len(rank) :]
    weights = []
    visits = 0
    for row, owners in enumerate(membership):
        word, bit = divmod(row, 64)
        bit_mask = np.uint64(1 << bit)
        nearest = len(rank)
        for head in owners:
            head_rank = rank[head]
            coverage[head_rank, word] |= bit_mask
            nearest = min(nearest, head_rank)
        visits += len(owners)
        weights.append(row_weight(len(owners), nearest))

    uncovered.fill(np.iinfo(np.uint64).max)
    uncovered[-1] >>= np.uint64((-rows) % 64)
    for head in selected:
        np.bitwise_not(coverage[rank[head]], out=scratch)
        np.bitwise_and(uncovered, scratch, out=uncovered)

    gains = {}
    for attempt in range(MAX_SWAPS):
        seen.fill(0)
        shared.fill(0)
        outgoing = sorted(selected, key=rank.__getitem__, reverse=True)
        for old in outgoing:
            mask = coverage[rank[old]]
            np.bitwise_and(seen, mask, out=scratch)
            np.bitwise_or(shared, scratch, out=shared)
            np.bitwise_or(seen, mask, out=seen)
        np.bitwise_not(shared, out=shared)
        loss = seen

        # Every legal incoming head must own all lost rows. The first loss
        # gives the candidate owners, and the full mask checks each candidate.
        eligible = {}
        redundant = None
        for old in outgoing:
            np.bitwise_and(coverage[rank[old]], shared, out=loss)
            witness = next(bitmap_rows(loss), None)
            if witness is None:
                redundant = old
                break
            owners = membership[witness]
            visits += len(owners)
            for new in owners:
                if new in eligible:
                    continue
                mask = coverage[rank[new]]
                np.bitwise_not(mask, out=scratch)
                np.bitwise_and(loss, scratch, out=scratch)
                if scratch.any():
                    continue
                np.bitwise_and(mask, uncovered, out=scratch)
                if scratch.any():
                    eligible[new] = old

        candidates = rank if redundant is not None else eligible
        best = None
        for head in candidates:
            head_rank = rank[head]
            if head not in gains:
                np.bitwise_and(coverage[head_rank], uncovered, out=scratch)
                if not scratch.any():
                    continue
                # Preserve the reference sum's Float64 rounding and rank ties.
                gain = 0.0
                for row in bitmap_rows(scratch):
                    gain += weights[row]
                    visits += 1
                gains[head] = gain
            key = (-gains[head], head_rank, head)
            if best is None or key < best:
                best = key
        if best is None:
            break
        _, _, new = best
        old = eligible.get(new, redundant)
        assert old is not None
        selected.remove(old)
        selected.add(new)
        replacements.append([old, new])

        np.bitwise_and(coverage[rank[new]], uncovered, out=scratch)
        np.bitwise_xor(uncovered, scratch, out=uncovered)
        # Only owners of newly covered rows can have different gains.
        if attempt + 1 < MAX_SWAPS:
            for row in bitmap_rows(scratch):
                owners = membership[row]
                visits += len(owners)
                for head in owners:
                    gains.pop(head, None)
    return selected, replacements, visits, bitmaps.nbytes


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


def evaluate(plan, raw, indexed_raw, head_values, vectors, memberships, pages, placements, posting_counts):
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
                assert hits == exact_hits(allowed, row_scores, reachable)
                assert control_hits == recall(reachable)

            control = {
                "recall_hits": control_hits,
                "logical_pages": sample["posting_pages"],
                "postings": len(selected),
                "member_visits": owner_visits + posting_member_visits,
                "swap_member_visits": 0,
                "replacements": [],
            }
            results = {
                "control": control,
                **dict.fromkeys(SWAP_LIMITS, control),
                INDEXED_POLICY: {**control, "peak_bitmap_bytes": 0},
            }
            actual = indexed_raw[group][qid]
            swap_eligible = ranked and len(selected) == PROBES
            assert swap_eligible == actual["swap_eligible"], (group, qid)
            duplicates, native_bitmap_bytes = 0, 0
            if swap_eligible:
                eligible += 1
                variants = list(replay_swaps(selected, reachable, membership, coverage, rank))
                indexed, indexed_swaps, visits, bitmap_bytes = replay_owner_indexed(
                    selected, reachable, membership, rank
                )
                indexed_coverage = union(coverage[h] for h in indexed)
                variants.append((INDEXED_POLICY, indexed, indexed_coverage, indexed_swaps, visits))
                for name, replacement, covered, swaps, visits in variants:
                    assert len(replacement) == len(selected) <= PROBES
                    assert len(swaps) <= MAX_SWAPS and all(pages[head] <= PAGES for head in replacement)
                    assert reachable & ~covered == 0
                    results[name] = {
                        "recall_hits": recall(covered),
                        "logical_pages": sum(pages[head] for head in replacement),
                        "postings": sum(bool(posting_counts[head]) for head in replacement),
                        "member_visits": control["member_visits"] + visits,
                        "swap_member_visits": visits,
                        "replacements": swaps,
                    }
                results[INDEXED_POLICY]["peak_bitmap_bytes"] = bitmap_bytes
                final_order = selected.copy()
                for old, new in indexed_swaps:
                    final_order[final_order.index(old)] = new
                assert actual["posting_ids"] == [h for h in final_order if posting_counts[h]], (group, qid)
                assert actual["hits"] == exact_hits(allowed, row_scores, indexed_coverage), (group, qid, "hits")
                if bitmap_bytes:
                    duplicates = owner_visits - sum(map(len, membership))
                    native_bitmap_bytes = (len(rank) + 3) * ((len(membership) + 63) // 64) * 8
            else:
                assert all(actual[key] == value for key, value in sample.items()), (group, qid)
            for count in ("head_scores", "checked_leaves", "direct_heads", "owner_bytes", "posting_members_bytes"):
                assert actual[count] == sample[count], (group, qid, count)

            reference = results["weighted_10"]
            optimized = results[INDEXED_POLICY]
            native_result = {
                "recall_hits": recall(union(1 << ordinal[row] for row, _ in actual["hits"])),
                "logical_pages": actual["posting_pages"],
                "postings": len(actual["posting_ids"]),
                "member_visits": control["member_visits"] + actual["swap_member_visits"],
                "swap_member_visits": actual["swap_member_visits"],
                "duplicate_owner_visits": actual["duplicate_owner_visits"],
                "peak_bitmap_bytes": actual["peak_bitmap_bytes"],
                "replacements": actual["replacements"],
                "posting_ids": actual["posting_ids"],
                "hits": actual["hits"],
            }
            assert native_result["peak_bitmap_bytes"] == native_bitmap_bytes, (group, qid)
            assert native_result["duplicate_owner_visits"] == duplicates, (group, qid)
            assert native_result["swap_member_visits"] == optimized["swap_member_visits"] + duplicates, (group, qid)
            for field in ("replacements", "recall_hits", "logical_pages", "postings"):
                assert native_result[field] == optimized[field] == reference[field], (group, qid, field)
            results[NATIVE_INDEXED_POLICY] = native_result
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
    summary = {
        name: summarize(cases, name) for name in ("control", *SWAP_LIMITS, INDEXED_POLICY, NATIVE_INDEXED_POLICY)
    }
    for name in (INDEXED_POLICY, NATIVE_INDEXED_POLICY):
        summary[name]["peak_bitmap_bytes"] = max(case["results"][name]["peak_bitmap_bytes"] for case in cases)
        summary[name]["higher_member_visit_cases"] = sum(
            case["results"][name]["member_visits"] > case["results"]["weighted_10"]["member_visits"] for case in cases
        )
    summary[NATIVE_INDEXED_POLICY]["duplicate_owner_visits"] = sum(
        case["results"][NATIVE_INDEXED_POLICY]["duplicate_owner_visits"] for case in cases
    )
    return {
        "queries": len(cases),
        "full_ranked_shortlists": eligible,
        "summary": summary,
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
    parser.add_argument("--routed-bundle", type=Path, help="spfresh artifact directory with matching sealed routing")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    assert sorted(os.sched_getaffinity(0)) == plan["affinity"] == CPU_SET
    digests = artifact_hashes(args.native_root)
    *layout_data, extents = layout(args.native_root)
    _, rows, *_ = layout_data
    native, native_indexed = capture(args.native_root, args.probe, plan, len(rows), rows.shape[1])
    report = evaluate(plan, native, native_indexed, *layout_data)
    if args.routed_bundle is not None:
        routed, sealed = capture_routed(
            args.native_root, args.routed_bundle, args.probe, plan, len(rows), rows.shape[1], digests
        )
        report["routed"] = {**sealed, **summarize_routed(routed, (native, native_indexed), extents)}
    assert digests == artifact_hashes(args.native_root)
    report.update(
        cpu=CPU_SET,
        native_artifact_sha256=digests,
        control_native_sha256=hashlib.sha256((json.dumps(native) + "\n").encode()).hexdigest(),
        indexed_native_sha256=hashlib.sha256((json.dumps(native_indexed) + "\n").encode()).hexdigest(),
        budgets={
            "head_checks": MAX_CHECK,
            "postings": PROBES,
            "pages_per_posting": PAGES,
            "max_replacements": MAX_SWAPS,
        },
        gate_passed={
            name: metrics["targets_passing"] == len(report["targets"]) == 5 and metrics["new_below_0_8"] == 0
            for name, metrics in report["summary"].items()
        },
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
