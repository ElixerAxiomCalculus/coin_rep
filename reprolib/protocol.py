"""Explicit development partitions derived from archived prediction membership."""
from collections import defaultdict
from functools import lru_cache

from .data import frozen_split
from .files import PROVENANCE, REFERENCE, SEEDS, SPLIT, read_csv


def archive_folds():
    split = frozen_split()
    ids = split["development_ids"]
    reserve = set(split["reserved_ids"])
    groups = {sid: sid for sid in split["specimens"]}

    def root(sid):
        while groups[sid] != sid:
            sid = groups[sid]
        return sid

    for row in read_csv(SPLIT / "near_duplicate_candidates.csv"):
        first, second = row["specimen_a"], row["specimen_b"]
        if (first in reserve) != (second in reserve):
            raise ValueError("Near-duplicate group crosses the reserve boundary")
        a, b = sorted((root(first), root(second)))
        groups[b] = a
    group_names = sorted({root(sid) for sid in ids})
    if len(group_names) != 405:
        raise ValueError("Expected 405 development groups")
    group_ids = {sid: group_names.index(root(sid)) for sid in ids}
    labels = {sid: row["ruler"] for sid, row in split["specimens"].items()}
    total_labels = set(labels.values())
    expected_keys = {(seed, fold) for seed in SEEDS for fold in (1, 2)}
    memberships = []
    for stage in ("evaluation_v1", "evaluation_v2"):
        rows = read_csv(REFERENCE / stage / "test_predictions.csv")
        sets = defaultdict(dict)
        for row in rows:
            key = (int(row["seed"]), int(row["fold"]), row["profile"])
            sid = row["specimen_id"]
            if (sid not in group_ids or row["ruler"] != labels[sid]
                    or int(row["duplicate_group"]) != group_ids[sid] or sid in sets[key]):
                raise ValueError(f"Invalid archived development row: {stage} {key} {sid}")
            sets[key][sid] = None
        membership = {}
        for (seed, fold, _), block in sets.items():
            if (seed, fold) in membership and membership[seed, fold] != set(block):
                raise ValueError("Archived profiles disagree on validation membership")
            membership[seed, fold] = set(block)
        if set(membership) != expected_keys:
            raise ValueError(f"Missing or unexpected folds in {stage}")
        memberships.append(membership)
    if memberships[0] != memberships[1]:
        raise ValueError("Stage 1 and Stage 2 disagree on validation membership")
    records = []
    for seed, fold in sorted(expected_keys):
        test = memberships[0][seed, fold]
        train = set(ids) - test
        if memberships[0][seed, 3 - fold] != train or len(train) != 205 or len(test) != 205:
            raise ValueError("Folds must be complementary with 205 specimens per partition")
        if {group_ids[sid] for sid in train} & {group_ids[sid] for sid in test}:
            raise ValueError("Near-duplicate group crosses a development fold")
        if {labels[sid] for sid in train} != total_labels or {labels[sid] for sid in test} != total_labels:
            raise ValueError("A development fold is missing a category")
        records.extend(dict(seed=str(seed), fold=str(fold), partition="validation" if sid in test else "training",
                            specimen_id=sid, ruler=labels[sid], duplicate_group=str(group_ids[sid])) for sid in ids)
    return records


def fold_manifest():
    recorded = read_csv(PROVENANCE / "development_folds.csv")
    if recorded != archive_folds():
        raise ValueError("Explicit development folds differ from archived predictions")
    folds = defaultdict(lambda: {"training": [], "validation": []})
    for row in recorded:
        folds[int(row["seed"]), int(row["fold"])][row["partition"]].append(row["specimen_id"])
    return dict(folds)


def development_folds(ids, seed):
    import numpy as np

    # Membership comes from the archived records. Order matches the historical sorted indices.
    lookup = {sid: i for i, sid in enumerate(ids)}
    for fold in (1, 2):
        record = _validated_folds()[seed, fold]
        yield tuple(np.array([lookup[sid] for sid in record[name]], dtype=np.int64)
                    for name in ("training", "validation"))


_validated_folds = lru_cache(maxsize=1)(fold_manifest)
