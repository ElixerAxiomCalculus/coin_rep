from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
import tempfile
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

import preprocessing_integration as p0
import v10_head_classification as v10
import v11_part_ablation as v11
import v12_multiclass_classifier as v12
import v16_research as v16


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "v17_research"
EVALUATION = WORK / "evaluation"
FEATURE_CACHE = WORK / "feature_cache"
SEEDS = (11, 23, 37, 53, 71)
REGIONS = ("head", "chestplate", "goddess_figure")
REGION_WEIGHT = 0.20
DINO_WEIGHT = 0.50
BASELINE_PROFILE = "V16_DINO_FIXED_50"
PROFILES = (
    "V12_LOCKED",
    "DINO_PAIR",
    "V16_DINO_FIXED_50",
    "V17_DINO_OBVERSE_50",
    "V17_DINO_REVERSE_50",
    "V17_DINO_HEAD_ROI",
    "V17_DINO_CHESTPLATE_ROI",
    "V17_DINO_GODDESS_FIGURE_ROI",
)
METRICS = ("macro_f1", "balanced_accuracy", "accuracy", "top3_accuracy", "macro_precision", "macro_recall")
SOFTWARE_SCHEMA = 1


def ensure_new(path):
    path = Path(path).resolve()
    if path.exists():
        raise RuntimeError(f"Refusing to overwrite existing directory: {path}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_write(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as target:
        json.dump(record, target, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(temporary, path)


def csv_write(path, rows, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or (list(rows[0]) if rows else ["empty"])
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def file_text_hash():
    return hash_file(Path(__file__).resolve())


def library_versions():
    result = {"python": platform.python_version(), "platform": platform.platform(), "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    for name in ("torch", "torchvision", "scikit-learn", "numpy", "scipy", "pandas", "opencv-python", "scikit-image", "pillow"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "unknown"
    return result


def normalized_score(model, matrix, indices):
    return np.asarray(p0.normalized_scores(model, matrix, indices), dtype=np.float64)


def svm_fit(matrix, y, train, seed):
    return p0.fit_svm(matrix, y, train, seed)


def regions_from_frozen_split(split, ids):
    development = set(split["development_ids"])
    reserved = set(split["reserved_ids"])
    if set(ids) != development:
        raise RuntimeError("Development ID list does not match the frozen V16 split")
    candidate_path = v16.SPLIT_DIR / "near_duplicate_candidates.csv"
    if not candidate_path.is_file():
        raise FileNotFoundError(f"Missing frozen candidate groups: {candidate_path}")
    df = pd.read_csv(candidate_path)
    if not df.empty and not {"specimen_a", "specimen_b"}.issubset(df.columns):
        raise RuntimeError("Invalid near-duplicate candidate CSV")
    uf = v16.UnionFind(list(development | reserved))
    candidate_pairs = []
    for row in df.itertuples(index=False):
        a, b = str(row.specimen_a), str(row.specimen_b)
        if a not in uf.parent or b not in uf.parent:
            raise RuntimeError(f"Unknown candidate pair: {a}, {b}")
        if (a in development) != (b in development):
            raise RuntimeError(f"Frozen near-duplicate group crosses the reserved boundary: {a}, {b}")
        uf.union(a, b)
        candidate_pairs.append((a, b))
    components = defaultdict(list)
    for sid in ids:
        components[uf.find(sid)].append(sid)
    ordered = [sorted(members) for members in components.values()]
    ordered.sort(key=lambda members: members[0])
    group_by_id = {sid: index for index, members in enumerate(ordered) for sid in members}
    if set(group_by_id) != development:
        raise RuntimeError("Group membership does not cover development IDs")
    return ordered, group_by_id, candidate_pairs


def grouped_two_fold_split(y, ids, groups, seed):
    y = np.asarray(y, dtype=np.int64)
    lookup = {sid: i for i, sid in enumerate(ids)}
    group_indices = [np.asarray([lookup[sid] for sid in members], dtype=np.int64) for members in groups]
    labels = []
    by_class = defaultdict(list)
    for gid, sample_indexes in enumerate(group_indices):
        unique = np.unique(y[sample_indexes])
        if len(unique) != 1:
            raise RuntimeError(f"Mixed-class candidate group cannot be stratified: group={gid}")
        cls = int(unique[0])
        labels.append(cls)
        by_class[cls].append(gid)
    total = np.zeros(2, dtype=np.int64)
    assignment = {}
    for cls in sorted(by_class, key=lambda k: (-sum(len(group_indices[g]) for g in by_class[k]), k)):
        members = list(by_class[cls])
        if len(members) < 2:
            raise RuntimeError(f"Class {cls} has fewer than two independent development groups")
        rng = np.random.default_rng(v16.stable_int(f"v17:{seed}:{cls}") % (2**63 - 1))
        rng.shuffle(members)
        members.sort(key=lambda group: -len(group_indices[group]))
        count = np.zeros(2, dtype=np.int64)
        for index, group in enumerate(members):
            if index == 0:
                target = int(rng.integers(0, 2))
            elif index == 1:
                target = 1 - assignment[members[0]]
            else:
                target = min((0, 1), key=lambda fold: (count[fold], total[fold], fold))
            assignment[group] = target
            count[target] += len(group_indices[group])
            total[target] += len(group_indices[group])
    folds = [np.concatenate([group_indices[g] for g in sorted(assignment) if assignment[g] == f]) for f in (0, 1)]
    for fold in (0, 1):
        test = np.sort(folds[fold])
        train = np.sort(folds[1 - fold])
        if set(train.tolist()) & set(test.tolist()) or len(train) + len(test) != len(y):
            raise RuntimeError("Grouped fold has missing or repeated specimens")
        if len(np.unique(y[train])) != len(np.unique(y)) or len(np.unique(y[test])) != len(np.unique(y)):
            raise RuntimeError("Grouped fold is missing a ruler class")
        train_groups = {g for g, f in assignment.items() if f != fold}
        test_groups = {g for g, f in assignment.items() if f == fold}
        if train_groups & test_groups:
            raise RuntimeError("Duplicate group leaked across train and test")
        yield train, test


def per_fold_metrics(y_true, score, n_classes):
    prediction = np.asarray(score).argmax(axis=1)
    top3 = np.argsort(-score, axis=1)[:, :3]
    labels = np.arange(n_classes, dtype=np.int64)
    recall = recall_score(y_true, prediction, average=None, labels=labels, zero_division=0)
    support = np.bincount(y_true, minlength=n_classes)
    represented = support > 0
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(np.mean(recall[represented])),
        "macro_precision": float(precision_score(y_true, prediction, average="macro", labels=labels, zero_division=0)),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1_score(y_true, prediction, average="macro", labels=labels, zero_division=0)),
        "top3_accuracy": float(np.mean(np.any(top3 == y_true[:, None], axis=1))),
        "represented_rulers": int(represented.sum()),
    }


def roi_dino_features(ids, mapping, part, prior, dino, transform, device, batch_size):
    side = v11.PARTS[part][0]
    dimensions = None
    result = []
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            batch = []
            for sid in ids[start:start + batch_size]:
                with Image.open(mapping[sid][("RAW_RGB", side)]) as source:
                    crop = v10.region_crop(source.convert("RGB"), prior, v10.HEAD_CONTEXT)
                batch.append(transform(crop))
            vectors = dino(torch.stack(batch).to(device)).detach().cpu().numpy().astype(np.float32)
            if vectors.ndim != 2 or not np.isfinite(vectors).all():
                raise RuntimeError(f"Invalid DINOv2 ROI tensor for {part}: {vectors.shape}")
            dimensions = vectors.shape[1]
            result.append(vectors)
    if not result:
        raise RuntimeError("No specimens available for region features")
    matrix = normalize(np.concatenate(result, axis=0), norm="l2", axis=1).astype(np.float32)
    if matrix.shape != (len(ids), dimensions):
        raise RuntimeError(f"Invalid ROI embedding shape for {part}: {matrix.shape}")
    return matrix


def roi_cache_path(split_sha, code_sha, dino_sha, ids, part, prior):
    payload = {
        "split_sha256": split_sha,
        "code_sha256": code_sha,
        "dino_sha256": dino_sha,
        "ids_sha256": v16.canonical_hash(ids),
        "part": part,
        "prior_xyxy": [float(x) for x in prior],
        "roi_context": float(v10.HEAD_CONTEXT),
        "schema": SOFTWARE_SCHEMA,
    }
    token = v16.canonical_hash(payload)
    return FEATURE_CACHE / f"{part}_{token[:24]}.npz", token


def cached_roi(ids, mapping, part, prior, dino, transform, device, batch_size, split_sha, code_sha, dino_sha, use_cache):
    path, token = roi_cache_path(split_sha, code_sha, dino_sha, ids, part, prior)
    if use_cache and path.is_file():
        with np.load(path, allow_pickle=False) as record:
            if str(record["token"].item()) == token and list(record["ids"].tolist()) == list(ids):
                matrix = record["embedding"].copy()
                if np.isfinite(matrix).all() and matrix.shape[0] == len(ids):
                    print(f"  Cached DINO ROI {part}: {matrix.shape}", flush=True)
                    return matrix, str(path)
    print(f"  Extracting DINO ROI {part} from {len(ids)} development images", flush=True)
    matrix = roi_dino_features(ids, mapping, part, prior, dino, transform, device, batch_size)
    if use_cache:
        FEATURE_CACHE.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(temp_path, token=np.asarray(token), ids=np.asarray(ids, dtype="U80"), embedding=matrix)
        os.replace(temp_path, path)
    return matrix, str(path) if use_cache else "disabled"


def fit_scores(ids, rulers, mapping, manual, y, train, test, seed, deep, texture, sift, dino_left, dino_right, dino_pair, resnet, dino, transform, device, batch_size, split_sha, code_sha, dino_sha, use_cache):
    global_models, vocabulary, descriptors, arrays = v12.fit_global_models(deep, texture, sift, y, train, rulers, seed)
    global_scores = v12.fused_global_scores(global_models, arrays, test, rulers)
    del global_models, vocabulary, arrays
    chest_prior, chest_count, chest_vectors = v12.local_part(ids, mapping, manual, "chestplate", train, resnet, transform, device, batch_size)
    chest_classifier = svm_fit(chest_vectors, y, train, seed)
    chest_scores = v12.vector_scores(chest_classifier, chest_vectors, test, rulers, "chestplate")
    baseline = v12.combine_scores(global_scores, {"chestplate": chest_scores}, "global_chest")
    dino_svm = svm_fit(dino_pair, y, train, seed)
    dino_pair_scores = normalized_score(dino_svm, dino_pair, test)
    side_scores = {}
    for side, matrix in (("obverse", dino_left), ("reverse", dino_right)):
        classifier = svm_fit(matrix, y, train, seed)
        side_scores[side] = normalized_score(classifier, matrix, test)
    fixed = (1.0 - DINO_WEIGHT) * baseline + DINO_WEIGHT * dino_pair_scores
    scores = {
        "V12_LOCKED": baseline,
        "DINO_PAIR": dino_pair_scores,
        "V16_DINO_FIXED_50": fixed,
        "V17_DINO_OBVERSE_50": (1.0 - DINO_WEIGHT) * baseline + DINO_WEIGHT * side_scores["obverse"],
        "V17_DINO_REVERSE_50": (1.0 - DINO_WEIGHT) * baseline + DINO_WEIGHT * side_scores["reverse"],
    }
    metadata = {"training_specimens": int(len(train)), "test_specimens": int(len(test)), "sift_vocabulary_descriptors": int(descriptors), "region_training_annotations": {"chestplate_resnet": int(chest_count)}, "region_priors": {"chestplate_resnet": chest_prior.tolist()}, "roi_caches": {}}
    for part in REGIONS:
        prior, manual_count = v11.geometry_prior(manual[part], train, ids)
        region_matrix, cache_path = cached_roi(ids, mapping, part, prior, dino, transform, device, batch_size, split_sha, code_sha, dino_sha, use_cache)
        model = svm_fit(region_matrix, y, train, seed)
        local_score = normalized_score(model, region_matrix, test)
        name = f"V17_DINO_{part.upper()}_ROI"
        scores[name] = (1.0 - REGION_WEIGHT) * fixed + REGION_WEIGHT * local_score
        metadata["region_training_annotations"][part] = int(manual_count)
        metadata["region_priors"][part] = prior.tolist()
        metadata["roi_caches"][part] = cache_path
        del model, region_matrix
    if set(scores) != set(PROFILES):
        raise RuntimeError(f"Missing V17 profile: {set(PROFILES) ^ set(scores)}")
    for name, score in scores.items():
        if score.shape != (len(test), len(rulers)) or not np.isfinite(score).all():
            raise RuntimeError(f"Invalid score array: {name}: {score.shape}")
    return scores, metadata


def prediction_rows(name, seed, fold, test, ids, y, rulers, scores, group_by_id):
    prediction = np.argmax(scores, axis=1)
    top3 = np.argsort(-scores, axis=1)[:, :3]
    result = []
    for j, index in enumerate(test):
        i = int(index)
        result.append({
            "profile": name,
            "seed": seed,
            "fold": fold,
            "specimen_id": ids[i],
            "duplicate_group": int(group_by_id[ids[i]]),
            "ruler": rulers[int(y[i])],
            "predicted_ruler": rulers[int(prediction[j])],
            "correct": int(prediction[j] == y[i]),
            "top3_correct": int(np.any(top3[j] == y[i])),
            "top3_rulers": " | ".join(rulers[int(k)] for k in top3[j]),
        })
    return result


def summarize_results(out, split_sha, fold_limit=None):
    fold_files = sorted((out / "folds").glob("seed*_fold*.json"))
    if not fold_files:
        raise RuntimeError("No completed V17 folds")
    rows, predictions, fold_meta = [], [], []
    for meta_path in fold_files:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if metadata["split_sha256"] != split_sha or metadata["code_sha256"] != file_text_hash():
            raise RuntimeError(f"Inconsistent fold metadata: {meta_path}")
        stem = meta_path.with_suffix("")
        metrics_path = stem.with_suffix(".metrics.csv")
        predictions_path = stem.with_suffix(".predictions.csv")
        if not metrics_path.is_file() or not predictions_path.is_file():
            raise RuntimeError(f"Incomplete result for fold {stem}")
        metrics = pd.read_csv(metrics_path)
        preds = pd.read_csv(predictions_path)
        if set(metrics.profile) != set(PROFILES) or len(metrics) != len(PROFILES):
            raise RuntimeError(f"Invalid profile coverage in {metrics_path}")
        if len(preds) != len(PROFILES) * int(metadata["test_specimens"]):
            raise RuntimeError(f"Invalid prediction count in {predictions_path}")
        rows.extend(metrics.to_dict("records"))
        predictions.extend(preds.to_dict("records"))
        fold_meta.append(metadata)
    frame = pd.DataFrame(rows)
    preds = pd.DataFrame(predictions)
    if frame.duplicated(["profile", "seed", "fold"]).any():
        raise RuntimeError("Duplicated completed folds")
    summary = frame.groupby("profile")[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{key}_{stat}" for key, stat in summary.columns]
    summary = summary.reset_index().sort_values("macro_f1_mean", ascending=False)
    frame.to_csv(out / "fold_metrics.csv", index=False)
    preds.to_csv(out / "test_predictions.csv", index=False)
    summary.to_csv(out / "summary_metrics.csv", index=False)
    ref = frame[frame.profile == BASELINE_PROFILE].set_index(["seed", "fold"])
    paired = []
    for row in rows:
        if row["profile"] == BASELINE_PROFILE:
            continue
        r = ref.loc[(row["seed"], row["fold"])]
        paired.append({"profile": row["profile"], "seed": int(row["seed"]), "fold": int(row["fold"]), **{f"delta_{k}": float(row[k] - r[k]) for k in METRICS}})
    csv_write(out / "paired_deltas_vs_v16.csv", paired)
    seed_stats = pd.DataFrame(paired).groupby(["profile", "seed"])[[f"delta_{k}" for k in METRICS]].mean().reset_index()
    seed_stats.to_csv(out / "paired_seed_means.csv", index=False)
    recall_rows = []
    for (profile, ruler), block in preds.groupby(["profile", "ruler"]):
        n = len(block)
        tp = int(block.correct.sum())
        predicted_count = int(((preds.profile == profile) & (preds.predicted_ruler == ruler)).sum())
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / n
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recall_rows.append({"profile": profile, "ruler": ruler, "appearances": n, "true_positives": tp, "predicted_appearances": predicted_count, "precision": precision, "recall": recall, "f1": f1})
    csv_write(out / "per_ruler_metrics.csv", recall_rows)
    confusion_folder = out / "confusion_matrices"
    confusion_folder.mkdir(parents=True, exist_ok=True)
    rulers = sorted(preds.ruler.unique())
    for profile in PROFILES:
        block = preds[preds.profile == profile]
        mat = confusion_matrix(block.ruler, block.predicted_ruler, labels=rulers)
        pd.DataFrame(mat, index=rulers, columns=rulers).to_csv(confusion_folder / f"{profile}.csv")
    summary_key = summary.set_index("profile")
    baseline_f1 = float(summary_key.loc[BASELINE_PROFILE, "macro_f1_mean"])
    complete = len(fold_files) == len(SEEDS) * 2
    choice = str(summary.iloc[0]["profile"]) if complete else "NOT_SELECTED_PILOT"
    result = {
        "schema_version": SOFTWARE_SCHEMA,
        "split_sha256": split_sha,
        "code_sha256": file_text_hash(),
        "folds_completed": len(fold_files),
        "expected_folds": len(SEEDS) * 2,
        "complete": complete,
        "baseline": BASELINE_PROFILE,
        "v16_grouped_baseline_macro_f1": baseline_f1,
        "development_selected_profile": choice,
        "selection_method": "Highest mean grouped development Macro-F1 across prespecified V17 ablations",
        "selection_is_independent": False,
        "holdout_status": "Not accessed for model selection, tuning, or evaluation",
        "interpretation": "Repeated grouped development folds are correlated and are not independent samples",
        "comparison_warning": "Historical V16 development CV used different non-group-aware folds, so compare only within this V17 run",
        "model_policies": {"paired_fusion": DINO_WEIGHT, "region_fusion": REGION_WEIGHT, "regions": list(REGIONS)},
        "paired_seed_means_note": "Descriptive seed-wise averages, not valid independent confidence intervals",
    }
    json_write(out / "selection.json", result)
    json_write(out / "fold_metadata.json", fold_meta)
    print("\nV17 GROUPED DEVELOPMENT SUMMARY", flush=True)
    print(summary[["profile", "macro_f1_mean", "accuracy_mean", "balanced_accuracy_mean", "top3_accuracy_mean"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)
    mean_deltas = pd.DataFrame(paired).groupby("profile").delta_macro_f1.agg(["mean", "min", "max", lambda x: int((x > 0).sum()), lambda x: int((x < 0).sum())])
    mean_deltas.columns = ["mean_delta", "worst_fold", "best_fold", "wins", "losses"]
    print("\nPAIRED MACRO-F1 DELTAS VERSUS GROUPED V16\n", mean_deltas.to_string(float_format=lambda x: f"{x:+.4f}"), flush=True)
    print(f"Development-selected profile: {choice}", flush=True)
    print(f"Frozen prospective reserve remains sealed: {v16.SPLIT_DIR}", flush=True)
    return result


def prepare(args):
    ids_all, rulers, mapping, labels, sources, y_all, manual, annotations = v16.load_data()
    split = v16.load_frozen(ids_all, mapping, labels, annotations, verify_files=not args.skip_hash_check)
    ids = list(split["development_ids"])
    positions = {sid: i for i, sid in enumerate(ids_all)}
    y = np.asarray([y_all[positions[sid]] for sid in ids], dtype=np.int64)
    groups, group_by_id, candidates = regions_from_frozen_split(split, ids)
    if len(ids) != 410 or len(split["reserved_ids"]) != 97:
        raise RuntimeError("Unexpected V16 frozen development/reserve allocation")
    if len(rulers) != 18:
        raise RuntimeError("Expected 18 ruler classes")
    return ids, rulers, mapping, manual, y, split, groups, group_by_id, candidates


def prepare_portable():
    """Apply the reproduction package's strict portable integrity evidence."""
    from reprolib.runtime import checked_frozen

    ids_all, rulers, mapping, labels, _, y_all, manual, annotations = v16.load_data()
    split = checked_frozen(ids_all, mapping, labels, annotations)
    ids = list(split["development_ids"])
    positions = {sid: i for i, sid in enumerate(ids_all)}
    y = np.asarray([y_all[positions[sid]] for sid in ids], dtype=np.int64)
    groups, group_by_id, candidates = regions_from_frozen_split(split, ids)
    return ids, rulers, mapping, manual, y, split, groups, group_by_id, candidates


def check(args):
    ids, rulers, mapping, manual, y, split, groups, group_by_id, candidates = prepare(args)
    folds = []
    for seed in SEEDS:
        for fold, (train, test) in enumerate(grouped_two_fold_split(y, ids, groups, seed), 1):
            folds.append({"seed": seed, "fold": fold, "train": len(train), "test": len(test), "train_rulers": int(np.unique(y[train]).size), "test_rulers": int(np.unique(y[test]).size), "shared_groups": len({group_by_id[ids[int(i)]] for i in train} & {group_by_id[ids[int(i)]] for i in test})})
    record = {"split_sha256": split["split_sha256"], "development_count": len(ids), "reserved_count": len(split["reserved_ids"]), "candidate_near_duplicate_pairs": len(candidates), "development_groups": len(groups), "nontrivial_development_groups": sum(len(group) > 1 for group in groups), "outer_folds": folds, "sealed_holdout": True}
    if args.output_dir:
        out = ensure_new(args.output_dir)
        json_write(out / "group_audit.json", record)
    print(json.dumps(record, indent=2), flush=True)


def evaluate(args):
    ids, rulers, mapping, manual, y, split, groups, group_by_id, candidates = prepare(args)
    if not 1 <= args.max_folds <= 10:
        raise ValueError("--max-folds must be between 1 and 10")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    out = Path(args.output_dir or EVALUATION).resolve()
    config = {
        "schema_version": SOFTWARE_SCHEMA,
        "split_sha256": split["split_sha256"],
        "source_sha256": file_text_hash(),
        "v16_source_sha256": hash_file(Path(v16.__file__).resolve()),
        "p0_source_sha256": hash_file(Path(p0.__file__).resolve()),
        "v10_source_sha256": hash_file(Path(v10.__file__).resolve()),
        "v11_source_sha256": hash_file(Path(v11.__file__).resolve()),
        "v12_source_sha256": hash_file(Path(v12.__file__).resolve()),
        "dino_model": args.dino_model,
        "dino_repo": str(args.dino_repo.resolve()) if args.dino_repo else "facebookresearch/dinov2",
        "region_weight": REGION_WEIGHT,
        "dino_weight": DINO_WEIGHT,
        "regions": list(REGIONS),
        "profiles": list(PROFILES),
        "seeds": list(SEEDS),
        "groups": len(groups),
        "candidate_pairs": len(candidates),
        "batch_size": args.batch_size,
        "library_versions": library_versions(),
        "holdout_evaluated": False,
    }
    if args.resume:
        if not out.is_dir() or not (out / "config.json").is_file():
            raise RuntimeError("Cannot resume: missing evaluation/config.json")
        previous = json.loads((out / "config.json").read_text(encoding="utf-8"))
        for key in ("schema_version", "split_sha256", "source_sha256", "v16_source_sha256", "p0_source_sha256", "v10_source_sha256", "v11_source_sha256", "v12_source_sha256", "dino_model", "dino_repo", "region_weight", "dino_weight", "regions", "profiles", "seeds", "groups", "candidate_pairs", "batch_size"):
            if previous[key] != config[key]:
                raise RuntimeError(f"Cannot resume after configuration changed: {key}")
    else:
        ensure_new(out)
        json_write(out / "config.json", config)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    v16.configure_reproducibility(v12.SEED, device)
    resnet, dino, transform = v16.prepare_backbones(args, device)
    resnet_sha = v16.model_fingerprint(resnet)
    dino_sha = v16.model_fingerprint(dino)
    base_token = v16.canonical_hash({"split": split["split_sha256"], "ids": ids, "model": args.dino_model, "resnet_sha256": resnet_sha, "dino_sha256": dino_sha, "version": 1})
    deep, texture, sift, dino_pair = v16.feature_arrays(ids, mapping, resnet, dino, transform, device, args.batch_size, not args.no_cache, base_token)
    if dino_pair.ndim != 2 or dino_pair.shape[1] % 2:
        raise RuntimeError("DINO paired feature dimension is not divisible by two")
    half = dino_pair.shape[1] // 2
    dino_left = normalize(dino_pair[:, :half].copy(), norm="l2", axis=1).astype(np.float32)
    dino_right = normalize(dino_pair[:, half:].copy(), norm="l2", axis=1).astype(np.float32)
    reconstructed = normalize(np.concatenate([dino_left, dino_right], axis=1), norm="l2", axis=1)
    if not np.allclose(reconstructed, dino_pair, atol=1e-6, rtol=1e-6):
        raise RuntimeError("Paired DINO embeddings cannot be split into the original two views")
    json_write(out / "model_fingerprints.json", {"resnet_sha256": resnet_sha, "dino_sha256": dino_sha, "dino_dimension_per_view": half, "device": str(device)})
    completed = 0
    for seed in SEEDS:
        for fold, (train, test) in enumerate(grouped_two_fold_split(y, ids, groups, seed), 1):
            completed += 1
            if completed > args.max_folds:
                break
            stem = out / "folds" / f"seed{seed}_fold{fold}"
            marker = stem.with_suffix(".json")
            if marker.is_file():
                if not args.resume:
                    raise RuntimeError(f"Completed fold found outside resume mode: {marker}")
                print(f"Skipping completed fold: {seed}/{fold}", flush=True)
                continue
            if stem.with_suffix(".metrics.csv").exists() or stem.with_suffix(".predictions.csv").exists():
                raise RuntimeError(f"Partial fold exists, investigate before resuming: {stem}")
            print(f"\nV17 group-aware fold {completed}/{args.max_folds}: seed={seed}, fold={fold}, train={len(train)}, test={len(test)}", flush=True)
            fold_seed = seed * 100 + fold
            scores, extraction = fit_scores(ids, rulers, mapping, manual, y, train, test, fold_seed, deep, texture, sift, dino_left, dino_right, dino_pair, resnet, dino, transform, device, args.batch_size, split["split_sha256"], config["source_sha256"], dino_sha, not args.no_cache)
            records = []
            predictions = []
            for profile in PROFILES:
                metric = per_fold_metrics(y[test], scores[profile], len(rulers))
                records.append({"profile": profile, "seed": seed, "fold": fold, "train_specimens": int(len(train)), "test_specimens": int(len(test)), **metric})
                predictions.extend(prediction_rows(profile, seed, fold, test, ids, y, rulers, scores[profile], group_by_id))
                print(f"  {profile:27s} Macro-F1={metric['macro_f1']:.4f}, Balanced={metric['balanced_accuracy']:.4f}, Accuracy={metric['accuracy']:.4f}, Top3={metric['top3_accuracy']:.4f}", flush=True)
            csv_write(stem.with_suffix(".metrics.csv"), records)
            csv_write(stem.with_suffix(".predictions.csv"), predictions)
            json_write(marker, {"seed": seed, "fold": fold, "split_sha256": split["split_sha256"], "code_sha256": file_text_hash(), "train_specimens": int(len(train)), "test_specimens": int(len(test)), "train_group_count": len({group_by_id[ids[int(i)]] for i in train}), "test_group_count": len({group_by_id[ids[int(i)]] for i in test}), "region_metadata": extraction})
            summarize_results(out, split["split_sha256"])
        if completed >= args.max_folds:
            break
    summarize_results(out, split["split_sha256"])
    print("V17 evaluation finished; the 97 reserved specimens remain untested", flush=True)


def selftest():
    ids = [f"A{i:02d}" for i in range(14)] + [f"B{i:02d}" for i in range(8)] + [f"C{i:02d}" for i in range(4)] + [f"D{i:02d}" for i in range(2)]
    y = np.asarray([0] * 14 + [1] * 8 + [2] * 4 + [3] * 2, dtype=np.int64)
    groups = [[x] for x in ids]
    groups.remove(["A00"])
    groups.remove(["A01"])
    groups.append(["A00", "A01"])
    groups = sorted(groups)
    for seed in SEEDS:
        folds = list(grouped_two_fold_split(y, ids, groups, seed))
        assert len(folds) == 2
        assert set(folds[0][1]).isdisjoint(set(folds[1][1]))
        assert set(folds[0][1]) | set(folds[1][1]) == set(range(len(ids)))
        for train, test in folds:
            assert set(ids[i] for i in train) & {"A00", "A01"} in (set(), {"A00", "A01"})
            assert len(np.unique(y[train])) == 4 and len(np.unique(y[test])) == 4
    rng = np.random.default_rng(12)
    truth = np.asarray([0, 1, 2, 3] * 7)
    simulated = rng.normal(size=(28, 4))
    result = per_fold_metrics(truth, simulated, 4)
    assert 0 <= result["macro_f1"] <= 1 and result["represented_rulers"] == 4
    normal = normalize(rng.normal(size=(28, 384)).astype(np.float32), axis=1)
    doubled = normalize(np.concatenate([normal, normal], axis=1), axis=1)
    restored = normalize(np.concatenate([normalize(doubled[:, :384], axis=1), normalize(doubled[:, 384:], axis=1)], axis=1), axis=1)
    assert np.allclose(doubled, restored, atol=1e-6)
    with tempfile.TemporaryDirectory() as dirname:
        place = Path(dirname)
        csv_write(place / "test.csv", [{"a": 1, "b": 2}])
        json_write(place / "test.json", {"value": 3})
        assert pd.read_csv(place / "test.csv").a.iloc[0] == 1
        assert json.loads((place / "test.json").read_text(encoding="utf-8"))["value"] == 3
        first = Image.new("RGB", (128, 128), "white")
        first.save(place / "coin.png")
        class DummyDino(torch.nn.Module):
            def forward(self, x):
                return torch.cat([x.mean(dim=(-2, -1)), x.std(dim=(-2, -1))], dim=1)
        def transform(image):
            array = np.asarray(image.resize((28, 28)).convert("RGB"), dtype=np.float32).copy() / 255.0
            return torch.from_numpy(array.transpose(2, 0, 1))
        mapping = {"coin": {("RAW_RGB", "Left"): place / "coin.png", ("RAW_RGB", "Right"): place / "coin.png"}}
        matrix = roi_dino_features(["coin"], mapping, "head", np.asarray([20.0, 20.0, 70.0, 70.0], dtype=np.float32), DummyDino(), transform, torch.device("cpu"), 1)
        assert matrix.shape == (1, 6) and np.isfinite(matrix).all()
    print("V17 selftest passed: grouped splitting, 18-class metric machinery, DINO view integrity, ROI feature extraction, output writers")


def arguments():
    parser = argparse.ArgumentParser(description="Gupta Archer V17: grouped V16 reproduction, view ablations, and frozen DINOv2 region features")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    for name in ("check", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--skip-hash-check", action="store_true")
        p.add_argument("--output-dir", type=Path)
        if name == "evaluate":
            p.add_argument("--max-folds", type=int, choices=range(1, 11), default=10)
            p.add_argument("--batch-size", type=int, default=16)
            p.add_argument("--dino-model", choices=("dinov2_vits14", "dinov2_vitb14"), default="dinov2_vits14")
            p.add_argument("--dino-repo", type=Path)
            p.add_argument("--cpu", action="store_true")
            p.add_argument("--resume", action="store_true")
            p.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


def main():
    args = arguments()
    if args.command == "selftest":
        selftest()
    elif args.command == "check":
        check(args)
    elif args.command == "evaluate":
        evaluate(args)


if __name__ == "__main__":
    main()
