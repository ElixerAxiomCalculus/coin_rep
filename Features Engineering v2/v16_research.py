from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

import preprocessing_integration as p0
import v10_head_classification as v10
import v11_part_ablation as v11
import v12_multiclass_classifier as v12

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "v16_research"
SPLIT_DIR = WORK / "split"
EVAL_DIR = WORK / "evaluation"
HOLDOUT_DIR = WORK / "final_holdout"
CACHE_DIR = WORK / "feature_cache"
SEEDS = (11, 23, 37, 53, 71)
PROFILE_NAMES = ("V12_LOCKED", "DINO_ONLY", "V16_DINO_FIXED_50", "V16_TUNED_DINO", "V16_LEARNED_FUSION")
PARTS = ("head", "arrow")
DINO_GRID = (0.0, 0.25, 0.50, 0.75, 1.0)
FUSION_PENALTY = 3.0
SPLIT_SEED = 20261104
HOLDOUT_FRACTION = 0.20
DINO_MODEL = "dinov2_vits14"
EXPECTED_IDS = 507
EXPECTED_CLASSES = 18
V12_REFERENCE = 0.42149914959782003


def json_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, default=str, allow_nan=False)


def csv_save(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else ["empty"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def new_directory(path):
    path = Path(path).resolve()
    if path.exists():
        raise RuntimeError(f"Refusing to overwrite existing directory: {path}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def load_data():
    ids, rulers, mapping, labels, sources, y, manual, annotations = v12.load_dataset()
    if len(ids) != EXPECTED_IDS or len(rulers) != EXPECTED_CLASSES or len(set(ids)) != len(ids):
        raise RuntimeError("Expected 507 unique specimens and 18 rulers")
    return ids, rulers, mapping, labels, sources, np.asarray(y, dtype=np.int64), manual, annotations


def stable_int(value):
    return int.from_bytes(hashlib.sha256(str(value).encode("utf-8")).digest()[:8], "big")


def dhash(path):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.uint8)
    return sum(1 << i for i, flag in enumerate((pixels[:, 1:] > pixels[:, :-1]).reshape(-1)) if flag)


class UnionFind:
    def __init__(self, ids):
        self.parent = {sid: sid for sid in ids}

    def find(self, sid):
        while sid != self.parent[sid]:
            self.parent[sid] = self.parent[self.parent[sid]]
            sid = self.parent[sid]
        return sid

    def union(self, a, b):
        x, y = self.find(a), self.find(b)
        if x != y:
            self.parent[max(x, y)] = min(x, y)


def scan_dataset(ids, mapping, labels, threshold):
    fingerprints = {}
    hashes = {}
    for position, sid in enumerate(ids):
        left = mapping[sid][("RAW_RGB", "Left")]
        right = mapping[sid][("RAW_RGB", "Right")]
        fingerprints[sid] = {"left_sha256": file_hash(left), "right_sha256": file_hash(right)}
        hashes[sid] = (dhash(left), dhash(right))
        if (position + 1) % 100 == 0:
            print(f"  Fingerprinted {position + 1}/{len(ids)} specimens", flush=True)
    uf = UnionFind(ids)
    exact_seen = defaultdict(list)
    for sid, pair in fingerprints.items():
        exact_seen[(pair["left_sha256"], pair["right_sha256"])].append(sid)
    exact_groups = [sorted(group) for group in exact_seen.values() if len(group) > 1]
    for group in exact_groups:
        for other in group[1:]:
            uf.union(group[0], other)
    candidate_pairs = []
    for i, left in enumerate(ids):
        h1 = hashes[left]
        for right in ids[i + 1:]:
            h2 = hashes[right]
            dl, dr = (h1[0] ^ h2[0]).bit_count(), (h1[1] ^ h2[1]).bit_count()
            if max(dl, dr) <= threshold:
                candidate_pairs.append({"specimen_a": left, "specimen_b": right, "ruler_a": labels[left], "ruler_b": labels[right], "left_distance": dl, "right_distance": dr, "cross_class": int(labels[left] != labels[right])})
                uf.union(left, right)
    groups = defaultdict(list)
    for sid in ids:
        groups[uf.find(sid)].append(sid)
    components = [sorted(group) for group in groups.values()]
    mixed = [group for group in components if len({labels[sid] for sid in group}) > 1]
    return fingerprints, candidate_pairs, exact_groups, components, mixed


def read_source_map(path, ids):
    if path is None:
        return {}
    frame = pd.read_csv(path, encoding="utf-8-sig").fillna("")
    if not {"specimen_id", "source_group"}.issubset(frame.columns):
        raise ValueError("Source CSV requires specimen_id,source_group")
    result = {}
    for row in frame.itertuples(index=False):
        sid = str(getattr(row, "specimen_id")).strip()
        source = str(getattr(row, "source_group")).strip()
        if sid in result or not source:
            raise ValueError(f"Duplicate or missing source: {sid}")
        result[sid] = source
    if set(result) != set(ids):
        raise ValueError("Source map must contain exactly the 507 specimen IDs")
    return result


def choose_groups(groups, target, max_allowed, seed):
    sequence = list(groups)
    random.Random(seed).shuffle(sequence)
    reachable = {0: ()}
    for i, group in enumerate(sequence):
        for total, selected in list(reachable.items()):
            next_total = total + len(group)
            if next_total <= max_allowed and next_total not in reachable:
                reachable[next_total] = (*selected, i)
    possible = [value for value in reachable if 1 <= value <= max_allowed]
    if not possible:
        raise RuntimeError("Cannot construct a nonempty grouped holdout for a class")
    chosen_total = min(possible, key=lambda n: (abs(n - target), -n))
    return sorted(sid for i in reachable[chosen_total] for sid in sequence[i])


def allocate_holdout(ids, labels, components, fraction, seed, minimum_class=5):
    by_ruler = defaultdict(list)
    for component in components:
        names = {labels[sid] for sid in component}
        if len(names) != 1:
            raise RuntimeError(f"Conflicting labels inside candidate duplicate group: {component}")
        by_ruler[names.pop()].append(component)
    reserved = set()
    for ruler in sorted(by_ruler):
        groups = by_ruler[ruler]
        size = sum(len(group) for group in groups)
        if size < minimum_class:
            continue
        desired = max(1, int(round(size * fraction)))
        allowed = size - 2
        pick = choose_groups(groups, desired, allowed, stable_int(f"{seed}:{ruler}"))
        reserved.update(pick)
    development = [sid for sid in ids if sid not in reserved]
    hidden = [sid for sid in ids if sid in reserved]
    for ruler in set(labels.values()):
        if sum(labels[sid] == ruler for sid in development) < 2:
            raise RuntimeError(f"Insufficient development examples for two-fold CV: {ruler}")
    for group in components:
        if len({sid in reserved for sid in group}) != 1:
            raise RuntimeError("Suspected duplicate group split between partitions")
    return development, hidden


def audit(args):
    ids, rulers, mapping, labels, sources, y, manual, annotations = load_data()
    out = new_directory(args.output_dir or WORK / "audit_v1")
    source_map = read_source_map(args.source_map, ids)
    fingerprints, pairs, exact, groups, mixed = scan_dataset(ids, mapping, labels, args.dhash_threshold)
    csv_save(out / "near_duplicate_candidates.csv", pairs, ["specimen_a", "specimen_b", "ruler_a", "ruler_b", "left_distance", "right_distance", "cross_class"])
    csv_save(out / "exact_duplicate_groups.csv", [{"specimens": " | ".join(group)} for group in exact], ["specimens"])
    csv_save(out / "class_distribution.csv", [{"ruler": r, "count": int(np.sum(y == i))} for i, r in enumerate(rulers)])
    if source_map:
        count = Counter((labels[sid], source_map[sid]) for sid in ids)
        csv_save(out / "source_by_ruler.csv", [{"ruler": key[0], "source_group": key[1], "count": value} for key, value in sorted(count.items())])
    report = {"specimens": len(ids), "classes": len(rulers), "exact_duplicate_groups": len(exact), "near_duplicate_candidates": len(pairs), "duplicate_components": sum(len(c) > 1 for c in groups), "cross_class_components": mixed, "source_map_available": bool(source_map), "manual_regions": {k: len(v) for k, v in manual.items()}, "interpretation": "dHash candidates are not verified identical coins; grouped conservatively to avoid suspected leakage"}
    json_save(out / "audit.json", report)
    print(json.dumps(report, indent=2), flush=True)
    print("Saved:", out)


def freeze(args):
    ids, rulers, mapping, labels, sources, y, manual, annotations = load_data()
    if SPLIT_DIR.exists():
        raise RuntimeError(f"Frozen split exists; refusing to replace it: {SPLIT_DIR}")
    if not 0.05 <= args.holdout_fraction <= 0.35:
        raise ValueError("Holdout fraction must be between 0.05 and 0.35")
    source_map = read_source_map(args.source_map, ids)
    fingerprints, pairs, exact, groups, mixed = scan_dataset(ids, mapping, labels, args.dhash_threshold)
    if mixed:
        raise RuntimeError(f"Suspected duplicate groups have conflicting ruler labels; manually review before freezing: {mixed}")
    development, reserved = allocate_holdout(ids, labels, groups, args.holdout_fraction, args.seed)
    records = {}
    for sid in ids:
        records[sid] = {"ruler": labels[sid], **fingerprints[sid], "left_relative_path": str(mapping[sid][("RAW_RGB", "Left")].relative_to(v12.STUDY)), "right_relative_path": str(mapping[sid][("RAW_RGB", "Right")].relative_to(v12.STUDY)), "source_group": source_map.get(sid, "")}
    payload = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed, "holdout_fraction_requested": args.holdout_fraction, "minimum_holdout_class_count": 5, "dhash_threshold": args.dhash_threshold, "development_count": len(development), "holdout_count": len(reserved), "development_ids": development, "reserved_ids": reserved, "specimens": records, "annotation_sha256": {name: file_hash(path) for name, path in annotations.items()}, "near_duplicate_candidate_count": len(pairs), "exact_duplicate_group_count": len(exact), "evaluation_caveat": "Prospective internal holdout only; all 507 specimens were exposed in V1–V15 development CV; not a truly independent external dataset"}
    payload["split_sha256"] = canonical_hash({k: v for k, v in payload.items() if k not in ("created_utc", "split_sha256")})
    out = new_directory(SPLIT_DIR)
    json_save(out / "split_manifest.json", payload)
    for kind, selected in (("development", development), ("reserved", reserved)):
        csv_save(out / f"{kind}_specimens.csv", [{"specimen_id": sid, "ruler": labels[sid], "source_group": source_map.get(sid, "")} for sid in selected])
    csv_save(out / "near_duplicate_candidates.csv", pairs, ["specimen_a", "specimen_b", "ruler_a", "ruler_b", "left_distance", "right_distance", "cross_class"])
    by_ruler = {r: {"development": sum(labels[x] == r for x in development), "reserved": sum(labels[x] == r for x in reserved)} for r in rulers}
    json_save(out / "split_statistics.json", {"split_sha256": payload["split_sha256"], "by_ruler": by_ruler, "reserved_ruler_count": sum(v["reserved"] > 0 for v in by_ruler.values()), "source_map_available": bool(source_map)})
    print(f"Frozen prospective split: {len(development)} development / {len(reserved)} reserved specimens", flush=True)
    print(f"Reserved ruler coverage: {sum(v['reserved'] > 0 for v in by_ruler.values())}/18", flush=True)
    print("Split SHA256:", payload["split_sha256"])
    print("Saved:", out)


def load_frozen(ids, mapping, labels, annotation_files=None, verify_files=True):
    path = SPLIT_DIR / "split_manifest.json"
    if not path.is_file():
        raise RuntimeError("Missing frozen split. First run: python v16_research.py freeze")
    data = json.loads(path.read_text(encoding="utf-8"))
    check = canonical_hash({k: v for k, v in data.items() if k not in ("created_utc", "split_sha256")})
    if check != data["split_sha256"]:
        raise RuntimeError("Frozen split manifest has been modified")
    if set(data["development_ids"]) & set(data["reserved_ids"]) or set(data["development_ids"] + data["reserved_ids"]) != set(ids):
        raise RuntimeError("Invalid frozen split membership")
    if len(data["development_ids"]) + len(data["reserved_ids"]) != len(ids):
        raise RuntimeError("Duplicate IDs in frozen split")
    if annotation_files is not None and verify_files:
        current_annotations = {name: file_hash(path) for name, path in annotation_files.items()}
        if current_annotations != data.get("annotation_sha256", {}):
            raise RuntimeError("Manual annotation files have changed since holdout freezing")
    for sid in ids:
        record = data["specimens"].get(sid)
        if record is None or record["ruler"] != labels[sid]:
            raise RuntimeError(f"Changed or missing specimen label: {sid}")
        if verify_files:
            for side, key in (("Left", "left_sha256"), ("Right", "right_sha256")):
                path = mapping[sid][("RAW_RGB", side)]
                if file_hash(path) != record[key]:
                    raise RuntimeError(f"Frozen image contents changed: {sid} {side}")
    return data


def inner_split(train, y, seed, holdout=0.24):
    rng = np.random.default_rng(seed)
    fitting, validation = [], []
    for cls in np.unique(y[train]):
        items = np.asarray(train[y[train] == cls], dtype=np.int64).copy()
        rng.shuffle(items)
        if len(items) == 1:
            fitting.extend(items.tolist())
        else:
            count = min(len(items) - 1, max(1, int(round(len(items) * holdout))))
            validation.extend(items[:count].tolist())
            fitting.extend(items[count:].tolist())
    fitting = np.asarray(sorted(fitting), dtype=np.int64)
    validation = np.asarray(sorted(validation), dtype=np.int64)
    if len(validation) == 0 or set(fitting) & set(validation) or set(fitting) | set(validation) != set(train):
        raise RuntimeError("Invalid inner training/validation partition")
    return fitting, validation


def configure_reproducibility(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")


def runtime_versions():
    packages = ("numpy", "scipy", "scikit-learn", "torch", "torchvision", "opencv-python", "opencv-contrib-python", "pillow")
    result = {"python": platform.python_version(), "torch_float32_matmul_precision": torch.get_float32_matmul_precision(), "torch_cuda_available": torch.cuda.is_available(), "torch_cuda_version": torch.version.cuda}
    for package in packages:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return result


def prepare_backbones(args, device):
    resnet, transform = v10.setup_global_model(device)
    print(f"Loading DINOv2 ({args.dino_model}); official pretrained weights may download on first use", flush=True)
    try:
        if args.dino_repo:
            dino = torch.hub.load(str(args.dino_repo.resolve()), args.dino_model, source="local")
        else:
            dino = torch.hub.load("facebookresearch/dinov2", args.dino_model, trust_repo=True)
    except Exception as error:
        raise RuntimeError("DINOv2 loading failed. Connect to the Internet once, or supply --dino-repo pointing to a local official DINOv2 checkout with cached weights") from error
    dino = dino.eval().to(device)
    for model in (resnet, dino):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    return resnet, dino, transform


def dino_features(ids, mapping, dino, transform, device, batch_size):
    sides = []
    for side in ("Left", "Right"):
        output = []
        for start in range(0, len(ids), batch_size):
            batch = []
            for sid in ids[start:start + batch_size]:
                with Image.open(mapping[sid][("RAW_RGB", side)]) as image:
                    batch.append(transform(image.convert("RGB")))
            with torch.inference_mode():
                vectors = dino(torch.stack(batch).to(device)).detach().cpu().numpy().astype(np.float32)
            if vectors.ndim != 2:
                raise RuntimeError(f"Unexpected DINOv2 output shape: {vectors.shape}")
            output.append(vectors)
        side_vectors = normalize(np.concatenate(output, axis=0), norm="l2", axis=1)
        sides.append(side_vectors)
    result = normalize(np.concatenate(sides, axis=1), norm="l2", axis=1).astype(np.float32)
    if not np.isfinite(result).all():
        raise RuntimeError("Nonfinite DINOv2 features")
    return result


def model_fingerprint(model):
    digest = hashlib.sha256()
    for name, parameter in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        if isinstance(parameter, torch.Tensor):
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def feature_arrays(ids, mapping, resnet, dino, transform, device, batch_size, allow_cache, cache_token):
    name = f"base_{argsafe(cache_token)}_{dino.__class__.__name__}.npz"
    cache_file = CACHE_DIR / name
    if allow_cache and cache_file.is_file():
        with np.load(cache_file, allow_pickle=False) as data:
            saved_ids = [str(s) for s in data["ids"].tolist()]
            if saved_ids == list(ids) and str(data["cache_token"].item()) == cache_token:
                print(f"Reusing global feature cache: {cache_file}", flush=True)
                deep = data["D"].copy()
                texture = data["T"].copy()
                dino_features_array = data["N"].copy()
                sift = p0.sift_features(ids, mapping, "RAW_RGB")
                return deep, texture, sift, dino_features_array
    print("Extracting original ResNet50 deep, texture and SIFT features", flush=True)
    deep, texture, sift = v12.global_arrays(ids, mapping, resnet, transform, device, batch_size)
    print("Extracting frozen paired DINOv2 embeddings", flush=True)
    dino_features_array = dino_features(ids, mapping, dino, transform, device, batch_size)
    if allow_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, ids=np.asarray(ids, dtype="U64"), cache_token=np.asarray(cache_token), D=deep, T=texture, N=dino_features_array)
        print("Saved global feature cache:", cache_file, flush=True)
    return deep, texture, sift, dino_features_array


def argsafe(s):
    return hashlib.sha256(str(s).encode("utf-8")).hexdigest()[:16]


def branch_scores(classifier, matrix, indices):
    return p0.normalized_scores(classifier, matrix, indices)


def fit_and_score_branches(ids, rulers, mapping, manual, y, deep, texture, sift, dino_matrix, resnet, transform, device, batch_size, train, test, seed, extra_parts=PARTS):
    globals_, vocab, n_descriptors, arrays = v12.fit_global_models(deep, texture, sift, y, train, rulers, seed)
    global_scores = v12.fused_global_scores(globals_, arrays, test, rulers)
    chest_prior, chest_count, chest_matrix = v12.local_part(ids, mapping, manual, "chestplate", train, resnet, transform, device, batch_size)
    chest_svm = p0.fit_svm(chest_matrix, y, train, seed)
    chest_scores = v12.vector_scores(chest_svm, chest_matrix, test, rulers, "chestplate")
    baseline = v12.combine_scores(global_scores, {"chestplate": chest_scores}, "global_chest")
    dino_svm = LinearSVC(C=1.0, class_weight="balanced", dual=True, max_iter=50000, random_state=seed)
    dino_svm.fit(dino_matrix[train], y[train])
    dino_score = branch_scores(dino_svm, dino_matrix, test)
    scores = {"V12_LOCKED": baseline, "DINO": dino_score}
    region_counts = {"chestplate": chest_count}
    for part in extra_parts:
        prior, count, matrix = v12.local_part(ids, mapping, manual, part, train, resnet, transform, device, batch_size)
        roi_svm = p0.fit_svm(matrix, y, train, seed)
        scores[part.upper()] = v12.vector_scores(roi_svm, matrix, test, rulers, part)
        region_counts[part] = count
        del matrix, roi_svm
    return scores, {"vocabulary_descriptors": n_descriptors, "region_training_boxes": region_counts}


def candidate_order(parts=PARTS):
    return ["V12_LOCKED", "DINO", *[p.upper() for p in parts]]


def prior_weights(parts=PARTS):
    values = [0.70, 0.25, *([0.05 / len(parts)] * len(parts) if parts else [])]
    if not parts:
        values = [0.75, 0.25]
    return np.asarray(values, dtype=np.float64) / np.sum(values)


def model_metrics(y_true, score, rulers, labels=None):
    if labels is None:
        labels = np.arange(len(rulers), dtype=np.int64)
    predicted = np.asarray(score).argmax(axis=1).astype(np.int64)
    top3 = np.argsort(-score, axis=1)[:, :3]
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "macro_precision": float(precision_score(y_true, predicted, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, predicted, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, predicted, labels=labels, average="macro", zero_division=0)),
        "top3_accuracy": float(np.mean(np.any(top3 == y_true[:, None], axis=1))),
        "evaluated_rulers": int(len(labels)),
        "evaluated_specimens": int(len(y_true)),
    }


def mix_scores(scores, weights, order):
    if len(weights) != len(order):
        raise RuntimeError("Fusion branch mismatch")
    return sum(float(w) * scores[key] for w, key in zip(weights, order))


def fit_fusion_weights(oof_scores, y_true, parts, penalty):
    order = candidate_order(parts)
    stack = np.stack([oof_scores[key] for key in order], axis=1).astype(np.float64)
    target = np.asarray(y_true, dtype=np.int64)
    prior = prior_weights(parts)
    n = len(target)
    if stack.shape != (n, len(order), stack.shape[-1]) or n < 5:
        raise RuntimeError("Insufficient or malformed inner out-of-fold predictions")
    def objective(weights):
        logits = np.einsum("nbc,b->nc", stack, weights)
        likelihood = float(np.mean(logsumexp(logits, axis=1) - logits[np.arange(n), target]))
        regularizer = float(penalty * np.sum((weights - prior) ** 2))
        return likelihood + regularizer
    result = minimize(objective, prior.copy(), method="SLSQP", bounds=[(0.0, 1.0)] * len(order), constraints={"type": "eq", "fun": lambda weights: float(weights.sum() - 1.0)}, options={"maxiter": 250, "ftol": 1e-9})
    if not result.success or not np.isfinite(result.x).all() or np.any(result.x < -1e-6):
        return prior, {"optimizer_success": False, "message": str(result.message), "regularization": penalty}
    weights = np.maximum(result.x, 0.0)
    weights /= weights.sum()
    return weights, {"optimizer_success": True, "message": str(result.message), "regularization": penalty}


def training_only_fusion(ids, rulers, mapping, manual, y, deep, texture, sift, dino_matrix, resnet, transform, device, batch_size, outer_train, seed, repeats, parts):
    oof = {key: [] for key in candidate_order(parts)}
    correct = []
    audit_rows = []
    for repeat in range(repeats):
        fitting, validation = inner_split(outer_train, y, seed * 73 + repeat)
        scores, metadata = fit_and_score_branches(ids, rulers, mapping, manual, y, deep, texture, sift, dino_matrix, resnet, transform, device, batch_size, fitting, validation, seed * 107 + repeat, parts)
        for key in oof:
            oof[key].append(scores[key])
        correct.append(y[validation])
        audit_rows.append({"repeat": repeat, "training_specimens": int(len(fitting)), "validation_specimens": int(len(validation)), **metadata})
    combined = {key: np.concatenate(value, axis=0) for key, value in oof.items()}
    targets = np.concatenate(correct, axis=0)
    trials = []
    for amount in DINO_GRID:
        score = (1 - amount) * combined["V12_LOCKED"] + amount * combined["DINO"]
        result = model_metrics(targets, score, rulers)
        trials.append({"weight_dino": amount, "macro_f1": result["macro_f1"], "balanced_accuracy": result["balanced_accuracy"]})
    trials.sort(key=lambda row: (-row["macro_f1"], -row["balanced_accuracy"], abs(row["weight_dino"] - 0.25)))
    chosen_dino = float(trials[0]["weight_dino"])
    learned, meta = fit_fusion_weights(combined, targets, parts, FUSION_PENALTY)
    return chosen_dino, learned, {"tuned_dino_grid": trials, "learned_fusion": dict(zip(candidate_order(parts), learned.tolist())), "fusion_optimizer": meta, "inner_partitions": audit_rows, "inner_validation_appearances": int(len(targets))}


def profile_scores(scores, alpha, learned, parts):
    return {
        "V12_LOCKED": scores["V12_LOCKED"],
        "DINO_ONLY": scores["DINO"],
        "V16_DINO_FIXED_50": 0.5 * (scores["V12_LOCKED"] + scores["DINO"]),
        "V16_TUNED_DINO": (1.0 - alpha) * scores["V12_LOCKED"] + alpha * scores["DINO"],
        "V16_LEARNED_FUSION": mix_scores(scores, learned, candidate_order(parts)),
    }


def candidate_predictions(profile, seed, fold, indices, ids, y, rulers, scores):
    pred = np.asarray(scores).argmax(axis=1)
    top3 = np.argsort(-scores, axis=1)[:, :3]
    return [{"profile": profile, "seed": seed, "fold": fold, "specimen_id": ids[int(i)], "ruler": rulers[int(y[i])], "predicted_ruler": rulers[int(pred[j])], "correct": int(pred[j] == y[i]), "top3_correct": int(np.any(top3[j] == y[i])), "top3_rulers": " | ".join(rulers[k] for k in top3[j])} for j, i in enumerate(indices)]


def aggregate_evaluation(out, split_digest, rows, predictions, tuner, rulers, fold_count):
    frame = pd.DataFrame(rows)
    keys = ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "top3_accuracy")
    if frame.empty:
        raise RuntimeError("No completed evaluation folds")
    base = frame.query("profile == 'V12_LOCKED'")
    if len(base) != fold_count:
        raise RuntimeError("Missing locked V12 baseline fold")
    summary = frame.groupby("profile")[list(keys)].agg(["mean", "std"]).reset_index()
    summary.columns = ["profile" if isinstance(k, str) else "_".join(k).strip("_") for k in summary.columns]
    summary.sort_values("macro_f1_mean", ascending=False, inplace=True)
    summary.to_csv(out / "summary_metrics.csv", index=False)
    baseline = base.set_index(["seed", "fold"])
    paired = []
    for row in rows:
        if row["profile"] == "V12_LOCKED":
            continue
        b = baseline.loc[(row["seed"], row["fold"])]
        paired.append({"profile": row["profile"], "seed": row["seed"], "fold": row["fold"], **{f"delta_{key}": float(row[key] - b[key]) for key in keys}})
    csv_save(out / "paired_deltas.csv", paired)
    by_class = pd.DataFrame(predictions).groupby(["profile", "ruler"], as_index=False).agg(appearances=("correct", "size"), correct=("correct", "sum"))
    by_class["recall"] = by_class["correct"] / by_class["appearances"]
    by_class.to_csv(out / "per_class_recall.csv", index=False)
    complete = fold_count == 10
    chosen = str(summary.iloc[0]["profile"]) if complete else "NOT_SELECTED_PILOT"
    report = {"split_sha256": split_digest, "folds_completed": fold_count, "expected_folds": 10, "complete": complete, "development_selected_profile": chosen, "selection_metric": "highest 18-class mean outer-development-fold Macro-F1; prospective holdout not accessed", "methodological_warning": "These CV folds are for development model selection. The reserve is a prospective internal holdout, not truly independent because V1–V15 exposed all coins", "frozen_backbone": "ImageNet ResNet50 plus DINOv2 ViT-S/14", "local_parts": ["chestplate", *PARTS], "v12_historical_macro_f1": V12_REFERENCE, "current_development_v12_macro_f1": float(summary.loc[summary.profile == "V12_LOCKED", "macro_f1_mean"].iloc[0])}
    json_save(out / "selection.json", report)
    print("\nV16 DEVELOPMENT SUMMARY")
    print(summary[["profile", "macro_f1_mean", "accuracy_mean", "balanced_accuracy_mean", "top3_accuracy_mean"]].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("Selected development profile:", chosen)
    print("Saved:", out)


def evaluate(args):
    ids_all, rulers, mapping, labels, sources, y_all, manual, annotations = load_data()
    split = load_frozen(ids_all, mapping, labels, annotations, verify_files=not args.skip_hash_check)
    ids = list(split["development_ids"])
    positions = {sid: i for i, sid in enumerate(ids_all)}
    y = y_all[[positions[sid] for sid in ids]]
    if np.bincount(y, minlength=len(rulers)).min() < 2:
        raise RuntimeError("Development fold requires two specimens per class")
    out = Path(args.output_dir or EVAL_DIR).resolve()
    if args.resume:
        if not out.is_dir():
            raise RuntimeError("Resume requested but evaluation directory is absent")
        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        if config["split_sha256"] != split["split_sha256"] or config["inner_repeats"] != args.inner_repeats or config["dino_model"] != args.dino_model or config["parts"] != list(PARTS) or config["dino_repo"] != (str(args.dino_repo) if args.dino_repo else "facebookresearch/dinov2"):
            raise RuntimeError("Resume configuration differs from original run")
    else:
        new_directory(out)
        json_save(out / "config.json", {"split_sha256": split["split_sha256"], "inner_repeats": args.inner_repeats, "dino_model": args.dino_model, "dino_repo": str(args.dino_repo) if args.dino_repo else "facebookresearch/dinov2", "seeds": SEEDS, "dev_count": len(ids), "profiles": PROFILE_NAMES, "parts": PARTS, "dino_weight_grid": DINO_GRID, "fusion_regularization": FUSION_PENALTY})
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    configure_reproducibility(v12.SEED, device)
    resnet, dino, transform = prepare_backbones(args, device)
    token = canonical_hash({"split": split["split_sha256"], "ids": ids, "model": args.dino_model, "resnet_sha256": model_fingerprint(resnet), "dino_sha256": model_fingerprint(dino), "version": 1})
    deep, texture, sift, dino_matrix = feature_arrays(ids, mapping, resnet, dino, transform, device, args.batch_size, not args.no_cache, token)
    fold_counter = 0
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
        for fold, (train, test) in enumerate(skf.split(np.zeros(len(y)), y), 1):
            fold_counter += 1
            if fold_counter > args.max_folds:
                break
            stem = out / "folds" / f"seed{seed}_fold{fold}"
            if stem.with_suffix(".json").is_file():
                print(f"Skipping completed fold {fold_counter}: seed={seed}, fold={fold}", flush=True)
                continue
            fold_seed = seed * 100 + fold
            print(f"\nV16 development fold {fold_counter}/{args.max_folds}: seed={seed}, fold={fold}, train={len(train)}, test={len(test)}", flush=True)
            alpha, learned, tuning = training_only_fusion(ids, rulers, mapping, manual, y, deep, texture, sift, dino_matrix, resnet, transform, device, args.batch_size, train, fold_seed, args.inner_repeats, PARTS)
            scores, extraction = fit_and_score_branches(ids, rulers, mapping, manual, y, deep, texture, sift, dino_matrix, resnet, transform, device, args.batch_size, train, test, fold_seed, PARTS)
            profiles = profile_scores(scores, alpha, learned, PARTS)
            one_fold_rows, one_fold_predictions = [], []
            for name, result in profiles.items():
                performance = model_metrics(y[test], result, rulers)
                one_fold_rows.append({"profile": name, "seed": seed, "fold": fold, **{k: performance[k] for k in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "top3_accuracy")}})
                one_fold_predictions.extend(candidate_predictions(name, seed, fold, test, ids, y, rulers, result))
                print(f"  {name:21s} F1={performance['macro_f1']:.4f}, Accuracy={performance['accuracy']:.4f}, Top3={performance['top3_accuracy']:.4f}", flush=True)
            csv_save(stem.with_suffix(".metrics.csv"), one_fold_rows)
            csv_save(stem.with_suffix(".predictions.csv"), one_fold_predictions)
            json_save(stem.with_suffix(".json"), {"seed": seed, "fold": fold, "split_sha256": split["split_sha256"], "tuned_dino_weight": alpha, "learned_weights": dict(zip(candidate_order(PARTS), learned.tolist())), "tuning": tuning, "outer_features": extraction})
            compile_results(out, split["split_sha256"], rulers)
        if fold_counter >= args.max_folds:
            break
    compile_results(out, split["split_sha256"], rulers)
    print("V16 development evaluation completed; reserved images have not been evaluated")


def compile_results(out, split_digest, rulers):
    results = sorted((out / "folds").glob("seed*_fold*.json"))
    if not results:
        return
    fold_rows, predictions, tuner = [], [], []
    for metadata_file in results:
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        if metadata.get("split_sha256") != split_digest:
            raise RuntimeError("Mixed frozen split IDs in evaluation")
        stem = metadata_file.with_suffix("")
        metrics_path = Path(str(stem) + ".metrics.csv")
        prediction_path = Path(str(stem) + ".predictions.csv")
        metrics_frame = pd.read_csv(metrics_path)
        preds_frame = pd.read_csv(prediction_path)
        if len(metrics_frame) != len(PROFILE_NAMES) or len(preds_frame) != len(PROFILE_NAMES) * int(preds_frame.specimen_id.nunique()):
            raise RuntimeError(f"Incomplete fold output: {stem}")
        fold_rows.extend(metrics_frame.to_dict("records"))
        predictions.extend(preds_frame.to_dict("records"))
        tuner.append(metadata)
    csv_save(out / "fold_metrics.csv", fold_rows)
    csv_save(out / "test_predictions.csv", predictions)
    json_save(out / "tuning_records.json", tuner)
    aggregate_evaluation(out, split_digest, fold_rows, predictions, tuner, rulers, len(results))


def verify_v12(args):
    ids, rulers, mapping, labels, sources, y, manual, annotations = load_data()
    reference = ROOT / "v12_multiclass" / "evaluation_v1" / "predictions.csv"
    if not reference.is_file():
        raise FileNotFoundError(f"V12 reference predictions not found: {reference}")
    truth = pd.read_csv(reference)
    truth = truth[truth.profile == "global_chest"].set_index(["seed", "fold", "specimen_id"])
    out = new_directory(args.output_dir or WORK / "v12_reproduction")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    v12.initialize_seed()
    model, transform = v10.setup_global_model(device)
    json_save(out / "environment.json", {"original_v12_seed": v12.SEED, "runtime": runtime_versions(), "device": str(device), "backbone_state_sha256": model_fingerprint(model), "source_sha256": {name: file_hash(Path(module.__file__)) for name, module in (("p0", p0), ("v10", v10), ("v11", v11), ("v12", v12))}, "reference_predictions_sha256": file_hash(reference)})
    print(f"V12 startup parity: seed={v12.SEED}, precision={torch.get_float32_matmul_precision()}, device={device}", flush=True)
    deep, texture, sift = v12.global_arrays(ids, mapping, model, transform, device, args.batch_size)
    fold_rows, disagreements = [], []
    counter = 0
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
        for fold, (train, test) in enumerate(skf.split(np.zeros(len(y)), y), 1):
            counter += 1
            if counter > args.max_folds:
                break
            fold_seed = seed * 100 + fold
            model_set, vocab, descriptors, arrays = v12.fit_global_models(deep, texture, sift, y, train, rulers, fold_seed)
            global_scores = v12.fused_global_scores(model_set, arrays, test, rulers)
            prior, count, chest = v12.local_part(ids, mapping, manual, "chestplate", train, model, transform, device, args.batch_size)
            chest_model = p0.fit_svm(chest, y, train, fold_seed)
            chest_scores = v12.vector_scores(chest_model, chest, test, rulers, "chestplate")
            scores = v12.combine_scores(global_scores, {"chestplate": chest_scores}, "global_chest")
            report = model_metrics(y[test], scores, rulers)
            pred = scores.argmax(axis=1)
            unexpected = 0
            for j, index in enumerate(test):
                key = (seed, fold, ids[int(index)])
                if key not in truth.index:
                    raise RuntimeError(f"Missing V12 reference record for {key}")
                reference_row = truth.loc[key]
                expected = str(reference_row["predicted_ruler"])
                found = rulers[int(pred[j])]
                if expected != found:
                    unexpected += 1
                    disagreements.append({"seed": seed, "fold": fold, "specimen_id": ids[int(index)], "expected": expected, "observed": found})
            fold_rows.append({"seed": seed, "fold": fold, "macro_f1": report["macro_f1"], "reference_macro_f1": float(f1_score(y[test], [rulers.index(truth.loc[(seed, fold, ids[int(i)]), "predicted_ruler"]) for i in test], labels=np.arange(len(rulers)), average="macro", zero_division=0)), "prediction_disagreements": unexpected, "test_specimens": len(test)})
            print(f"V12 reproduction seed={seed} fold={fold}: F1={report['macro_f1']:.4f}, mismatches={unexpected}/{len(test)}", flush=True)
        if counter >= args.max_folds:
            break
    csv_save(out / "fold_reproduction.csv", fold_rows)
    csv_save(out / "prediction_disagreements.csv", disagreements, ["seed", "fold", "specimen_id", "expected", "observed"])
    json_save(out / "reproduction.json", {"folds": len(fold_rows), "total_prediction_disagreements": len(disagreements), "test_appearances": sum(row["test_specimens"] for row in fold_rows), "observed_macro_f1_mean": float(np.mean([row["macro_f1"] for row in fold_rows])), "reference_full_ten_fold_macro_f1": V12_REFERENCE, "status": "EXACT_PREDICTION_MATCH" if not disagreements else "MISMATCH_NEEDS_REVIEW", "caveat": "Historical full-dataset baseline diagnostic, not prospective reserved evaluation"})
    print("V12 reference comparison:", len(disagreements), "prediction mismatches")
    print("Saved:", out)
    if disagreements:
        raise RuntimeError("V12 exact reproduction failed; see prediction_disagreements.csv. Do not interpret architecture deltas until environment is investigated")


def externalized_holdout(args):
    ids_all, rulers, mapping, labels, sources, y_all, manual, annotations = load_data()
    split = load_frozen(ids_all, mapping, labels, annotations, verify_files=not args.skip_hash_check)
    report_path = Path(args.evaluation_dir or EVAL_DIR).resolve() / "selection.json"
    if not report_path.is_file():
        raise RuntimeError("Development evaluation is missing")
    selection = json.loads(report_path.read_text(encoding="utf-8"))
    if not selection["complete"] or selection["split_sha256"] != split["split_sha256"]:
        raise RuntimeError("Need completed ten-fold development evaluation on the same frozen split")
    chosen = selection["development_selected_profile"]
    if chosen not in PROFILE_NAMES:
        raise RuntimeError("Unrecognized selected development profile")
    out = Path(args.output_dir or HOLDOUT_DIR).resolve()
    if out.exists():
        raise RuntimeError(f"Holdout results already exist; refusing repeated evaluation: {out}")
    ids = list(split["development_ids"]) + list(split["reserved_ids"])
    lookup = {sid: i for i, sid in enumerate(ids_all)}
    y = y_all[[lookup[sid] for sid in ids]]
    dev = np.arange(len(split["development_ids"]), dtype=np.int64)
    hidden = np.arange(len(dev), len(ids), dtype=np.int64)
    reserved_classes = np.unique(y[hidden])
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    configure_reproducibility(v12.SEED, device)
    resnet, dino, transform = prepare_backbones(args, device)
    deep, texture, sift, dino_matrix = feature_arrays(ids, mapping, resnet, dino, transform, device, args.batch_size, False, split["split_sha256"] + ":holdout")
    print(f"Evaluating development-selected profile {chosen} on {len(hidden)} prospectively held-out specimens", flush=True)
    alpha, learned, tune = training_only_fusion(ids, rulers, mapping, manual, y, deep, texture, sift, dino_matrix, resnet, transform, device, args.batch_size, dev, 20261104, args.inner_repeats, PARTS)
    scores, extraction = fit_and_score_branches(ids, rulers, mapping, manual, y, deep, texture, sift, dino_matrix, resnet, transform, device, args.batch_size, dev, hidden, 20261104, PARTS)
    all_scores = profile_scores(scores, alpha, learned, PARTS)
    chosen_scores = all_scores[chosen]
    profiles_to_report = {"V12_LOCKED": all_scores["V12_LOCKED"], chosen: chosen_scores}
    if chosen == "V12_LOCKED":
        profiles_to_report = {"V12_LOCKED": chosen_scores}
    output_predictions = []
    summary_rows = []
    class_rows = []
    for name, matrix in profiles_to_report.items():
        per = model_metrics(y[hidden], matrix, rulers, reserved_classes)
        summary_rows.append({"profile": name, **per})
        output_predictions.extend(candidate_predictions(name, "HOLDOUT", 0, hidden, ids, y, rulers, matrix))
        pred = matrix.argmax(axis=1)
        for class_index in reserved_classes:
            mask = y[hidden] == class_index
            class_rows.append({"profile": name, "ruler": rulers[int(class_index)], "support": int(mask.sum()), "correct": int(np.sum(pred[mask] == class_index)), "recall": float(np.mean(pred[mask] == class_index))})
    out.mkdir(parents=True, exist_ok=False)
    csv_save(out / "predictions.csv", output_predictions)
    csv_save(out / "summary.csv", summary_rows)
    csv_save(out / "per_ruler_metrics.csv", class_rows)
    matrix = confusion_matrix(y[hidden], chosen_scores.argmax(axis=1), labels=np.arange(len(rulers)))
    pd.DataFrame(matrix, index=rulers, columns=rulers).to_csv(out / "confusion_matrix_all18.csv")
    source_groups = [split["specimens"][ids[int(i)]]["source_group"] for i in hidden]
    if all(source_groups):
        groups = defaultdict(list)
        for j, group in enumerate(source_groups):
            groups[group].append(j)
        source_rows = []
        for group, indexes in sorted(groups.items()):
            indexes = np.asarray(indexes, dtype=np.int64)
            selected = np.unique(y[hidden][indexes])
            metric = model_metrics(y[hidden][indexes], chosen_scores[indexes], rulers, selected)
            source_rows.append({"source_group": group, **metric})
        csv_save(out / "per_source_metrics.csv", source_rows)
    json_save(out / "metrics.json", {"chosen_profile": chosen, "holdout_subset_ruler_count": int(len(reserved_classes)), "holdout_rulers": [rulers[int(i)] for i in reserved_classes], "holdout_specimens": len(hidden), "development_specimens": len(dev), "split_sha256": split["split_sha256"], "summary": summary_rows, "development_tuning": tune, "final_model_fitted_on": "development specimens only", "production_model_saved": False, "historical_exposure": "Not an untouched independent test: V1–V15 already evaluated this pool", "no_retest_policy": "Do not modify architecture or tuning after seeing this holdout score and re-evaluate the same reserved specimens"})
    print("\nPROSPECTIVE INTERNAL HOLDOUT")
    print(pd.DataFrame(summary_rows)[["profile", "macro_f1", "accuracy", "balanced_accuracy", "top3_accuracy", "evaluated_rulers"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("Saved:", out)


def selftest():
    from tempfile import TemporaryDirectory
    labels = {}
    for r, size in (("A", 20), ("B", 6), ("C", 2), ("D", 3)):
        for j in range(size):
            labels[f"{r}_{j}"] = r
    ids = sorted(labels)
    uf = UnionFind(ids)
    uf.union("A_0", "A_1")
    comps = defaultdict(list)
    for sid in ids:
        comps[uf.find(sid)].append(sid)
    dev, hidden = allocate_holdout(ids, labels, list(comps.values()), .2, 42)
    assert set(dev).isdisjoint(hidden)
    assert len(hidden) > 0 and not set(x for x in hidden if labels[x] in ("C", "D"))
    assert {"A_0", "A_1"}.issubset(set(dev)) or {"A_0", "A_1"}.issubset(set(hidden))
    y = np.asarray([0] * 20 + [1] * 6 + [2] * 2 + [3] * 3)
    train = np.arange(len(y))
    fitting, validation = inner_split(train, y, 19)
    assert set(fitting).isdisjoint(validation) and set(fitting) | set(validation) == set(train)
    assert np.unique(y[fitting]).size == 4
    rng = np.random.default_rng(99)
    target = rng.integers(0, 4, size=30)
    sources = {"V12_LOCKED": rng.normal(size=(30, 4)), "DINO": rng.normal(size=(30, 4)), "HEAD": rng.normal(size=(30, 4)), "ARROW": rng.normal(size=(30, 4))}
    weights, status = fit_fusion_weights(sources, target, ("head", "arrow"), 3.0)
    assert abs(weights.sum() - 1.0) < 1e-8 and np.all(weights >= 0)
    scores = profile_scores(sources, 0.25, weights, ("head", "arrow"))
    assert set(scores) == set(PROFILE_NAMES)
    for values in scores.values():
        assert values.shape == (30, 4) and np.isfinite(values).all()
    assert len(candidate_predictions("V12_LOCKED", 11, 1, np.arange(30), [f"S{i}" for i in range(30)], target, list("ABCD"), scores["V12_LOCKED"])) == 30
    with TemporaryDirectory() as directory:
        test = Path(directory) / "payload.json"
        json_save(test, {"weights": weights.tolist()})
        assert len(json.loads(test.read_text(encoding="utf-8"))["weights"]) == 4
    print("V16 selftest passed: grouping, holdout allocation, inner splits, learned fusion, profile scoring, reports")


def arguments():
    parser = argparse.ArgumentParser(description="Gupta Archer V16: frozen DINOv2 representation, grouped prospective holdout, and learned fusion")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    p = sub.add_parser("audit")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--source-map", type=Path)
    p.add_argument("--dhash-threshold", type=int, default=3)
    p = sub.add_parser("freeze")
    p.add_argument("--source-map", type=Path)
    p.add_argument("--dhash-threshold", type=int, default=3)
    p.add_argument("--holdout-fraction", type=float, default=HOLDOUT_FRACTION)
    p.add_argument("--seed", type=int, default=SPLIT_SEED)
    p = sub.add_parser("verify-v12")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--max-folds", type=int, choices=range(1, 11), default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--cpu", action="store_true")
    for name in ("evaluate", "holdout"):
        p = sub.add_parser(name)
        p.add_argument("--batch-size", type=int, default=24)
        p.add_argument("--cpu", action="store_true")
        p.add_argument("--dino-model", default=DINO_MODEL, choices=("dinov2_vits14", "dinov2_vitb14"))
        p.add_argument("--dino-repo", type=Path)
        p.add_argument("--inner-repeats", type=int, choices=(1, 2, 3), default=2)
        p.add_argument("--output-dir", type=Path)
        p.add_argument("--skip-hash-check", action="store_true")
        if name == "evaluate":
            p.add_argument("--max-folds", type=int, choices=range(1, 11), default=10)
            p.add_argument("--resume", action="store_true")
            p.add_argument("--no-cache", action="store_true")
        else:
            p.add_argument("--evaluation-dir", type=Path)
    return parser.parse_args()


def main():
    args = arguments()
    if args.command == "selftest":
        selftest()
    elif args.command == "audit":
        audit(args)
    elif args.command == "freeze":
        freeze(args)
    elif args.command == "verify-v12":
        verify_v12(args)
    elif args.command == "evaluate":
        evaluate(args)
    elif args.command == "holdout":
        externalized_holdout(args)


if __name__ == "__main__":
    main()
