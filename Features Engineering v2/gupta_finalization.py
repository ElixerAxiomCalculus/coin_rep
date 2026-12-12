from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, recall_score
from torchvision.models import resnet50

import preprocessing_integration as p0
import v10_head_classification as v10
import v11_part_ablation as v11
import v12_multiclass_classifier as v12
import v16_research as v16
import v17_research as v17


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "final_research"
LOCK_DIR = WORK / "locked_protocol"
HOLDOUT_DIR = WORK / "one_time_internal_holdout"
PRODUCTION_DIR = WORK / "production_model"
EXTERNAL_DIR = WORK / "external_predictions"
PRIMARY = "V16_DINO_FIXED_50"
SEED = 20261104
MODEL_SCHEMA = 1
WEIGHT_DINO = 0.50
EXPECTED_TOTAL = 507
EXPECTED_RULERS = 18
KEY_FILES = {
    "finalization": lambda: Path(__file__).resolve(),
    "p0": lambda: Path(p0.__file__).resolve(),
    "v10": lambda: Path(v10.__file__).resolve(),
    "v11": lambda: Path(v11.__file__).resolve(),
    "v12": lambda: Path(v12.__file__).resolve(),
    "v16": lambda: Path(v16.__file__).resolve(),
    "v17": lambda: Path(v17.__file__).resolve(),
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False, default=str)
    os.replace(tmp, path)


def write_csv(path, rows, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(columns or (list(rows[0]) if rows else ["empty"]))
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def versions():
    record = {"python": platform.python_version(), "platform": platform.platform(), "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    for package in ("torch", "torchvision", "scikit-learn", "numpy", "scipy", "pandas", "opencv-python", "scikit-image", "pillow", "joblib"):
        try:
            record[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            record[package] = "unknown"
    return record


def code_hashes():
    return {key: sha256_file(fn()) for key, fn in KEY_FILES.items()}


def reproducibility(device):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
        torch.set_float32_matmul_precision("high")


def load_dataset_and_split(verify_hashes=True):
    ids, rulers, mapping, labels, sources, y, manual, annotation_files = v16.load_data()
    split = v16.load_frozen(ids, mapping, labels, annotation_files, verify_files=verify_hashes)
    if len(ids) != EXPECTED_TOTAL or len(rulers) != EXPECTED_RULERS:
        raise RuntimeError("Unexpected dataset size or ruler count")
    if len(split["development_ids"]) != 410 or len(split["reserved_ids"]) != 97:
        raise RuntimeError("The previously agreed 410/97 frozen split is missing or changed")
    return ids, rulers, mapping, labels, y, manual, annotation_files, split


def read_verified_selection(split):
    path = v17.EVALUATION / "selection.json"
    if not path.is_file():
        raise RuntimeError(f"Completed V17 evaluation missing: {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    if not record.get("complete") or record.get("folds_completed") != 10 or record.get("split_sha256") != split["split_sha256"]:
        raise RuntimeError("V17 evaluation is incomplete or does not match the frozen split")
    if record.get("baseline") != PRIMARY:
        raise RuntimeError("V17 grouped baseline does not match the locked V16 architecture")
    return record


def group_verification(ids, y, split):
    development = list(split["development_ids"])
    dev_set = set(development)
    groups, group_by_id, candidates = v17.regions_from_frozen_split(split, development)
    all_ids = set(ids)
    if len(all_ids) != len(ids) or set(split["reserved_ids"]) & dev_set:
        raise RuntimeError("Frozen specimen partition integrity failure")
    labels = {sid: int(y[index]) for index, sid in enumerate(ids)}
    for members in groups:
        if len({labels[sid] for sid in members}) != 1:
            raise RuntimeError("Grouped development component contains multiple rulers")
    return {"development_groups": len(groups), "near_duplicate_pairs": len(candidates), "shared_boundary_groups": 0}


def lock_protocol(args):
    if LOCK_DIR.exists():
        raise RuntimeError(f"Protocol is already locked: {LOCK_DIR}")
    if HOLDOUT_DIR.exists() or v16.HOLDOUT_DIR.exists():
        raise RuntimeError("A holdout evaluation already exists; cannot retrospectively create the selection lock")
    ids, rulers, mapping, labels, y, manual, annotations, split = load_dataset_and_split()
    selected = read_verified_selection(split)
    groups = group_verification(ids, y, split)
    frame = pd.read_csv(v17.EVALUATION / "summary_metrics.csv")
    if "profile" not in frame.columns or "macro_f1_mean" not in frame.columns:
        raise RuntimeError("V17 summary lacks required model comparison columns")
    values = {str(row["profile"]): float(row["macro_f1_mean"]) for _, row in frame.iterrows()}
    for name in ("V12_LOCKED", PRIMARY, "V17_DINO_CHESTPLATE_ROI"):
        if name not in values:
            raise RuntimeError(f"V17 comparison lacks {name}")
    if not 0.4540 < values[PRIMARY] < 0.4555:
        raise RuntimeError("Grouped V16 reference does not match the previously reviewed result")
    protocol = {
        "schema": MODEL_SCHEMA,
        "locked_utc": now_utc(),
        "selected_profile": PRIMARY,
        "selection_rationale": "Prespecified V16 50/50 fusion was chosen for stability, simplicity, and consistency across five grouped seeds. The V17 chestplate variant gained only 0.0014 mean Macro-F1, with substantial fold and seed instability.",
        "selection_precedes_holdout": True,
        "split_sha256": split["split_sha256"],
        "development_count": 410,
        "reserved_count": 97,
        "reserved_true_ruler_count": 14,
        "historical_exposure": "V1-V15 used all 507 coins in cross-validation. Reserve is prospective relative to V16-V17 only and not an independent external test.",
        "group_audit": groups,
        "grouped_development_macro_f1": values,
        "v17_code_sha256_recorded": selected.get("code_sha256"),
        "source_sha256": code_hashes(),
        "environment": versions(),
        "holdout_plan": "Evaluate V12_LOCKED and V16_DINO_FIXED_50 once, training SVMs and SIFT vocabulary solely on 410 development specimens. No calibration or architecture change from reserved labels.",
        "production_plan": "After holdout completes, refit the exact locked architecture on all 507 specimens and save frozen backbone states plus fitted SVMs. That full-data artifact is not the evaluated holdout model.",
        "model_score_warning": "SVM decision scores standardized per specimen are not calibrated probabilities.",
    }
    LOCK_DIR.mkdir(parents=True, exist_ok=False)
    write_json(LOCK_DIR / "protocol.json", protocol)
    print(f"Protocol locked: {PRIMARY}; grouped Macro-F1={values[PRIMARY]:.4f}")
    print(f"Reserved specimens remain unevaluated: {len(split['reserved_ids'])}")


def require_protocol(split, strict_sources=True):
    path = LOCK_DIR / "protocol.json"
    if not path.is_file():
        raise RuntimeError("Protocol is not locked. Run: python gupta_finalization.py lock")
    plan = json.loads(path.read_text(encoding="utf-8"))
    if plan["selected_profile"] != PRIMARY or plan["split_sha256"] != split["split_sha256"]:
        raise RuntimeError("Protocol and frozen split do not match")
    if strict_sources:
        current = code_hashes()
        if current != plan["source_sha256"]:
            differences = [key for key in current if current[key] != plan["source_sha256"].get(key)]
            raise RuntimeError(f"Source modules changed after protocol lock: {differences}")
    return plan


def device_from_args(args):
    return torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")


def prepare_models(args, device):
    return v16.prepare_backbones(args, device)


def collect_features(ids, mapping, resnet, dino, transform, device, batch_size):
    deep, texture, sift = v12.global_arrays(ids, mapping, resnet, transform, device, batch_size)
    dino_pair = v16.dino_features(ids, mapping, dino, transform, device, batch_size)
    if deep.shape != (len(ids), 4096) or texture.shape != (len(ids), 4096) or dino_pair.shape[0] != len(ids):
        raise RuntimeError("Feature extraction returned invalid dimensions")
    return deep, texture, sift, dino_pair


def fit_locked(ids, rulers, mapping, y, manual, train, seed, deep, texture, sift, dino_pair, resnet, transform, device, batch_size):
    global_models, vocabulary, descriptor_count, arrays = v12.fit_global_models(deep, texture, sift, y, train, rulers, seed)
    prior, n_boxes, chest_features = v12.local_part(ids, mapping, manual, "chestplate", train, resnet, transform, device, batch_size)
    chest_model = p0.fit_svm(chest_features, y, train, seed)
    dino_model = p0.fit_svm(dino_pair, y, train, seed)
    for name, model in {**global_models, "chestplate": chest_model, "dino": dino_model}.items():
        if not np.array_equal(model.classes_, np.arange(len(rulers))):
            raise RuntimeError(f"Missing or reordered ruler classes in {name}")
    return {
        "schema_version": MODEL_SCHEMA,
        "profile": PRIMARY,
        "rulers": list(rulers),
        "global_models": global_models,
        "vocabulary": vocabulary,
        "chestplate_model": chest_model,
        "chestplate_prior": np.asarray(prior, dtype=np.float64).tolist(),
        "dino_model": dino_model,
        "dino_fusion_weight": WEIGHT_DINO,
        "global_weights": dict(v12.GLOBAL_WEIGHTS),
        "local_weight": float(v12.LOCAL_WEIGHT),
        "training_specimen_count": int(len(train)),
        "training_id_sha256": sha256_json([ids[int(i)] for i in train]),
        "training_annotation_count": int(n_boxes),
        "sift_vocabulary_training_descriptors": int(descriptor_count),
        "feature_shapes": {"D": deep.shape[1], "T": texture.shape[1], "N": dino_pair.shape[1]},
    }


def locked_scores(bundle, indices, deep, texture, sift, dino_pair, ids, mapping, resnet, transform, device, batch_size):
    vocab = bundle["vocabulary"]
    arrays = {"D": deep, "T": texture, "M": p0.motif_features(sift, vocab)}
    rulers = bundle["rulers"]
    global_score = v12.fused_global_scores(bundle["global_models"], arrays, indices, rulers)
    chest_vectors = v11.side_aware_roi_embeddings(ids, mapping, v11.PARTS["chestplate"][0], np.asarray(bundle["chestplate_prior"], dtype=np.float64), resnet, transform, device, batch_size)
    chest_score = v12.vector_scores(bundle["chestplate_model"], chest_vectors, indices, rulers, "chestplate")
    base = v12.combine_scores(global_score, {"chestplate": chest_score}, "global_chest")
    dino_score = v12.vector_scores(bundle["dino_model"], dino_pair, indices, rulers, "dino")
    fused = (1.0 - WEIGHT_DINO) * base + WEIGHT_DINO * dino_score
    for result in (base, fused):
        if result.shape != (len(indices), len(rulers)) or not np.isfinite(result).all():
            raise RuntimeError("Invalid classifier score matrix")
    return {"V12_LOCKED": base, PRIMARY: fused}


def evaluation_metrics(y_true, scores, all_rulers, evaluated_classes=None):
    y_true = np.asarray(y_true, dtype=np.int64)
    predicted = np.argmax(scores, axis=1)
    represented = np.unique(y_true)
    evaluated = np.asarray(evaluated_classes if evaluated_classes is not None else represented, dtype=np.int64)
    top3 = np.argsort(-scores, axis=1)[:, :3]
    return {
        "n_specimens": len(y_true),
        "classes_with_true_support": int(len(represented)),
        "macro_f1_present_classes": float(f1_score(y_true, predicted, labels=evaluated, average="macro", zero_division=0)),
        "macro_f1_all18": float(f1_score(y_true, predicted, labels=np.arange(len(all_rulers)), average="macro", zero_division=0)),
        "balanced_accuracy_present_classes": float(recall_score(y_true, predicted, labels=represented, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "top3_accuracy": float(np.any(top3 == y_true[:, None], axis=1).mean()),
    }


def wilson_interval(correct, total, z=1.959963984540054):
    if not total:
        return [None, None]
    p = correct / total
    d = 1 + z * z / total
    center = (p + z * z / (2 * total)) / d
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def stratified_bootstrap(y_true, score, rulers, replicates=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    bins = [np.flatnonzero(y_true == cls) for cls in np.unique(y_true)]
    metrics = {"macro_f1_present_classes": [], "balanced_accuracy_present_classes": [], "accuracy": [], "top3_accuracy": []}
    for repeat in range(replicates):
        selected = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in bins])
        summary = evaluation_metrics(y_true[selected], score[selected], rulers)
        for name in metrics:
            metrics[name].append(summary[name])
    return {name: {"p2_5": float(np.percentile(values, 2.5)), "p97_5": float(np.percentile(values, 97.5))} for name, values in metrics.items()}


def rows_for_predictions(profile, ids, indices, y, scores, rulers):
    predicted = np.argmax(scores, axis=1)
    top3 = np.argsort(-scores, axis=1)[:, :3]
    result = []
    for j, idx in enumerate(indices):
        true_id = int(y[idx])
        result.append({
            "profile": profile,
            "specimen_id": ids[int(idx)],
            "true_ruler": rulers[true_id],
            "predicted_ruler": rulers[int(predicted[j])],
            "correct": int(predicted[j] == true_id),
            "top3_correct": int(true_id in top3[j]),
            "top3_rulers": " | ".join(rulers[int(k)] for k in top3[j]),
            "top1_normalized_decision_score": float(scores[j, predicted[j]]),
        })
    return result


def per_class_rows(profile, truth, scores, rulers):
    predicted = np.argmax(scores, axis=1)
    labels = np.arange(len(rulers))
    precision, recall, f1, support = precision_recall_fscore_support(truth, predicted, labels=labels, zero_division=0)
    return [{"profile": profile, "ruler": ruler, "support": int(support[i]), "precision": float(precision[i]) if support[i] else "", "recall": float(recall[i]) if support[i] else "", "f1": float(f1[i]) if support[i] else "", "holdout_class_present": bool(support[i])} for i, ruler in enumerate(rulers)]


def holdout(args):
    ids_all, rulers, mapping, labels, y_all, manual, annotations, split = load_dataset_and_split()
    plan = require_protocol(split)
    if HOLDOUT_DIR.exists() or v16.HOLDOUT_DIR.exists():
        raise RuntimeError("Existing holdout evidence detected. Refusing a second reserved evaluation")
    if PRODUCTION_DIR.exists():
        raise RuntimeError("Production model already exists. Holdout evaluation must precede full-data production fitting")
    device = device_from_args(args)
    reproducibility(device)
    ids = list(split["development_ids"]) + list(split["reserved_ids"])
    lookup = {sid: i for i, sid in enumerate(ids_all)}
    y = y_all[np.asarray([lookup[sid] for sid in ids], dtype=np.int64)]
    dev = np.arange(len(split["development_ids"]), dtype=np.int64)
    held = np.arange(len(dev), len(ids), dtype=np.int64)
    print(f"Preparing one-time reserved evaluation: {len(dev)} training / {len(held)} held-out specimens", flush=True)
    resnet, dino, transform = prepare_models(args, device)
    deep, texture, sift, dino_pair = collect_features(ids, mapping, resnet, dino, transform, device, args.batch_size)
    bundle = fit_locked(ids, rulers, mapping, y, manual, dev, SEED, deep, texture, sift, dino_pair, resnet, transform, device, args.batch_size)
    HOLDOUT_DIR.mkdir(parents=True, exist_ok=False)
    write_json(HOLDOUT_DIR / "execution_status.json", {"state": "STARTED", "started_utc": now_utc(), "split_sha256": split["split_sha256"], "selected_profile": PRIMARY, "warning": "No second holdout evaluation should be performed, including after a partial failure, without a documented audit."})
    joblib.dump(bundle, HOLDOUT_DIR / "evaluation_model_dev410.joblib", compress=3)
    score_map = locked_scores(bundle, held, deep, texture, sift, dino_pair, ids, mapping, resnet, transform, device, args.batch_size)
    print("Fitted classifier on development specimens only. Computing reserved-label metrics once.", flush=True)
    rows, predictions, class_rows, bootstrap = [], [], [], {}
    for name in ("V12_LOCKED", PRIMARY):
        scores = score_map[name]
        accuracy_interval = wilson_interval(int(np.sum(np.argmax(scores, axis=1) == y[held])), len(held))
        rows.append({"profile": name, **evaluation_metrics(y[held], scores, rulers), "accuracy_wilson_95_low": accuracy_interval[0], "accuracy_wilson_95_high": accuracy_interval[1]})
        predictions.extend(rows_for_predictions(name, ids, held, y, scores, rulers))
        class_rows.extend(per_class_rows(name, y[held], scores, rulers))
        bootstrap[name] = stratified_bootstrap(y[held], scores, rulers, replicates=args.bootstrap, seed=SEED)
    cm = confusion_matrix(y[held], score_map[PRIMARY].argmax(axis=1), labels=np.arange(len(rulers)))
    write_csv(HOLDOUT_DIR / "predictions.csv", predictions)
    write_csv(HOLDOUT_DIR / "metrics.csv", rows)
    write_csv(HOLDOUT_DIR / "per_ruler_metrics.csv", class_rows)
    pd.DataFrame(cm, index=rulers, columns=rulers).to_csv(HOLDOUT_DIR / "confusion_matrix_all18.csv", encoding="utf-8")
    primary_score = score_map[PRIMARY]
    results = {
        "evaluated_utc": now_utc(),
        "status": "COMPLETED",
        "split_sha256": split["split_sha256"],
        "profile_locked_before_evaluation": plan["selected_profile"],
        "holdout_type": "Prospective internal reserve; historically exposed in V1-V15, not external",
        "dev_training_count": len(dev),
        "holdout_count": len(held),
        "true_label_coverage": [rulers[int(k)] for k in np.unique(y[held])],
        "all18_classes_supported_for_prediction": True,
        "metrics": rows,
        "bootstrap_percentile_intervals": bootstrap,
        "bootstrap_warning": "Exploratory class-stratified bootstrap of only 97 internal specimens, including classes with a single held-out specimen; does not imply independent external generalization.",
        "holdout_model_saved": True,
        "holdout_model_file": "evaluation_model_dev410.joblib",
        "holdout_model_sha256": sha256_file(HOLDOUT_DIR / "evaluation_model_dev410.joblib"),
        "production_model_trained_on_holdout": False,
        "decision_scores_are_calibrated_probabilities": False,
        "do_not_reselect_after_holdout": True,
    }
    write_json(HOLDOUT_DIR / "metrics.json", results)
    write_json(HOLDOUT_DIR / "execution_status.json", {"state": "COMPLETED", "completed_utc": now_utc(), "metrics_sha256": sha256_file(HOLDOUT_DIR / "metrics.json")})
    print(pd.DataFrame(rows)[["profile", "macro_f1_present_classes", "balanced_accuracy_present_classes", "accuracy", "top3_accuracy"]].to_string(index=False, float_format=lambda number: f"{number:.4f}"))
    print(f"Saved one-time internal holdout evidence: {HOLDOUT_DIR}")


def train(args):
    ids, rulers, mapping, labels, y, manual, annotations, split = load_dataset_and_split()
    plan = require_protocol(split)
    status_file = HOLDOUT_DIR / "execution_status.json"
    if not status_file.is_file():
        raise RuntimeError("Complete the one-time reserved evaluation before fitting on all 507 specimens")
    status = json.loads(status_file.read_text(encoding="utf-8"))
    if status.get("state") != "COMPLETED" or not (HOLDOUT_DIR / "metrics.json").is_file():
        raise RuntimeError("Holdout evaluation did not complete; production fitting is blocked")
    if status.get("metrics_sha256") != sha256_file(HOLDOUT_DIR / "metrics.json"):
        raise RuntimeError("Holdout metrics changed since final evaluation")
    if PRODUCTION_DIR.exists():
        raise RuntimeError("Production model already exists. Refusing overwrite or retraining")
    device = device_from_args(args)
    reproducibility(device)
    WORK.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".production_staging_", dir=WORK))
    write_json(staging / "execution_status.json", {"state": "STARTED", "started_utc": now_utc(), "training_specimens": 507})
    resnet, dino, transform = prepare_models(args, device)
    deep, texture, sift, dino_pair = collect_features(ids, mapping, resnet, dino, transform, device, args.batch_size)
    train_indices = np.arange(len(ids), dtype=np.int64)
    bundle = fit_locked(ids, rulers, mapping, y, manual, train_indices, SEED, deep, texture, sift, dino_pair, resnet, transform, device, args.batch_size)
    bundle["production_model"] = True
    bundle["split_sha256"] = split["split_sha256"]
    bundle["environment"] = versions()
    bundle["source_sha256"] = plan["source_sha256"]
    bundle["dino_architecture"] = args.dino_model
    bundle["dino_repo"] = "facebookresearch/dinov2" if not args.dino_repo else str(args.dino_repo.resolve())
    bundle["resnet_sha256"] = v16.model_fingerprint(resnet)
    bundle["dino_sha256"] = v16.model_fingerprint(dino)
    bundle["canonical_shape"] = [128, 128]
    bundle["trained_on_reserved_specimens"] = True
    bundle["evaluation_metric_refers_to_different_model"] = True
    bundle["dataset_training_sha256"] = {sid: {"Left": split["specimens"][sid]["left_sha256"], "Right": split["specimens"][sid]["right_sha256"]} for sid in ids}
    torch.save(resnet.cpu().state_dict(), staging / "resnet50_backbone.pt")
    torch.save(dino.cpu().state_dict(), staging / "dinov2_backbone.pt")
    joblib.dump(bundle, staging / "classifier_bundle.joblib", compress=3)
    hashes = {name: sha256_file(staging / name) for name in ("resnet50_backbone.pt", "dinov2_backbone.pt", "classifier_bundle.joblib")}
    write_json(staging / "model_card.json", {
        "model": PRIMARY,
        "trained_specimens": len(ids),
        "training_includes_prospective_reserved_specimens": True,
        "evaluation_model": "Development-only fit on 410 specimens",
        "production_model": "Refitted on all 507 specimens after test evaluation; has no independent metric attached",
        "classes": list(rulers),
        "canonical_input": "Paired, correctly oriented, aligned 128x128 RGB obverse=Left and reverse=Right images as used in V2 RAW_RGB; no generic-photo preprocessing is included",
        "pretrained_backbones_frozen": True,
        "score_interpretation": "Top-3 based on standardized SVM decision values, not calibrated probabilities",
        "split_sha256": split["split_sha256"],
        "holdout_metric_sha256": status["metrics_sha256"],
        "file_hashes": hashes,
        "code_hashes": plan["source_sha256"],
        "environment": versions(),
        "fitted_utc": now_utc(),
    })
    write_json(staging / "execution_status.json", {"state": "COMPLETED", "completed_utc": now_utc(), "file_hashes": hashes})
    staging.rename(PRODUCTION_DIR)
    print(f"Production model fitted on {len(ids)} specimens: {PRODUCTION_DIR}")


def load_saved_models(args, device):
    directory = Path(args.model_dir or PRODUCTION_DIR).resolve()
    if not (directory / "model_card.json").is_file():
        raise FileNotFoundError("Missing model_card.json; train the locked production model first")
    card = json.loads((directory / "model_card.json").read_text(encoding="utf-8"))
    for name, expected in card["file_hashes"].items():
        if sha256_file(directory / name) != expected:
            raise RuntimeError(f"Production artifact content changed: {name}")
    if card["code_hashes"] != code_hashes():
        raise RuntimeError("Current feature code differs from code used to train the production bundle")
    bundle = joblib.load(directory / "classifier_bundle.joblib")
    if bundle.get("schema_version") != MODEL_SCHEMA or bundle.get("profile") != PRIMARY or not bundle.get("production_model"):
        raise RuntimeError("Invalid model bundle")
    net = resnet50(weights=None)
    net.fc = nn.Identity()
    net.load_state_dict(torch.load(directory / "resnet50_backbone.pt", map_location="cpu", weights_only=True), strict=True)
    net = net.eval().to(device)
    transform = v12.transform_for_saved_resnet()
    if args.dino_repo:
        dino = torch.hub.load(str(args.dino_repo.resolve()), bundle["dino_architecture"], source="local")
    else:
        dino = torch.hub.load("facebookresearch/dinov2", bundle["dino_architecture"], trust_repo=True)
    dino.load_state_dict(torch.load(directory / "dinov2_backbone.pt", map_location="cpu", weights_only=True), strict=True)
    dino = dino.eval().to(device)
    if v16.model_fingerprint(net) != bundle["resnet_sha256"] or v16.model_fingerprint(dino) != bundle["dino_sha256"]:
        raise RuntimeError("Loaded backbone state is inconsistent with the saved fitted model")
    return bundle, net, dino, transform


def canonical_view(path, side):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        if image.size != (128, 128):
            raise RuntimeError(f"{side}: canonical RAW_RGB must be exactly 128x128 pixels, got {image.size} at {path}")
        if image.mode not in ("RGB", "RGBA", "L"):
            raise RuntimeError(f"{side}: unsupported image mode {image.mode} at {path}")
    return path


def read_external_entries(args):
    if args.left and args.right:
        return [{"specimen_id": args.specimen_id or "EXTERNAL_0001", "left_path": str(args.left), "right_path": str(args.right), "true_ruler": args.ruler or ""}]
    if args.manifest:
        frame = pd.read_csv(args.manifest, encoding="utf-8-sig", keep_default_na=False)
        expected = {"specimen_id", "left_path", "right_path"}
        if not expected.issubset(frame.columns):
            raise RuntimeError("External manifest needs specimen_id,left_path,right_path and optional true_ruler")
        entries = frame.to_dict("records")
        if not entries:
            raise RuntimeError("Empty external manifest")
        base = Path(args.manifest).resolve().parent
        for row in entries:
            for side in ("left_path", "right_path"):
                path = Path(str(row[side]))
                row[side] = str(path if path.is_absolute() else base / path)
        return entries
    raise RuntimeError("Provide --left and --right, or --manifest")


def predict_external(args):
    if EXTERNAL_DIR.exists() and args.output_dir is None:
        raise RuntimeError("Default external prediction directory exists; specify a fresh --output-dir")
    entries = read_external_entries(args)
    identifiers = [str(row["specimen_id"]).strip() for row in entries]
    if len(set(identifiers)) != len(identifiers) or not all(identifiers):
        raise RuntimeError("External specimen IDs must be unique and nonempty")
    mapping = {}
    for sid, record in zip(identifiers, entries):
        left = canonical_view(record["left_path"], "obverse")
        right = canonical_view(record["right_path"], "reverse")
        mapping[sid] = {("RAW_RGB", "Left"): left, ("RAW_RGB", "Right"): right}
    device = device_from_args(args)
    reproducibility(device)
    bundle, resnet, dino, transform = load_saved_models(args, device)
    original_hashes = {value for record in bundle["dataset_training_sha256"].values() for value in record.values()}
    repeated = []
    for sid in identifiers:
        for side in ("Left", "Right"):
            if sha256_file(mapping[sid][("RAW_RGB", side)]) in original_hashes:
                repeated.append({"specimen_id": sid, "view": side})
    if repeated and not args.allow_known_views:
        raise RuntimeError(f"Input images coincide with training images, not independent external evidence: {repeated[:8]}. Use --allow-known-views for demonstration only")
    deep, texture, sift, dino_pair = collect_features(identifiers, mapping, resnet, dino, transform, device, args.batch_size)
    scores = locked_scores(bundle, np.arange(len(identifiers), dtype=np.int64), deep, texture, sift, dino_pair, identifiers, mapping, resnet, transform, device, args.batch_size)[PRIMARY]
    rulers = bundle["rulers"]
    ranking = np.argsort(-scores, axis=1)
    predictions, rich = [], []
    provided_labels = []
    for index, sid in enumerate(identifiers):
        top = ranking[index, :3]
        given = str(entries[index].get("true_ruler", "") or "").strip()
        if given and given not in rulers:
            raise RuntimeError(f"Unknown ruler supplied for {sid}: {given}")
        provided_labels.append(given)
        predicted = rulers[int(ranking[index, 0])]
        predictions.append({"specimen_id": sid, "left_path": str(mapping[sid][("RAW_RGB", "Left")]), "right_path": str(mapping[sid][("RAW_RGB", "Right")]), "true_ruler": given, "predicted_ruler": predicted, "correct": int(predicted == given) if given else "", "top3_rulers": " | ".join(rulers[int(k)] for k in top), "top3_contains_truth": int(given in [rulers[int(k)] for k in top]) if given else "", "top1_normalized_decision_score": float(scores[index, top[0]]), "input_matches_training_file": any(item["specimen_id"] == sid for item in repeated)})
        rich.append({"specimen_id": sid, "true_ruler": given or None, "predicted_ruler": predicted, "top3": [{"ruler": rulers[int(k)], "normalized_decision_score": float(scores[index, k])} for k in top], "all_class_scores": {name: float(scores[index, j]) for j, name in enumerate(rulers)}})
    result = {"model": PRIMARY, "production_model_training_specimens": bundle["training_specimen_count"], "source": "user-provided external view pairs", "input_count": len(identifiers), "entries": rich, "training_image_matches": repeated, "score_warning": "Standardized SVM margins are not probabilities", "input_warning": "Inputs must already be canonical paired V2 RAW_RGB 128x128 views"}
    if provided_labels and all(provided_labels) and not repeated:
        truth = np.asarray([rulers.index(value) for value in provided_labels], dtype=np.int64)
        result["labeled_external_metrics"] = evaluation_metrics(truth, scores, rulers)
        result["external_label_count"] = len(np.unique(truth))
        result["external_metric_warning"] = "Only labels represented among supplied external specimens are included in present-class Macro-F1; this is not 18-class evidence unless all classes are represented"
    out = Path(args.output_dir or EXTERNAL_DIR).resolve()
    if out.exists():
        raise RuntimeError(f"External prediction output already exists: {out}")
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "predictions.csv", predictions)
    write_json(out / "predictions.json", result)
    print(pd.DataFrame(predictions)[["specimen_id", "predicted_ruler", "top3_rulers"]].to_string(index=False))
    print("Saved:", out)


def paper_report(args):
    if not (LOCK_DIR / "protocol.json").is_file():
        raise RuntimeError("Protocol lock missing")
    plan = json.loads((LOCK_DIR / "protocol.json").read_text(encoding="utf-8"))
    grouped = pd.read_csv(v17.EVALUATION / "summary_metrics.csv")
    if "profile" not in grouped.columns:
        raise RuntimeError("Grouped comparison table incomplete")
    holdout_results = None
    if (HOLDOUT_DIR / "metrics.json").is_file():
        holdout_results = json.loads((HOLDOUT_DIR / "metrics.json").read_text(encoding="utf-8"))
    production_status_file = PRODUCTION_DIR / "execution_status.json"
    deployment = production_status_file.is_file() and (PRODUCTION_DIR / "model_card.json").is_file() and json.loads(production_status_file.read_text(encoding="utf-8")).get("state") == "COMPLETED"
    if args.require_complete and (holdout_results is None or not deployment):
        raise RuntimeError("--require-complete needs finished holdout metrics and production model")
    out = Path(args.output_dir or (WORK / "paper_evidence")).resolve()
    if out.exists():
        raise RuntimeError(f"Report directory already exists: {out}")
    out.mkdir(parents=True, exist_ok=False)
    compare = grouped[grouped["profile"].isin(["V12_LOCKED", PRIMARY, "V17_DINO_CHESTPLATE_ROI"])].copy()
    compare.to_csv(out / "grouped_development_table.csv", index=False)
    summary = {"generated_utc": now_utc(), "protocol": plan, "grouped_comparison": compare.to_dict("records"), "one_time_internal_holdout": holdout_results, "production_model_exists": deployment, "publication_warning": "Development CV is repeated and correlated; the holdout was exposed historically in V1-V15. No independent external benchmark has been collected."}
    write_json(out / "research_record.json", summary)
    lines = [
        "# Gupta Archer coin classification: final evidence record",
        "",
        f"Locked architecture: **{PRIMARY}**.",
        "",
        "## Group-aware development comparison",
        "",
        "| Profile | Macro-F1 | Balanced accuracy | Accuracy | Top-3 |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in compare.iterrows():
        lines.append("| {profile} | {macro_f1_mean:.4f} | {balanced_accuracy_mean:.4f} | {accuracy_mean:.4f} | {top3_accuracy_mean:.4f} |".format(**row))
    lines.extend(["", "## Reserved internal evaluation", ""])
    if holdout_results is None:
        lines.append("Not yet evaluated. No reserved-test claim is available.")
    else:
        lines.append("97 specimens, 14 rulers with positive true-label support; historically exposed in V1-V15.")
        lines.append("")
        lines.extend(["| Profile | 14-ruler Macro-F1 | Balanced accuracy | Accuracy | Top-3 |", "|---|---:|---:|---:|---:|"])
        for row in holdout_results["metrics"]:
            lines.append(f"| {row['profile']} | {row['macro_f1_present_classes']:.4f} | {row['balanced_accuracy_present_classes']:.4f} | {row['accuracy']:.4f} | {row['top3_accuracy']:.4f} |")
    lines.extend(["", "## Model artifact", "", "Production fit: **{}**. The all-507 refit is a different fitted artifact from the 410-trained reserved-evaluation model.".format("complete" if deployment else "not yet executed"), "", "## Limitations", "", "- V1-V15 historically used all 507 specimens, so the 97 reserved coins are not genuinely independent external evidence.", "- The internal holdout has 14 true-label ruler classes, whereas grouped development CV includes all 18.", "- Multiple outer CV folds share specimens; do not interpret folds as independent test datasets.", "- No source-provenance grouping or independently collected new-photo test has been verified.", "- Canonical image preprocessing assumes an existing 128x128 paired view representation.", "- The fusion is established methodology; avoid claims of first-ever multi-side coin recognition or first-ever coin feature fusion.", ""])
    (out / "paper_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("Saved final research record:", out)


def selftest():
    truth = np.asarray([0, 0, 1, 1, 2, 2, 2], dtype=np.int64)
    scores = np.asarray([[1, 0, -1], [0, 1, -1], [0, 1, -1], [0, 1, -1], [-1, 0, 1], [-1, 1, 0], [-1, 0, 1]], dtype=np.float64)
    labels = ["A", "B", "C"]
    result = evaluation_metrics(truth, scores, labels)
    assert 0 <= result["macro_f1_present_classes"] <= 1
    assert result["classes_with_true_support"] == 3
    assert len(per_class_rows(PRIMARY, truth, scores, labels)) == 3
    assert len(rows_for_predictions(PRIMARY, list("ABCDEFG"), np.arange(7), truth, scores, labels)) == 7
    interval = wilson_interval(4, 7)
    assert 0 <= interval[0] <= interval[1] <= 1
    boot = stratified_bootstrap(truth, scores, labels, replicates=20)
    assert len(boot) == 4 and all(v["p2_5"] <= v["p97_5"] for v in boot.values())
    import tempfile
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        write_json(folder / "sample.json", {"a": 2})
        write_csv(folder / "sample.csv", [{"b": 3}])
        assert json.loads((folder / "sample.json").read_text(encoding="utf-8"))["a"] == 2
        assert int(pd.read_csv(folder / "sample.csv")["b"].iloc[0]) == 3
    print("Finalization selftest passed: metrics, per-ruler reports, prediction output, intervals, atomic file writers")


def arguments():
    parser = argparse.ArgumentParser(description="Gupta 18-class final protocol: lock, one-time reserved evaluation, production fit, optional new-coin inference, and manuscript evidence")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("selftest")
    commands.add_parser("lock")
    for name in ("holdout", "train", "predict"):
        command = commands.add_parser(name)
        command.add_argument("--batch-size", type=int, default=16)
        command.add_argument("--cpu", action="store_true")
        command.add_argument("--dino-repo", type=Path)
        if name != "predict":
            command.add_argument("--dino-model", choices=("dinov2_vits14",), default="dinov2_vits14")
        if name == "holdout":
            command.add_argument("--bootstrap", type=int, default=1000)
        if name == "predict":
            command.add_argument("--model-dir", type=Path)
            command.add_argument("--left", type=Path)
            command.add_argument("--right", type=Path)
            command.add_argument("--specimen-id", type=str)
            command.add_argument("--ruler", type=str)
            command.add_argument("--manifest", type=Path)
            command.add_argument("--output-dir", type=Path)
            command.add_argument("--allow-known-views", action="store_true")
    command = commands.add_parser("report")
    command.add_argument("--output-dir", type=Path)
    command.add_argument("--require-complete", action="store_true")
    return parser.parse_args()


def main():
    args = arguments()
    if args.command == "selftest":
        selftest()
    elif args.command == "lock":
        lock_protocol(args)
    elif args.command == "holdout":
        if args.batch_size < 1 or args.bootstrap < 1:
            raise ValueError("Invalid batch size or bootstrap count")
        holdout(args)
    elif args.command == "train":
        if args.batch_size < 1:
            raise ValueError("Invalid batch size")
        train(args)
    elif args.command == "predict":
        if args.batch_size < 1 or bool(args.left) != bool(args.right) or (args.manifest and args.left):
            raise ValueError("Provide either --manifest or a paired --left / --right input")
        predict_external(args)
    elif args.command == "report":
        paper_report(args)


if __name__ == "__main__":
    main()
