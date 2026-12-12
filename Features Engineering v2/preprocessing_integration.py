from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter
from scipy.stats import f as f_distribution
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from skimage.feature import local_binary_pattern
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from torchvision.transforms.functional import InterpolationMode


WORKSPACE = Path(__file__).resolve().parent
DEFAULT_STUDY_DIR = WORKSPACE.parent / "Image Processing" / "enhancement_study"
SEEDS = (11, 23, 37, 53, 71)
PROFILES = {
    "P0_RAW_FULL": {"D": "RAW_RGB", "T": "RAW_RGB", "M": "RAW_RGB"},
    "P1_CLAHE_DEEP": {"D": "CLAHE_GRAY", "T": "RAW_RGB", "M": "RAW_RGB"},
    "P2_CLAHE_FULL": {"D": "CLAHE_GRAY", "T": "CLAHE_GRAY", "M": "CLAHE_GRAY"},
}
WEIGHTS = {"D": 0.35, "T": 0.35, "M": 0.30}
EXPECTED_SPECIMENS = 507
EXPECTED_CLASSES = 18
BATCH_SIZE = 32
SIFT_IMAGE_SIZE = 256
MASK_THRESHOLD = 250
SIFT_VOCABULARY = 64
SIFT_MAX_PER_VIEW = 128
SIFT_MAX_TRAINING = 30000
SIFT_INNER_RADIUS = 0.55
SIFT_OUTER_SECTORS = 8


class CoinDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB")), index


def args_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY_DIR)
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "preprocessing_comparison")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def load_manifest(study_dir):
    manifest_path = study_dir / "variant_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}")
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    mapping = defaultdict(dict)
    labels_by_specimen = {}
    sources_by_specimen = {}
    for row in rows:
        variant = row["variant"]
        if variant not in ("RAW_RGB", "CLAHE_GRAY"):
            continue
        specimen_id = row["specimen_id"]
        ruler = row["ruler"]
        side = row["side"]
        if side not in ("Left", "Right"):
            raise RuntimeError(f"Unexpected side {side!r} for {specimen_id}")
        if specimen_id in labels_by_specimen and labels_by_specimen[specimen_id] != ruler:
            raise RuntimeError(f"Conflicting ruler assignments: {specimen_id}")
        labels_by_specimen[specimen_id] = ruler
        sources_by_specimen[specimen_id] = row["source_relative_path"]
        key = (variant, side)
        if key in mapping[specimen_id]:
            raise RuntimeError(f"Duplicate entry for {specimen_id}: {key}")
        relative = Path(row["output_relative_path"])
        path = (study_dir / relative).resolve()
        if not path.is_relative_to(study_dir.resolve()):
            raise RuntimeError(f"Path escapes study directory: {relative}")
        mapping[specimen_id][key] = path
    ids = sorted(mapping)
    rulers = sorted(set(labels_by_specimen.values()))
    if len(ids) != EXPECTED_SPECIMENS or len(rulers) != EXPECTED_CLASSES:
        raise RuntimeError(f"Expected 507 specimens and 18 classes, found {len(ids)} and {len(rulers)}")
    required = {(variant, side) for variant in ("RAW_RGB", "CLAHE_GRAY") for side in ("Left", "Right")}
    for specimen_id in ids:
        if set(mapping[specimen_id]) != required:
            raise RuntimeError(f"Missing variant/side images for {specimen_id}: {required - set(mapping[specimen_id])}")
        for key, path in mapping[specimen_id].items():
            if not path.is_file():
                raise FileNotFoundError(f"Missing {key} for {specimen_id}: {path}")
    class_index = {ruler: index for index, ruler in enumerate(rulers)}
    y = np.asarray([class_index[labels_by_specimen[specimen_id]] for specimen_id in ids], dtype=np.int64)
    if np.bincount(y).min() < 2:
        raise RuntimeError("At least two specimens per class are required for 2-fold CV")
    return ids, rulers, mapping, labels_by_specimen, sources_by_specimen, y


def load_view(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def estimate_geometry(rgb):
    foreground = np.any(rgb < MASK_THRESHOLD, axis=2)
    yy, xx = np.where(foreground)
    height, width = rgb.shape[:2]
    if len(xx) < 100:
        return (width - 1) / 2, (height - 1) / 2, min(width, height) / 2, np.ones((height, width), dtype=bool)
    center_x = (float(xx.min()) + float(xx.max())) / 2
    center_y = (float(yy.min()) + float(yy.max())) / 2
    radius = max(1.0, min(float(xx.max() - xx.min() + 1), float(yy.max() - yy.min() + 1)) / 2)
    return center_x, center_y, radius, foreground


def geometry_maps(shape, center_x, center_y, radius):
    yy, xx = np.indices(shape)
    dx = xx.astype(np.float32) - center_x
    dy = yy.astype(np.float32) - center_y
    radial = np.sqrt(dx * dx + dy * dy) / radius
    angle = np.mod(np.arctan2(dy, dx) + 2 * np.pi, 2 * np.pi)
    return radial, angle


def fan_lbp(rgb):
    gray = rgb.astype(np.float32)
    gray = 0.299 * gray[:, :, 0] + 0.587 * gray[:, :, 1] + 0.114 * gray[:, :, 2]
    smoothed = np.clip(0.5 * gaussian_filter(gray, sigma=0.8) + 0.5 * median_filter(gray, size=3), 0, 255).astype(np.uint8)
    codes = local_binary_pattern(smoothed, P=8, R=1, method="default").astype(np.int32)
    center_x, center_y, radius, foreground = estimate_geometry(rgb)
    radial, angle = geometry_maps(smoothed.shape, center_x, center_y, radius)
    valid = foreground & (radial < 1.0)
    valid[0, :] = False
    valid[-1, :] = False
    valid[:, 0] = False
    valid[:, -1] = False
    histograms = []
    for sector in range(8):
        mask = valid & (angle >= sector * np.pi / 4) & (angle < (sector + 1) * np.pi / 4)
        hist = np.bincount(codes[mask], minlength=256).astype(np.float32)
        if hist.sum() > 0:
            hist /= hist.sum()
        histograms.append(hist)
    return np.concatenate(histograms)


def texture_features(ids, mapping, variant):
    per_view = {}
    for side in ("Left", "Right"):
        array = np.asarray([fan_lbp(load_view(mapping[sid][(variant, side)])) for sid in ids], dtype=np.float32)
        per_view[side] = normalize(array, norm="l2", axis=1).astype(np.float32)
    return normalize(np.concatenate((per_view["Left"], per_view["Right"]), axis=1), norm="l2", axis=1).astype(np.float32)


def deep_features(ids, mapping, variant, model, transform, device, batch_size):
    features = []
    for side in ("Left", "Right"):
        paths = [mapping[sid][(variant, side)] for sid in ids]
        loader = DataLoader(CoinDataset(paths, transform), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
        feature = np.zeros((len(ids), 2048), dtype=np.float32)
        with torch.inference_mode():
            for inputs, indices in loader:
                outputs = model(inputs.to(device, non_blocking=True)).cpu().numpy().astype(np.float32)
                feature[indices.numpy()] = outputs
        features.append(normalize(feature, norm="l2", axis=1).astype(np.float32))
    return normalize(np.concatenate(features, axis=1), norm="l2", axis=1).astype(np.float32)


def rootsift(descriptors):
    if descriptors is None or len(descriptors) == 0:
        return np.empty((0, 128), dtype=np.float32)
    descriptors = descriptors.astype(np.float32)
    descriptors /= descriptors.sum(axis=1, keepdims=True) + 1e-12
    return np.sqrt(descriptors).astype(np.float32)


def extract_sift_view(rgb, sift):
    original_height, original_width = rgb.shape[:2]
    cx, cy, radius, _ = estimate_geometry(rgb)
    resized = cv2.resize(rgb, (SIFT_IMAGE_SIZE, SIFT_IMAGE_SIZE), interpolation=cv2.INTER_CUBIC)
    cx *= SIFT_IMAGE_SIZE / original_width
    cy *= SIFT_IMAGE_SIZE / original_height
    radius *= min(SIFT_IMAGE_SIZE / original_width, SIFT_IMAGE_SIZE / original_height)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    yy, xx = np.indices(gray.shape)
    coin_mask = (np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) <= radius).astype(np.uint8) * 255
    keypoints, descriptors = sift.detectAndCompute(gray, coin_mask)
    descriptors = rootsift(descriptors)
    if len(keypoints) == 0:
        return descriptors, np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    coordinates = np.asarray([keypoint.pt for keypoint in keypoints], dtype=np.float32)
    dx = coordinates[:, 0] - cx
    dy = coordinates[:, 1] - cy
    radial = np.sqrt(dx * dx + dy * dy) / max(radius, 1.0)
    angle = np.mod(np.arctan2(dy, dx) + 2 * np.pi, 2 * np.pi)
    keep = radial <= 1.0
    return descriptors[keep], radial[keep].astype(np.float32), angle[keep].astype(np.float32)


def sift_features(ids, mapping, variant):
    sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=0.02, edgeThreshold=10, sigma=1.6)
    sides = {}
    for side in ("Left", "Right"):
        sides[side] = [extract_sift_view(load_view(mapping[sid][(variant, side)]), sift) for sid in ids]
    return sides


def sample_training_descriptors(data, train_indices, seed):
    rng = np.random.default_rng(seed)
    pieces = []
    for index in train_indices:
        for side in ("Left", "Right"):
            descriptor = data[side][index][0]
            if len(descriptor) > 0:
                if len(descriptor) > SIFT_MAX_PER_VIEW:
                    selection = rng.choice(len(descriptor), size=SIFT_MAX_PER_VIEW, replace=False)
                    descriptor = descriptor[selection]
                pieces.append(descriptor)
    if not pieces:
        raise RuntimeError("No RootSIFT descriptors available for the training split")
    pooled = np.concatenate(pieces, axis=0).astype(np.float32)
    if len(pooled) > SIFT_MAX_TRAINING:
        pooled = pooled[rng.choice(len(pooled), size=SIFT_MAX_TRAINING, replace=False)]
    if len(pooled) < SIFT_VOCABULARY:
        raise RuntimeError(f"Not enough SIFT descriptors to fit {SIFT_VOCABULARY} words")
    return pooled


def fit_vocabulary(data, train_indices, seed):
    descriptors = sample_training_descriptors(data, train_indices, seed)
    model = MiniBatchKMeans(n_clusters=SIFT_VOCABULARY, random_state=seed, batch_size=2048, n_init=3, max_iter=200, reassignment_ratio=0.01)
    model.fit(descriptors)
    return model, len(descriptors)


def normalized_histogram(words):
    hist = np.bincount(words, minlength=SIFT_VOCABULARY).astype(np.float32)
    if hist.sum() > 0:
        hist /= hist.sum()
    return hist


def encode_sift_view(result, vocabulary):
    descriptors, radial, angles = result
    if len(descriptors) == 0:
        return np.zeros((SIFT_OUTER_SECTORS + 2) * SIFT_VOCABULARY, dtype=np.float32)
    words = vocabulary.predict(descriptors)
    histograms = [normalized_histogram(words), normalized_histogram(words[radial < SIFT_INNER_RADIUS])]
    outer = radial >= SIFT_INNER_RADIUS
    for sector in range(SIFT_OUTER_SECTORS):
        start = sector * 2 * np.pi / SIFT_OUTER_SECTORS
        stop = (sector + 1) * 2 * np.pi / SIFT_OUTER_SECTORS
        histograms.append(normalized_histogram(words[outer & (angles >= start) & (angles < stop)]))
    combined = np.sqrt(np.maximum(np.concatenate(histograms), 0.0))
    norm = np.linalg.norm(combined)
    if norm > 0:
        combined /= norm
    return combined.astype(np.float32)


def motif_features(data, vocabulary):
    left = np.asarray([encode_sift_view(item, vocabulary) for item in data["Left"]], dtype=np.float32)
    right = np.asarray([encode_sift_view(item, vocabulary) for item in data["Right"]], dtype=np.float32)
    left = normalize(left, norm="l2", axis=1).astype(np.float32)
    right = normalize(right, norm="l2", axis=1).astype(np.float32)
    return normalize(np.concatenate((left, right), axis=1), norm="l2", axis=1).astype(np.float32)


def fit_svm(features, y, train_indices, seed):
    model = LinearSVC(C=1.0, class_weight="balanced", dual=True, max_iter=50000, random_state=seed)
    model.fit(features[train_indices], y[train_indices])
    return model


def normalized_scores(model, features, test_indices):
    values = np.asarray(model.decision_function(features[test_indices]), dtype=np.float64)
    mean = values.mean(axis=1, keepdims=True)
    std = values.std(axis=1, keepdims=True)
    std[std < 1e-12] = 1
    return (values - mean) / std


def score_metrics(y_true, scores):
    pred = scores.argmax(axis=1).astype(np.int64)
    top3 = np.argsort(scores, axis=1)[:, -3:]
    return pred, {
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "macro_precision": precision_score(y_true, pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
        "top3_accuracy": float(np.mean([label in candidates for label, candidates in zip(y_true, top3)])),
    }


def cv_f_statistic(paired):
    numerator = 0.0
    variance_total = 0.0
    for seed in SEEDS:
        differences = paired.loc[paired.seed == seed].sort_values("fold")["delta_macro_f1"].to_numpy()
        if len(differences) != 2:
            return math.nan, math.nan
        avg = differences.mean()
        numerator += float(np.sum(differences ** 2))
        variance_total += float(np.sum((differences - avg) ** 2))
    if variance_total <= 1e-14:
        return math.nan, math.nan
    statistic = numerator / (2 * variance_total)
    return statistic, float(f_distribution.sf(statistic, 10, 5))


def write_outputs(output_dir, ids, rulers, y, labels_by_specimen, sources_by_specimen, fold_rows, predictions, durations):
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(output_dir / "fold_metrics.csv", index=False)
    metrics = ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "top3_accuracy")
    summary = fold_df.groupby("profile")[list(metrics)].agg(["mean", "std"])
    summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
    summary = summary.reset_index().sort_values("macro_f1_mean", ascending=False)
    summary.to_csv(output_dir / "summary_metrics.csv", index=False)
    base = fold_df[fold_df.profile == "P0_RAW_FULL"].set_index(["seed", "fold"])
    paired_rows = []
    for profile in ("P1_CLAHE_DEEP", "P2_CLAHE_FULL"):
        compare = fold_df[fold_df.profile == profile].set_index(["seed", "fold"])
        for seed, fold in base.index:
            paired_rows.append({"profile": profile, "seed": seed, "fold": fold, **{f"delta_{key}": float(compare.loc[(seed, fold), key] - base.loc[(seed, fold), key]) for key in metrics}})
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(output_dir / "paired_fold_deltas_vs_P0.csv", index=False)
    comparison_rows = []
    for profile, group in paired_df.groupby("profile"):
        delta = group["delta_macro_f1"]
        f_stat, f_p = cv_f_statistic(group)
        repeat_deltas = group.groupby("seed")["delta_macro_f1"].mean()
        comparison_rows.append({
            "profile": profile,
            "mean_macro_f1_delta": float(delta.mean()),
            "macro_f1_wins": int((delta > 0).sum()),
            "macro_f1_losses": int((delta < 0).sum()),
            "macro_f1_ties": int((delta == 0).sum()),
            "repeat_mean_delta_std": float(repeat_deltas.std(ddof=1)),
            "five_by_two_f_statistic_exploratory": f_stat,
            "five_by_two_f_p_exploratory": f_p,
            "mean_accuracy_delta": float(group["delta_accuracy"].mean()),
            "mean_balanced_accuracy_delta": float(group["delta_balanced_accuracy"].mean()),
            "mean_top3_delta": float(group["delta_top3_accuracy"].mean()),
        })
    paired_summary = pd.DataFrame(comparison_rows)
    paired_summary.to_csv(output_dir / "paired_summary_vs_P0.csv", index=False)
    prediction_df = pd.DataFrame(predictions)
    prediction_df.to_csv(output_dir / "test_predictions.csv", index=False)
    class_rows = []
    for profile, group in prediction_df.groupby("profile"):
        for class_index, ruler in enumerate(rulers):
            positives = group[group.true_class == class_index]
            total = len(positives)
            correct = int((positives.predicted_class == class_index).sum())
            class_rows.append({"profile": profile, "ruler": ruler, "evaluation_count": total, "correct": correct, "recall": correct / total if total else 0.0})
        cm = confusion_matrix(group.true_class, group.predicted_class, labels=np.arange(len(rulers)))
        pd.DataFrame(cm, index=rulers, columns=rulers).to_csv(output_dir / f"confusion_{profile}.csv")
    per_class = pd.DataFrame(class_rows)
    per_class.to_csv(output_dir / "per_class_recall.csv", index=False)
    wide = per_class.pivot(index="ruler", columns="profile", values="recall")
    wide["P1_minus_P0"] = wide["P1_CLAHE_DEEP"] - wide["P0_RAW_FULL"]
    wide["P2_minus_P0"] = wide["P2_CLAHE_FULL"] - wide["P0_RAW_FULL"]
    wide.to_csv(output_dir / "per_class_recall_changes.csv")
    (output_dir / "config.json").write_text(json.dumps({
        "profiles": PROFILES,
        "locked_branch_weights": WEIGHTS,
        "specimens": len(ids),
        "classes": len(rulers),
        "seeds": SEEDS,
        "split": "5 repetitions x 2 stratified specimen-level folds",
        "v9_reference_macro_f1": 0.3966,
        "source_file_by_specimen": sources_by_specimen,
        "durations_seconds": durations,
        "caveats": [
            "Development CV only: the same seeds were used during previous model selection; not an untouched external test.",
            "SIFT vocabularies and linear SVMs are fitted using training specimens only.",
            "V9 original raw full-hybrid Macro-F1 should reproduce approximately 0.3966 before interpreting P1 or P2.",
            "Exploratory F-test p-values are not multiplicity-corrected or confirmatory evidence.",
        ],
    }, indent=2), encoding="utf-8")
    print("\nP0/P1/P2 full-hybrid summary\n", summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nPaired comparisons versus P0\n", paired_summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    baseline_f1 = float(summary.loc[summary.profile == "P0_RAW_FULL", "macro_f1_mean"].iloc[0])
    print(f"\nRaw full-hybrid reproduction check: {baseline_f1:.4f} (V9 reference 0.3966)")
    if abs(baseline_f1 - 0.3966) > 0.005:
        print("WARNING: P0 differs materially from V9. Diagnose preprocessing, versions, and fold ordering before interpreting changes.")
    print(f"\nResults saved: {output_dir}")


def main():
    args = args_parser()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.set_float32_matmul_precision("high")
    study_dir = args.study_dir.resolve()
    ids, rulers, mapping, labels_by_specimen, sources_by_specimen, y = load_manifest(study_dir)
    print(f"Verified manifest: {len(ids)} specimens, {len(rulers)} classes")
    print("Class distribution:", dict(Counter(labels_by_specimen.values())))
    print("Profiles:", json.dumps(PROFILES, indent=2))
    print("Input directory:", study_dir)
    if args.validate_only:
        checked = 0
        for sid in ids:
            for variant in ("RAW_RGB", "CLAHE_GRAY"):
                for side in ("Left", "Right"):
                    path = mapping[sid][(variant, side)]
                    with Image.open(path) as image:
                        if image.size != (128, 128):
                            raise RuntimeError(f"Unexpected dimensions {image.size}: {path}")
                        image.verify()
                    checked += 1
        print(f"Validated {checked} side images: RGB-source and CLAHE, Left/Right, 128x128.")
        print("Manifest validation complete. No feature extraction or model downloads occurred.")
        return
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Device:", device)
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights).eval().to(device)
    model.fc = nn.Identity()
    transform = Compose([Resize((224, 224), interpolation=InterpolationMode.BILINEAR, antialias=True), ToTensor(), Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
    duration = {}
    start = time.perf_counter()
    deep = {}
    texture = {}
    sift = {}
    for variant in ("RAW_RGB", "CLAHE_GRAY"):
        stamp = time.perf_counter()
        deep[variant] = deep_features(ids, mapping, variant, model, transform, device, args.batch_size)
        duration[f"deep_{variant}"] = time.perf_counter() - stamp
        print(f"Deep {variant}: {deep[variant].shape}, {duration[f'deep_{variant}']:.1f}s", flush=True)
        stamp = time.perf_counter()
        texture[variant] = texture_features(ids, mapping, variant)
        duration[f"texture_{variant}"] = time.perf_counter() - stamp
        print(f"LBP {variant}: {texture[variant].shape}, {duration[f'texture_{variant}']:.1f}s", flush=True)
        stamp = time.perf_counter()
        sift[variant] = sift_features(ids, mapping, variant)
        duration[f"sift_{variant}"] = time.perf_counter() - stamp
        print(f"RootSIFT {variant}: {duration[f'sift_{variant}']:.1f}s", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    rows = []
    predictions = []
    for seed in SEEDS:
        splitter = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
        for fold, (train, test) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
            fold_seed = seed * 100 + fold
            branch_scores = {}
            for variant in ("RAW_RGB", "CLAHE_GRAY"):
                stamp = time.perf_counter()
                vocabulary, n_descriptors = fit_vocabulary(sift[variant], train, fold_seed)
                motif = motif_features(sift[variant], vocabulary)
                for branch, array in (("D", deep[variant]), ("T", texture[variant]), ("M", motif)):
                    classifier = fit_svm(array, y, train, fold_seed)
                    if not np.array_equal(classifier.classes_, np.arange(len(rulers))):
                        raise RuntimeError("Unexpected SVM class order")
                    branch_scores[(branch, variant)] = normalized_scores(classifier, array, test)
                print(f"Seed {seed} fold {fold} {variant}: codebook {n_descriptors} descriptors, {time.perf_counter()-stamp:.1f}s", flush=True)
            truth = y[test]
            for name, branch_variants in PROFILES.items():
                scores = sum(WEIGHTS[branch] * branch_scores[(branch, branch_variants[branch])] for branch in ("D", "T", "M"))
                pred, metrics = score_metrics(truth, scores)
                rows.append({"profile": name, "seed": seed, "fold": fold, "train_size": len(train), "test_size": len(test), **metrics})
                for j, index in enumerate(test):
                    predictions.append({"profile": name, "seed": seed, "fold": fold, "specimen_id": ids[index], "source_relative_path": sources_by_specimen[ids[index]], "ruler": rulers[truth[j]], "true_class": int(truth[j]), "predicted_class": int(pred[j]), "predicted_ruler": rulers[pred[j]]})
            current = pd.DataFrame([r for r in rows if r["seed"] == seed and r["fold"] == fold])
            print("\n", current[["profile", "accuracy", "balanced_accuracy", "macro_f1", "top3_accuracy"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"), "\n", flush=True)
    duration["total"] = time.perf_counter() - start
    write_outputs(args.output_dir.resolve(), ids, rulers, y, labels_by_specimen, sources_by_specimen, rows, predictions, duration)


if __name__ == "__main__":
    main()
