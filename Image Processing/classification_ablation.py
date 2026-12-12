from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from torchvision.transforms.functional import InterpolationMode


SEEDS = (11, 23, 37, 53, 71)
BATCH_SIZE = 32
NUM_WORKERS = 0
EXPECTED_SPECIMENS = 507
EXPECTED_CLASSES = 18


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-dir", type=Path, default=Path(__file__).resolve().parent / "enhancement_study")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--variants", nargs="+", default=None)
    parser.add_argument("--allow-incomplete-dataset", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


class CoinSideDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB")), index


def read_manifest(study_dir, variants_requested):
    manifest = study_dir / "variant_manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"Missing {manifest}. Run pipeline_v2.py first.")
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    available = {record["variant"] for record in records}
    variants = sorted(available) if variants_requested is None else variants_requested
    if "RAW_RGB" not in variants:
        variants.insert(0, "RAW_RGB")
    invalid = [variant for variant in variants if variant not in available]
    if invalid:
        raise ValueError(f"Requested variants not produced by pipeline: {invalid}")
    mapping = defaultdict(dict)
    metadata = {}
    for record in records:
        specimen_id = record["specimen_id"]
        key = (record["variant"], record["side"])
        if key in mapping[specimen_id]:
            raise RuntimeError(f"Duplicate variant/side for specimen {specimen_id}: {key}")
        mapping[specimen_id][key] = study_dir / Path(record["output_relative_path"])
        if specimen_id in metadata and metadata[specimen_id]["ruler"] != record["ruler"]:
            raise RuntimeError(f"Inconsistent label for specimen {specimen_id}")
        metadata[specimen_id] = {"ruler": record["ruler"], "original_path": record["source_relative_path"]}
    required = {(variant, side) for variant in variants for side in ("Left", "Right")}
    ids = sorted(mapping)
    for specimen_id in ids:
        missing = required - set(mapping[specimen_id])
        if missing:
            raise RuntimeError(f"Missing views {missing} for specimen {specimen_id}")
        for key in required:
            if not mapping[specimen_id][key].is_file():
                raise FileNotFoundError(mapping[specimen_id][key])
    return variants, ids, mapping, metadata


def extract_view(paths, model, transform, device):
    loader = DataLoader(
        CoinSideDataset(paths, transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )
    features = np.zeros((len(paths), 2048), dtype=np.float32)
    with torch.inference_mode():
        for images, indices in loader:
            values = model(images.to(device, non_blocking=True)).cpu().numpy().astype(np.float32)
            features[indices.numpy()] = values
    return normalize(features, norm="l2", axis=1).astype(np.float32)


def extract_variant(ids, mapping, variant, model, transform, device):
    left = extract_view([mapping[specimen_id][(variant, "Left")] for specimen_id in ids], model, transform, device)
    right = extract_view([mapping[specimen_id][(variant, "Right")] for specimen_id in ids], model, transform, device)
    return normalize(np.concatenate((left, right), axis=1), norm="l2", axis=1).astype(np.float32)


def top3_accuracy(y_true, scores, classes):
    indices = np.argsort(scores, axis=1)[:, -3:]
    candidates = classes[indices]
    return float(np.mean([y in candidate for y, candidate in zip(y_true, candidates)]))


def run_folds(features, y):
    rows = []
    for seed in SEEDS:
        splitter = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
        for fold, (train, test) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
            for variant, x in features.items():
                classifier = LinearSVC(C=1.0, class_weight="balanced", dual=True, max_iter=50000, random_state=seed * 100 + fold)
                classifier.fit(x[train], y[train])
                scores = classifier.decision_function(x[test])
                predictions = classifier.predict(x[test])
                rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "fold": fold,
                        "accuracy": accuracy_score(y[test], predictions),
                        "balanced_accuracy": balanced_accuracy_score(y[test], predictions),
                        "macro_precision": precision_score(y[test], predictions, average="macro", zero_division=0),
                        "macro_recall": recall_score(y[test], predictions, average="macro", zero_division=0),
                        "macro_f1": f1_score(y[test], predictions, average="macro", zero_division=0),
                        "top3_accuracy": top3_accuracy(y[test], scores, classifier.classes_),
                    }
                )
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    start = time.time()
    variants, ids, mapping, metadata = read_manifest(args.study_dir, args.variants)
    rulers = sorted({metadata[specimen_id]["ruler"] for specimen_id in ids})
    if not args.allow_incomplete_dataset and (len(ids) != EXPECTED_SPECIMENS or len(rulers) != EXPECTED_CLASSES):
        raise RuntimeError(f"Need {EXPECTED_SPECIMENS} specimens and {EXPECTED_CLASSES} rulers for official ablation; found {len(ids)} and {len(rulers)}. A pilot is not a valid final comparison.")
    labels_map = {ruler: idx for idx, ruler in enumerate(rulers)}
    labels = np.asarray([labels_map[metadata[specimen_id]["ruler"]] for specimen_id in ids], dtype=np.int64)
    counts = np.bincount(labels)
    if counts.min() < 2:
        raise RuntimeError("All evaluated ruler classes must have at least 2 specimens for stratified 2-fold CV")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Study images: {len(ids)} paired specimens, {len(rulers)} rulers, device={device}")
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights)
    model.fc = nn.Identity()
    model = model.eval().to(device)
    transform = Compose((Resize((224, 224), interpolation=InterpolationMode.BILINEAR, antialias=True), ToTensor(), Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))))
    features = {}
    durations = {}
    for variant in variants:
        began = time.time()
        features[variant] = extract_variant(ids, mapping, variant, model, transform, device)
        durations[variant] = round(time.time() - began, 3)
        print(f"Extracted {variant}: {features[variant].shape}; seconds={durations[variant]}", flush=True)
    fold_df = run_folds(features, labels)
    metrics = ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "top3_accuracy")
    summary = fold_df.groupby("variant")[list(metrics)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index().sort_values("macro_f1_mean", ascending=False)
    raw = fold_df[fold_df.variant == "RAW_RGB"].set_index(["seed", "fold"])
    paired_rows = []
    for variant in variants:
        if variant == "RAW_RGB":
            continue
        variant_df = fold_df[fold_df.variant == variant].set_index(["seed", "fold"])
        for seed, fold in raw.index:
            paired_rows.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "fold": fold,
                    **{f"delta_{metric}": float(variant_df.loc[(seed, fold), metric] - raw.loc[(seed, fold), metric]) for metric in metrics},
                }
            )
    pair_df = pd.DataFrame(paired_rows)
    pair_summary_rows = []
    if not pair_df.empty:
        for variant, group in pair_df.groupby("variant"):
            gains = group["delta_macro_f1"]
            pair_summary_rows.append({"variant": variant, "mean_macro_f1_delta_vs_raw": gains.mean(), "macro_f1_wins": int((gains > 0).sum()), "macro_f1_losses": int((gains < 0).sum()), "macro_f1_ties": int((gains == 0).sum()), "mean_balanced_accuracy_delta_vs_raw": group["delta_balanced_accuracy"].mean(), "mean_accuracy_delta_vs_raw": group["delta_accuracy"].mean()})
    paired_summary = pd.DataFrame(pair_summary_rows)
    folder = args.output_dir or args.study_dir / "classification_ablation"
    folder.mkdir(parents=True, exist_ok=True)
    fold_df.to_csv(folder / "fold_metrics.csv", index=False)
    summary.to_csv(folder / "summary_metrics.csv", index=False)
    pair_df.to_csv(folder / "paired_fold_deltas_vs_raw.csv", index=False)
    paired_summary.to_csv(folder / "paired_summary_vs_raw.csv", index=False)
    (folder / "run_config.json").write_text(json.dumps({"variants": variants, "specimens": len(ids), "classes": len(rulers), "seeds": SEEDS, "model": "ResNet50 IMAGENET1K_V2 frozen + dual-view balanced LinearSVC", "feature_extraction_seconds": durations, "seconds": round(time.time() - start, 3), "warning": "Exploratory evaluation. Repeated use of the same CV seeds for selection biases final performance. This is a frozen-ResNet diagnostic, not yet the full V7 classifier."}, indent=2), encoding="utf-8")
    print("\nClassification ablation summary\n", summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if not paired_summary.empty:
        print("\nPaired changes vs original RAW_RGB\n", paired_summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved: {folder}")


if __name__ == "__main__":
    main()
