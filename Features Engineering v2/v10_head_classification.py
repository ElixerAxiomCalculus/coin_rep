
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import normalize
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from torchvision.transforms.functional import InterpolationMode

import preprocessing_integration as p0
import head_detector_v2 as h2
import head_refinement_h3b as h3b


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent / "Image Processing" / "enhancement_study"
MANUAL_HEADS = ROOT / "head" / "production_v1" / "manual_heads_160.csv"
DEFAULT_OUTPUT = ROOT / "v10_head_classification"
SEEDS = (11, 23, 37, 53, 71)
HEAD_CONTEXT = 1.45
HEAD_FUSION_WEIGHT = 0.20
RIDGE_ALPHA = 150.0
RIDGE_STRENGTH = 1.0
INNER_FOLDS = 4
BATCH_SIZE = 32
EXPECTED_MACRO_F1 = 0.3966


def read_manual_heads(ids, rulers, y):
    if not MANUAL_HEADS.is_file():
        raise FileNotFoundError(MANUAL_HEADS)

    with MANUAL_HEADS.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if len(rows) != 160:
        raise RuntimeError(
            f"Expected 160 manual head boxes; found {len(rows)}"
        )

    index = {sid: pos for pos, sid in enumerate(ids)}
    boxes = {}

    for row in rows:
        sid = row["specimen_id"]

        if sid not in index or sid in boxes:
            raise RuntimeError(
                f"Unknown or duplicate manual specimen: {sid}"
            )

        if row["ruler"] != rulers[int(y[index[sid]])]:
            raise RuntimeError(f"Ruler mismatch: {sid}")

        box = np.array(
            [float(row[k]) for k in ("x0", "y0", "x1", "y1")],
            dtype=np.float32,
        )

        if (
            not np.isfinite(box).all()
            or box[0] < 0
            or box[1] < 0
            or box[2] > 128
            or box[3] > 128
            or box[2] <= box[0]
            or box[3] <= box[1]
        ):
            raise RuntimeError(f"Invalid manual head box: {sid}")

        boxes[sid] = box

    return boxes


def setup_global_model(device):
    model = resnet50(
        weights=ResNet50_Weights.IMAGENET1K_V2
    ).eval().to(device)

    model.fc = nn.Identity()

    transform = Compose([
        Resize(
            (224, 224),
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        ),
        ToTensor(),
        Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    return model, transform


def global_baseline(ids, mapping, y, model, transform, device, batch_size):
    print("Extracting locked P0 global features ...", flush=True)

    deep = p0.deep_features(
        ids, mapping, "RAW_RGB", model,
        transform, device, batch_size,
    )

    texture = p0.texture_features(
        ids, mapping, "RAW_RGB"
    )

    sift = p0.sift_features(
        ids, mapping, "RAW_RGB"
    )

    print(
        f"Global D={deep.shape}, T={texture.shape}, "
        f"SIFT={len(sift['Left'])} paired coins"
    )

    folds = []

    for seed in SEEDS:
        splitter = StratifiedKFold(
            n_splits=2,
            shuffle=True,
            random_state=seed,
        )

        for fold, (train, test) in enumerate(
            splitter.split(np.zeros(len(y)), y),
            1,
        ):
            fold_seed = seed * 100 + fold

            vocabulary, count = p0.fit_vocabulary(
                sift, train, fold_seed
            )

            motif = p0.motif_features(
                sift, vocabulary
            )

            scores = {}

            for name, array in (
                ("D", deep),
                ("T", texture),
                ("M", motif),
            ):
                classifier = p0.fit_svm(
                    array, y, train, fold_seed
                )

                scores[name] = p0.normalized_scores(
                    classifier, array, test
                )

            fused = (
                0.35 * scores["D"]
                + 0.35 * scores["T"]
                + 0.30 * scores["M"]
            )

            _, metrics = p0.score_metrics(
                y[test], fused
            )

            print(
                f"Global seed={seed} fold={fold} "
                f"F1={metrics['macro_f1']:.4f}, "
                f"vocabulary={count}",
                flush=True,
            )

            folds.append({
                "seed": seed,
                "fold": fold,
                "train": train,
                "test": test,
                "fold_seed": fold_seed,
                "scores": fused,
                "global_metrics": metrics,
            })

    reproduced = float(np.mean([
        entry["global_metrics"]["macro_f1"]
        for entry in folds
    ]))

    print(
        f"P0 reproduction Macro-F1={reproduced:.4f}; "
        f"reference={EXPECTED_MACRO_F1:.4f}"
    )

    if abs(reproduced - EXPECTED_MACRO_F1) > 0.005:
        raise RuntimeError(
            "P0 reproduction failed; diagnose the global "
            "baseline before interpreting head results"
        )

    return folds


def prior_to_box(prior):
    center_x, center_y, width, height = np.asarray(
        prior[0],
        dtype=np.float64,
    )

    return np.array([
        (center_x - width / 2) * 128,
        (center_y - height / 2) * 128,
        (center_x + width / 2) * 128,
        (center_y + height / 2) * 128,
    ], dtype=np.float32)


def region_crop(image, box, factor):
    x0, y0, x1, y1 = [float(v) for v in box]

    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2

    side = max(
        24,
        min(
            160,
            int(round(max(x1 - x0, y1 - y0) * factor)),
        ),
    )

    left = int(round(cx - side / 2))
    top = int(round(cy - side / 2))

    right = left + side
    bottom = top + side

    overlap = (
        max(0, left),
        max(0, top),
        min(image.width, right),
        min(image.height, bottom),
    )

    canvas = Image.new(
        "RGB", (side, side), "white"
    )

    if overlap[2] > overlap[0] and overlap[3] > overlap[1]:
        clipped = image.crop(overlap)

        canvas.paste(
            clipped,
            (
                overlap[0] - left,
                overlap[1] - top,
            ),
        )

    return canvas


def roi_embeddings(
    ids, mapping, boxes, model,
    transform, device, batch_size,
):
    output = np.empty(
        (len(ids), 2048),
        dtype=np.float32,
    )

    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            end = min(
                start + batch_size,
                len(ids),
            )

            tensors = []

            for index in range(start, end):
                sid = ids[index]

                path = mapping[sid][
                    ("RAW_RGB", "Left")
                ]

                with Image.open(path) as source:
                    crop = region_crop(
                        source.convert("RGB"),
                        boxes[index],
                        HEAD_CONTEXT,
                    )

                tensors.append(
                    transform(crop)
                )

            batch = torch.stack(
                tensors
            ).to(device)

            output[start:end] = (
                model(batch)
                .cpu()
                .numpy()
                .astype(np.float32)
            )

    return normalize(
        output,
        norm="l2",
        axis=1,
    ).astype(np.float32)


def fold_head_boxes(
    ids, mapping, train_indices,
    test_indices, manual, h1, extractor,
):
    manual_train = [
        i for i in train_indices
        if ids[int(i)] in manual
    ]

    if len(manual_train) < 30:
        raise RuntimeError(
            f"Only {len(manual_train)} supervised heads "
            "in outer training fold"
        )

    manual_train = np.asarray(
        manual_train,
        dtype=np.int64,
    )

    index_to_item = {
        int(i): h1.AnnotatedImage(
            path=mapping[ids[int(i)]][
                ("CLAHE_GRAY", "Left")
            ],
            ground_truth=manual[ids[int(i)]],
        )
        for i in manual_train
    }

    full_items = [
        index_to_item[int(i)]
        for i in manual_train
    ]

    fallback_prior = h1.fit_geometry_prior(
        full_items
    )

    median_box = prior_to_box(
        fallback_prior
    )

    oof_boxes = {}
    oof_features = {}

    meta_features = []
    meta_targets = []

    inner_cv = KFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=23,
    )

    train_indices = np.asarray(
        train_indices,
        dtype=np.int64,
    )

    for internal_fold, (
        inner_train, inner_holdout
    ) in enumerate(
        inner_cv.split(train_indices),
        1,
    ):
        fitting = train_indices[inner_train]
        heldout = train_indices[inner_holdout]

        inner_manual = [
            index_to_item[int(i)]
            for i in fitting
            if int(i) in index_to_item
        ]

        if len(inner_manual) < 15:
            raise RuntimeError(
                "Too few annotated specimens "
                "for an inner-fold head detector"
            )

        classifier, prior = h1.fit_head_classifier(
            inner_manual,
            extractor,
        )

        for idx in heldout:
            idx = int(idx)

            path = mapping[ids[idx]][
                ("CLAHE_GRAY", "Left")
            ]

            (
                data,
                box,
                feature,
                _,
                _,
                _,
            ) = h3b.extract_h2_prediction(
                h1,
                extractor,
                classifier,
                prior,
                SimpleNamespace(path=path),
            )

            if box is not None:
                oof_boxes[idx] = np.asarray(
                    box,
                    dtype=np.float32,
                )

                oof_features[idx] = feature

                if idx in index_to_item:
                    meta_features.append(
                        feature
                    )

                    meta_targets.append(
                        h3b.correction_target(
                            box,
                            manual[ids[idx]],
                            data["size"],
                        )
                    )

        print(
            f"  Inner head fold "
            f"{internal_fold}/{INNER_FOLDS}: "
            f"annotations={len(inner_manual)}",
            flush=True,
        )

    if len(oof_boxes) < len(train_indices) * 0.8:
        raise RuntimeError(
            "Head detector failed to produce boxes "
            "for too many training images"
        )

    if len(meta_features) < 25:
        raise RuntimeError(
            "Insufficient out-of-fold head boxes "
            "for ridge refiner"
        )

    refiner = h3b.fit_regressor(
        np.stack(meta_features),
        np.stack(meta_targets),
        RIDGE_ALPHA,
    )

    result = [None] * len(ids)
    flags = [""] * len(ids)

    for idx in train_indices:
        idx = int(idx)
        box = oof_boxes.get(idx)

        if box is None:
            result[idx] = median_box.copy()
            flags[idx] = "oof_geometry_fallback"
        else:
            correction = refiner.predict(
                oof_features[idx][None, :]
            )[0]

            result[idx] = h3b.apply_correction(
                box,
                correction,
                (128, 128),
                RIDGE_STRENGTH,
            )

            flags[idx] = "oof_head_prediction"

    final_classifier, final_prior = (
        h1.fit_head_classifier(
            full_items,
            extractor,
        )
    )

    final_median_box = prior_to_box(
        final_prior
    )

    for idx in test_indices:
        idx = int(idx)

        path = mapping[ids[idx]][
            ("CLAHE_GRAY", "Left")
        ]

        (
            data,
            box,
            features,
            _,
            _,
            _,
        ) = h3b.extract_h2_prediction(
            h1,
            extractor,
            final_classifier,
            final_prior,
            SimpleNamespace(path=path),
        )

        if box is None:
            result[idx] = final_median_box.copy()
            flags[idx] = "test_geometry_fallback"
        else:
            correction = refiner.predict(
                features[None, :]
            )[0]

            result[idx] = h3b.apply_correction(
                box,
                correction,
                data["size"],
                RIDGE_STRENGTH,
            )

            flags[idx] = "test_head_prediction"

    if any(
        result[int(idx)] is None
        for idx in np.r_[train_indices, test_indices]
    ):
        raise RuntimeError(
            "Incomplete fold head boxes"
        )

    fallback_count = sum(
        "fallback" in flag
        for flag in flags
    )

    print(
        f"  Fold head detector: "
        f"{len(manual_train)} training labels, "
        f"{len(meta_features)} OOF refiner targets, "
        f"{fallback_count} fallbacks",
        flush=True,
    )

    return (
        result,
        [final_median_box.copy() for _ in ids],
        flags,
        len(manual_train),
    )


def write_outputs(
    output, rows, predictions,
    head_rows, fold_limit,
):
    if not rows:
        return

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    fold_df = pd.DataFrame(rows)

    fold_df.to_csv(
        output / "fold_metrics.csv",
        index=False,
    )

    metrics = (
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "top3_accuracy",
    )

    summary = fold_df.groupby(
        "profile"
    )[list(metrics)].agg(
        ["mean", "std"]
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = (
        summary.reset_index()
        .sort_values("macro_f1_mean", ascending=False)
    )

    summary.to_csv(
        output / "summary_metrics.csv",
        index=False,
    )

    prediction_df = pd.DataFrame(predictions)

    prediction_df.to_csv(
        output / "test_predictions.csv",
        index=False,
    )

    class_df = prediction_df.groupby(
        ["profile", "ruler"],
        as_index=False,
    ).agg(
        evaluated=("correct", "size"),
        correct=("correct", "sum"),
    )

    class_df["recall"] = (
        class_df["correct"]
        / class_df["evaluated"]
    )

    class_df.to_csv(
        output / "per_class_recall.csv",
        index=False,
    )

    pd.DataFrame(head_rows).to_csv(
        output / "fold_head_boxes.csv",
        index=False,
    )

    baseline = fold_df[
        fold_df.profile == "V10A_GLOBAL"
    ].set_index(
        ["seed", "fold"]
    )

    pairs = []

    for name in (
        "V10B_GLOBAL_FIXED",
        "V10C_GLOBAL_DETECTED",
    ):
        other = fold_df[
            fold_df.profile == name
        ].set_index(
            ["seed", "fold"]
        )

        for key in baseline.index:
            record = {
                "profile": name,
                "seed": key[0],
                "fold": key[1],
            }

            for metric in metrics:
                record[f"delta_{metric}"] = float(
                    other.loc[key, metric]
                    - baseline.loc[key, metric]
                )

            pairs.append(record)

    paired_df = pd.DataFrame(pairs)

    paired_df.to_csv(
        output / "paired_fold_deltas.csv",
        index=False,
    )

    if not paired_df.empty:
        paired_df.groupby(
            "profile"
        )["delta_macro_f1"].agg(
            ["mean", "std", "count"]
        ).to_csv(
            output / "paired_macro_f1_summary.csv"
        )

    config = {
        "evaluation": (
            "Development repeated stratified "
            "5x2 specimen-level CV"
        ),
        "global": (
            "Locked P0 raw RGB ResNet50 + "
            "fan-LBP + RootSIFT BoW"
        ),
        "fusion_global": {
            "D": 0.35,
            "T": 0.35,
            "M": 0.30,
        },
        "roi": (
            "Raw-RGB obverse, 2048-dimensional "
            "frozen ImageNet ResNet50"
        ),
        "localizer": (
            "CLAHE OWLv2 H2 selector + H3B ridge; "
            "outer-train annotations only"
        ),
        "roi_train_generation": (
            "Inner four-fold out-of-fold head "
            "predictions for outer training specimens"
        ),
        "roi_test_generation": (
            "Head detector fitted on "
            "outer training specimens only"
        ),
        "head_context_factor": HEAD_CONTEXT,
        "head_score_weight": HEAD_FUSION_WEIGHT,
        "ridge_alpha": RIDGE_ALPHA,
        "ridge_strength": RIDGE_STRENGTH,
        "folds_executed": fold_limit,
        "historical_p0_reference_macro_f1": (
            EXPECTED_MACRO_F1
        ),
        "caveat": (
            "Exploratory: earlier method development "
            "used the same dataset and seeds. "
            "Full-dataset production head predictions "
            "are not used."
        ),
    }

    (
        output / "config.json"
    ).write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print(
        "\nV10 COMPARISON\n",
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        ),
    )

    print(
        "\nPaired Macro-F1 changes\n",
        paired_df.groupby(
            "profile"
        )["delta_macro_f1"].agg(
            ["mean", "count"]
        ).to_string(
            float_format=lambda x: f"{x:+.4f}",
        ),
    )

    print("\nResults:", output)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--validate-only",
        action="store_true",
    )

    parser.add_argument(
        "--max-folds",
        type=int,
        default=10,
        choices=range(1, 11),
        metavar="1..10",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
    )

    args = parser.parse_args()

    if (
        args.output_dir.exists()
        and (args.output_dir / "fold_metrics.csv").exists()
        and not args.validate_only
    ):
        raise RuntimeError(
            f"Output already contains V10 metrics: "
            f"{args.output_dir}. "
            "Choose a new --output-dir."
        )

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.set_float32_matmul_precision("high")

    (
        ids,
        rulers,
        mapping,
        labels_by_specimen,
        sources_by_specimen,
        y,
    ) = p0.load_manifest(STUDY)

    manual = read_manual_heads(
        ids,
        rulers,
        y,
    )

    print(
        f"Verified {len(ids)} specimens, "
        f"{len(rulers)} rulers, "
        f"{len(manual)} manual head boxes"
    )

    if args.validate_only:
        from collections import Counter

        print(
            "Manual head classes:",
            dict(Counter(
                labels_by_specimen[sid]
                for sid in manual
            )),
        )

        print(
            "Geometry: 128x128 CLAHE detection, "
            "raw-RGB ROI features"
        )

        print(
            "V10-A/B/C validation passed; "
            "no models loaded"
        )

        return

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    model, transform = setup_global_model(
        device
    )

    folds = global_baseline(
        ids,
        mapping,
        y,
        model,
        transform,
        device,
        args.batch_size,
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()

    h1 = h2.load_h1_module()

    h1.CACHE_DIR = (
        h2.OUTPUT_DIR / "feature_cache"
    )

    extractor = h1.OwlCandidateExtractor()

    results = []
    predictions = []
    head_rows = []

    for entry in folds[:args.max_folds]:
        seed = entry["seed"]
        fold = entry["fold"]
        train = entry["train"]
        test = entry["test"]
        fold_seed = entry["fold_seed"]

        print(
            f"\nV10 seed={seed}, fold={fold}: "
            f"train={len(train)}, test={len(test)}",
            flush=True,
        )

        start = time.perf_counter()

        (
            detected_boxes,
            fixed_boxes,
            flags,
            count,
        ) = fold_head_boxes(
            ids,
            mapping,
            train,
            test,
            manual,
            h1,
            extractor,
        )

        detected_features = roi_embeddings(
            ids,
            mapping,
            detected_boxes,
            model,
            transform,
            device,
            args.batch_size,
        )

        fixed_features = roi_embeddings(
            ids,
            mapping,
            fixed_boxes,
            model,
            transform,
            device,
            args.batch_size,
        )

        global_scores = entry["scores"]

        svm_detected = p0.fit_svm(
            detected_features,
            y,
            train,
            fold_seed,
        )

        svm_fixed = p0.fit_svm(
            fixed_features,
            y,
            train,
            fold_seed,
        )

        expected_classes = np.arange(
            len(rulers)
        )

        if (
            not np.array_equal(
                svm_detected.classes_,
                expected_classes,
            )
            or not np.array_equal(
                svm_fixed.classes_,
                expected_classes,
            )
        ):
            raise RuntimeError(
                "ROI SVM class mismatch"
            )

        detected_scores = p0.normalized_scores(
            svm_detected,
            detected_features,
            test,
        )

        fixed_scores = p0.normalized_scores(
            svm_fixed,
            fixed_features,
            test,
        )

        scores_by_profile = {
            "V10A_GLOBAL": global_scores,
            "V10B_GLOBAL_FIXED": (
                (1 - HEAD_FUSION_WEIGHT) * global_scores
                + HEAD_FUSION_WEIGHT * fixed_scores
            ),
            "V10C_GLOBAL_DETECTED": (
                (1 - HEAD_FUSION_WEIGHT) * global_scores
                + HEAD_FUSION_WEIGHT * detected_scores
            ),
        }

        for name, scores in scores_by_profile.items():
            predicted, metrics = p0.score_metrics(
                y[test],
                scores,
            )

            results.append({
                "profile": name,
                "seed": seed,
                "fold": fold,
                "train_images": len(train),
                "test_images": len(test),
                "head_training_annotations": count,
                **metrics,
            })

            for index, position in enumerate(test):
                predictions.append({
                    "profile": name,
                    "seed": seed,
                    "fold": fold,
                    "specimen_id": ids[int(position)],
                    "ruler": rulers[int(y[position])],
                    "predicted_ruler": rulers[
                        int(predicted[index])
                    ],
                    "correct": int(
                        predicted[index] == y[position]
                    ),
                })

        for position in test:
            position = int(position)
            box = detected_boxes[position]

            head_rows.append({
                "seed": seed,
                "fold": fold,
                "specimen_id": ids[position],
                "ruler": rulers[int(y[position])],
                "box_source": flags[position],
                "x0": float(box[0]),
                "y0": float(box[1]),
                "x1": float(box[2]),
                "y1": float(box[3]),
                "manual_annotation_present_but_unused": int(
                    ids[position] in manual
                ),
            })

        current = [
            row for row in results
            if (
                row["seed"] == seed
                and row["fold"] == fold
            )
        ]

        print(
            "  Fold results: "
            + "; ".join(
                f"{row['profile']} "
                f"F1={row['macro_f1']:.4f}"
                for row in current
            )
        )

        print(
            f"  Elapsed fold: "
            f"{time.perf_counter()-start:.1f}s",
            flush=True,
        )

        write_outputs(
            args.output_dir,
            results,
            predictions,
            head_rows,
            args.max_folds,
        )

    print(
        "\nAll selected V10 folds complete"
    )


if __name__ == "__main__":
    main()
