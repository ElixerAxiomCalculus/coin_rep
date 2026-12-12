
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.preprocessing import normalize

import preprocessing_integration as p0
import v10_head_classification as v10


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent / "Image Processing" / "enhancement_study"
DATASETS = ROOT / "parts" / "annotation_datasets_v1"
HEAD_MANUAL = ROOT / "head" / "production_v1" / "manual_heads_160.csv"
DEFAULT_OUTPUT = ROOT / "v11_fixed_part_ablation"

PARTS = {
    "head": ("Left", 160),
    "arrow": ("Left", 100),
    "bow": ("Left", 100),
    "chestplate": ("Left", 100),
    "goddess_figure": ("Right", 100),
    "left_hand_item": ("Right", 100),
    "right_hand_item": ("Right", 100),
}

PROFILE_PARTS = {
    "V11A_GLOBAL": (),
    "V11_HEAD": ("head",),
    "V11_ARROW": ("arrow",),
    "V11_BOW": ("bow",),
    "V11_CHESTPLATE": ("chestplate",),
    "V11_GODDESS": ("goddess_figure",),
    "V11_LEFT_ITEM": ("left_hand_item",),
    "V11_RIGHT_ITEM": ("right_hand_item",),
    "V11_OBVERSE3": ("arrow", "bow", "chestplate"),
    "V11_REVERSE3": (
        "goddess_figure",
        "left_hand_item",
        "right_hand_item",
    ),
    "V11_SIX_PARTS": (
        "arrow",
        "bow",
        "chestplate",
        "goddess_figure",
        "left_hand_item",
        "right_hand_item",
    ),
    "V11_ALL7": tuple(PARTS),
}

SEEDS = (11, 23, 37, 53, 71)
FUSION_GLOBAL = 0.80
FUSION_ROI = 0.20
EXPECTED_P0_F1 = 0.3966
BATCH_SIZE = 32


def read_csv(path):
    with Path(path).open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        return list(csv.DictReader(handle))


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def validate_box(specimen_id, values):
    box = np.asarray(
        values,
        dtype=np.float64,
    )

    if box.shape != (4,) or not np.isfinite(box).all():
        raise RuntimeError(
            f"Invalid box values: {specimen_id}"
        )

    x0, y0, x1, y1 = box

    if not (
        0 <= x0 < x1 <= 128.01
        and 0 <= y0 < y1 <= 128.01
    ):
        raise RuntimeError(
            f"Out-of-bounds box: {specimen_id}: {box.tolist()}"
        )

    return np.clip(
        box,
        0,
        128,
    ).astype(np.float32)


def load_manual_annotations(ids, labels_by_specimen):
    canonical_ids = set(ids)
    all_boxes = {}
    paths = {}

    for part, (side, expected) in PARTS.items():
        if part == "head":
            path = HEAD_MANUAL
        else:
            folder_side = (
                "obverse"
                if side == "Left"
                else "reverse"
            )

            path = (
                DATASETS
                / folder_side
                / part
                / "annotation_manifest.csv"
            )

        if not path.is_file():
            raise FileNotFoundError(path)

        records = read_csv(path)

        if len(records) != expected:
            raise RuntimeError(
                f"{part}: expected {expected} annotations, "
                f"found {len(records)}"
            )

        boxes = {}

        for row in records:
            sid = row["specimen_id"]

            if sid not in canonical_ids or sid in boxes:
                raise RuntimeError(
                    f"{part}: unknown or duplicated specimen {sid}"
                )

            if row["ruler"] != labels_by_specimen[sid]:
                raise RuntimeError(
                    f"{part}: ruler mismatch for {sid}"
                )

            if part == "head":
                box = validate_box(
                    sid,
                    [
                        float(row[key])
                        for key in ("x0", "y0", "x1", "y1")
                    ],
                )

            else:
                if (
                    row["part"] != part
                    or row["side"] != side
                ):
                    raise RuntimeError(
                        f"{part}: category/side mismatch for {sid}"
                    )

                x, y, w, h = [
                    float(row[key])
                    for key in (
                        "x_128",
                        "y_128",
                        "w_128",
                        "h_128",
                    )
                ]

                box = validate_box(
                    sid,
                    [x, y, x + w, y + h],
                )

            boxes[sid] = box

        all_boxes[part] = boxes
        paths[part] = path

    return all_boxes, paths


def geometry_prior(manual_boxes, train_indices, ids):
    observed = [
        manual_boxes[ids[int(i)]]
        for i in train_indices
        if ids[int(i)] in manual_boxes
    ]

    if len(observed) < 10:
        raise RuntimeError(
            f"Only {len(observed)} manual boxes "
            "in outer training fold"
        )

    arr = np.stack(
        observed
    ).astype(np.float64)

    widths = arr[:, 2] - arr[:, 0]
    heights = arr[:, 3] - arr[:, 1]

    geometry = np.column_stack(
        [
            0.5 * (arr[:, 0] + arr[:, 2]),
            0.5 * (arr[:, 1] + arr[:, 3]),
            widths,
            heights,
        ]
    )

    cx, cy, width, height = np.median(
        geometry,
        axis=0,
    )

    width = float(
        np.clip(width, 4, 128)
    )

    height = float(
        np.clip(height, 4, 128)
    )

    box = np.array(
        [
            cx - width / 2,
            cy - height / 2,
            cx + width / 2,
            cy + height / 2,
        ],
        dtype=np.float32,
    )

    box[[0, 2]] = np.clip(
        box[[0, 2]],
        0,
        128,
    )

    box[[1, 3]] = np.clip(
        box[[1, 3]],
        0,
        128,
    )

    if box[2] <= box[0] or box[3] <= box[1]:
        raise RuntimeError(
            "Invalid training-derived geometric prior"
        )

    return box, len(observed)


def side_aware_roi_embeddings(
    ids,
    mapping,
    side,
    prior,
    model,
    transform,
    device,
    batch_size,
):
    result = np.empty(
        (len(ids), 2048),
        dtype=np.float32,
    )

    with torch.inference_mode():
        for start in range(
            0,
            len(ids),
            batch_size,
        ):
            stop = min(
                start + batch_size,
                len(ids),
            )

            batch = []

            for index in range(start, stop):
                sid = ids[index]

                path = mapping[sid][
                    ("RAW_RGB", side)
                ]

                with Image.open(path) as original:
                    image = original.convert("RGB")

                    crop = v10.region_crop(
                        image,
                        prior,
                        v10.HEAD_CONTEXT,
                    )

                batch.append(
                    transform(crop)
                )

            vectors = model(
                torch.stack(batch).to(device)
            )

            result[start:stop] = (
                vectors.cpu()
                .numpy()
                .astype(np.float32)
            )

    return normalize(
        result,
        norm="l2",
        axis=1,
    ).astype(np.float32)


def summarize_and_write(
    output,
    fold_rows,
    predictions,
    prior_rows,
    executed,
):
    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    fold_df = pd.DataFrame(
        fold_rows
    )

    fold_df.to_csv(
        output / "fold_metrics.csv",
        index=False,
    )

    prediction_df = pd.DataFrame(
        predictions
    )

    prediction_df.to_csv(
        output / "test_predictions.csv",
        index=False,
    )

    pd.DataFrame(prior_rows).to_csv(
        output / "fold_roi_priors.csv",
        index=False,
    )

    metric_cols = [
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "top3_accuracy",
    ]

    summary = fold_df.groupby(
        "profile"
    )[metric_cols].agg(
        ["mean", "std"]
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = (
        summary.reset_index()
        .sort_values(
            "macro_f1_mean",
            ascending=False,
        )
    )

    summary.to_csv(
        output / "summary_metrics.csv",
        index=False,
    )

    reference = fold_df[
        fold_df.profile == "V11A_GLOBAL"
    ].set_index(
        ["seed", "fold"]
    )

    deltas = []

    for profile in PROFILE_PARTS:
        if profile == "V11A_GLOBAL":
            continue

        other = fold_df[
            fold_df.profile == profile
        ].set_index(
            ["seed", "fold"]
        )

        for (seed, fold), baseline in reference.iterrows():
            current = other.loc[
                (seed, fold)
            ]

            row = {
                "profile": profile,
                "seed": int(seed),
                "fold": int(fold),
            }

            for metric in metric_cols:
                row[f"delta_{metric}"] = float(
                    current[metric] - baseline[metric]
                )

            deltas.append(row)

    delta_df = pd.DataFrame(
        deltas
    )

    delta_df.to_csv(
        output / "paired_fold_deltas.csv",
        index=False,
    )

    delta_df.groupby(
        "profile",
        as_index=False,
    ).agg(
        mean_delta_macro_f1=(
            "delta_macro_f1",
            "mean",
        ),
        macro_f1_wins=(
            "delta_macro_f1",
            lambda values: int(
                (values > 0).sum()
            ),
        ),
        macro_f1_losses=(
            "delta_macro_f1",
            lambda values: int(
                (values < 0).sum()
            ),
        ),
        accuracy_mean_delta=(
            "delta_accuracy",
            "mean",
        ),
        top3_mean_delta=(
            "delta_top3_accuracy",
            "mean",
        ),
    ).to_csv(
        output / "paired_summary_vs_global.csv",
        index=False,
    )

    per_class = prediction_df.groupby(
        ["profile", "ruler"],
        as_index=False,
    ).agg(
        appearances=("correct", "size"),
        correct=("correct", "sum"),
    )

    per_class["recall"] = (
        per_class["correct"]
        / per_class["appearances"]
    )

    per_class.to_csv(
        output / "per_class_recall.csv",
        index=False,
    )

    print("\nV11 SUMMARY")

    print(
        summary[
            [
                "profile",
                "accuracy_mean",
                "balanced_accuracy_mean",
                "macro_f1_mean",
                "top3_accuracy_mean",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nPaired Macro-F1 versus global")

    print(
        delta_df.groupby(
            "profile"
        ).delta_macro_f1.agg(
            ["mean", "count"]
        ).to_string(
            float_format=lambda x: f"{x:+.4f}",
        )
    )

    print("Results saved:", output)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--validate-only",
        action="store_true",
    )

    parser.add_argument(
        "--max-folds",
        type=int,
        choices=range(1, 11),
        default=10,
        metavar="1..10",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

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
        _,
        y,
    ) = p0.load_manifest(STUDY)

    if len(ids) != 507 or len(rulers) != 18:
        raise RuntimeError(
            "Expected 507 specimens and 18 rulers"
        )

    manual, sources = load_manual_annotations(
        ids,
        labels_by_specimen,
    )

    print(
        f"Verified {len(ids)} specimens, "
        f"{len(rulers)} rulers; "
        "seven manual-annotation sets:"
    )

    for part, boxes in manual.items():
        print(
            f"  {part:17s}: "
            f"{len(boxes)} manual boxes; "
            f"side={PARTS[part][0]}"
        )

    if args.validate_only:
        print(
            "V11 annotation validation complete; "
            "no models loaded"
        )
        return

    if (
        args.output_dir / "fold_metrics.csv"
    ).exists():
        raise RuntimeError(
            f"Output already contains results: "
            f"{args.output_dir}. "
            "Use a different --output-dir"
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    model, transform = v10.setup_global_model(
        device
    )

    folds = v10.global_baseline(
        ids,
        mapping,
        y,
        model,
        transform,
        device,
        args.batch_size,
    )

    reproduced = np.mean(
        [
            fold["global_metrics"]["macro_f1"]
            for fold in folds
        ]
    )

    if abs(reproduced - EXPECTED_P0_F1) > 0.005:
        raise RuntimeError(
            f"P0 reproduction failed: {reproduced:.4f}"
        )

    output = args.output_dir

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = {
        "experiment": "V11_fixed_seven_part_ablation",
        "dataset_specimens": 507,
        "ruler_classes": 18,
        "seeds": list(SEEDS),
        "folds_requested": args.max_folds,
        "profiles": {
            name: list(parts)
            for name, parts in PROFILE_PARTS.items()
        },
        "roi_extractor": (
            "Frozen ImageNet ResNet50, "
            "raw RGB, 2048-D l2 normalized"
        ),
        "roi_context_factor": v10.HEAD_CONTEXT,
        "roi_prior": (
            "Global median center/width/height "
            "from outer-training manual annotations only"
        ),
        "roi_scores": (
            "Independent balanced LinearSVC per part; "
            "per-image standardized decisions"
        ),
        "global_hybrid_weights": {
            "D": 0.35,
            "T": 0.35,
            "M": 0.30,
        },
        "fusion": {
            "global": FUSION_GLOBAL,
            "mean_of_included_roi_scores": FUSION_ROI,
        },
        "ground_truth_test_annotations_used": False,
        "development_benchmark": True,
        "historical_macro_f1": EXPECTED_P0_F1,
        "source_sha256": {
            name: sha256(path)
            for name, path in sources.items()
        },
    }

    (
        output / "config.json"
    ).write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    fold_rows = []
    predictions = []
    priors = []

    for ordinal, fold_data in enumerate(
        folds[:args.max_folds],
        start=1,
    ):
        seed = fold_data["seed"]
        fold = fold_data["fold"]
        train = fold_data["train"]
        test = fold_data["test"]
        fold_seed = fold_data["fold_seed"]

        start = time.perf_counter()

        print(
            f"\nV11 fold {ordinal}/{args.max_folds}: "
            f"seed={seed}, fold={fold}; "
            f"training={len(train)}, test={len(test)}",
            flush=True,
        )

        part_scores = {}

        for part, (side, _) in PARTS.items():
            prior, n = geometry_prior(
                manual[part],
                train,
                ids,
            )

            priors.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "part": part,
                    "side": side,
                    "manual_training_boxes": n,
                    "x0": float(prior[0]),
                    "y0": float(prior[1]),
                    "x1": float(prior[2]),
                    "y1": float(prior[3]),
                }
            )

            embeddings = side_aware_roi_embeddings(
                ids,
                mapping,
                side,
                prior,
                model,
                transform,
                device,
                args.batch_size,
            )

            svm = p0.fit_svm(
                embeddings,
                y,
                train,
                fold_seed,
            )

            if not np.array_equal(
                svm.classes_,
                np.arange(len(rulers)),
            ):
                raise RuntimeError(
                    f"SVM class mismatch: {part}"
                )

            part_scores[part] = p0.normalized_scores(
                svm,
                embeddings,
                test,
            )

            del embeddings, svm

            print(
                f"  {part:17s}: "
                f"{n} outer-train boxes",
                flush=True,
            )

        global_score = fold_data["scores"]

        for profile, parts in PROFILE_PARTS.items():
            if not parts:
                combined = global_score
            else:
                local_average = np.mean(
                    np.stack(
                        [
                            part_scores[p]
                            for p in parts
                        ],
                        axis=0,
                    ),
                    axis=0,
                )

                combined = (
                    FUSION_GLOBAL * global_score
                    + FUSION_ROI * local_average
                )

            pred, metrics = p0.score_metrics(
                y[test],
                combined,
            )

            fold_rows.append(
                {
                    "profile": profile,
                    "seed": seed,
                    "fold": fold,
                    "train_images": len(train),
                    "test_images": len(test),
                    "num_roi_parts": len(parts),
                    **metrics,
                }
            )

            for j, index in enumerate(test):
                index = int(index)

                predictions.append(
                    {
                        "profile": profile,
                        "seed": seed,
                        "fold": fold,
                        "specimen_id": ids[index],
                        "ruler": rulers[int(y[index])],
                        "predicted_ruler": rulers[
                            int(pred[j])
                        ],
                        "correct": int(
                            pred[j] == y[index]
                        ),
                    }
                )

        current = [
            row
            for row in fold_rows
            if (
                row["seed"] == seed
                and row["fold"] == fold
            )
        ]

        print(
            "  "
            + "; ".join(
                f"{row['profile']}="
                f"{row['macro_f1']:.4f}"
                for row in current
            ),
            flush=True,
        )

        print(
            f"  Fold elapsed: "
            f"{time.perf_counter() - start:.1f}s",
            flush=True,
        )

        summarize_and_write(
            output,
            fold_rows,
            predictions,
            priors,
            args.max_folds,
        )

    print(
        "\nV11 completed:",
        args.max_folds,
        "fold(s)",
    )


if __name__ == "__main__":
    main()
