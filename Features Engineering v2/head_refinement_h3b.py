
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import head_detector_v2 as h2


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "head" / "h3b_refinement"
PRIOR_H3_CSV = ROOT / "head" / "h3_refinement" / "per_image_metrics.csv"

SEED = 0
META_FOLDS = 4
SELECTION_FOLDS = 4

THRESHOLDS = (0.50, 0.65)
ALPHAS = (1.0, 10.0, 50.0, 150.0)
STRENGTHS = (0.0, 0.50, 0.75, 1.0)


def write_csv(path, rows):
    if not rows:
        return

    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def iou(box, ground_truth):
    if box is None:
        return 0.0

    box = np.asarray(box, dtype=np.float64)
    gt = np.asarray(ground_truth, dtype=np.float64)

    left = max(float(box[0]), float(gt[0]))
    top = max(float(box[1]), float(gt[1]))
    right = min(float(box[2]), float(gt[2]))
    bottom = min(float(box[3]), float(gt[3]))

    intersection = max(right - left, 0.0) * max(bottom - top, 0.0)

    area_b = (
        max(box[2] - box[0], 0.0)
        * max(box[3] - box[1], 0.0)
    )

    area_g = (
        max(gt[2] - gt[0], 0.0)
        * max(gt[3] - gt[1], 0.0)
    )

    return float(
        intersection / max(area_b + area_g - intersection, 1e-9)
    )


def center_error(box, ground_truth, size):
    if box is None:
        return float("nan")

    box = np.asarray(box, dtype=np.float64)
    gt = np.asarray(ground_truth, dtype=np.float64)

    center_a = (box[:2] + box[2:]) / 2.0
    center_b = (gt[:2] + gt[2:]) / 2.0

    return float(
        np.linalg.norm(center_a - center_b) / np.hypot(*size)
    )


def proposal_overlaps(boxes, selected):
    boxes = np.asarray(boxes, dtype=np.float64)
    selected = np.asarray(selected, dtype=np.float64)

    if len(boxes) == 0:
        return np.empty(0, dtype=np.float64)

    upper_left = np.maximum(boxes[:, :2], selected[:2])
    lower_right = np.minimum(boxes[:, 2:], selected[2:])

    intersection = np.prod(
        np.maximum(lower_right - upper_left, 0),
        axis=1,
    )

    areas = np.prod(
        np.maximum(boxes[:, 2:] - boxes[:, :2], 0),
        axis=1,
    )

    area_selected = np.prod(
        np.maximum(selected[2:] - selected[:2], 0)
    )

    return intersection / np.maximum(
        areas + area_selected - intersection,
        1e-9,
    )


def correction_target(box, gt, size):
    width, height = size

    box = np.asarray(box, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)

    pcx, pcy = (box[:2] + box[2:]) / 2.0
    gcx, gcy = (gt[:2] + gt[2:]) / 2.0

    pw, ph = np.maximum(box[2:] - box[:2], 1e-6)
    gw, gh = np.maximum(gt[2:] - gt[:2], 1e-6)

    return np.array(
        [
            (gcx - pcx) / width,
            (gcy - pcy) / height,
            np.log(gw / pw),
            np.log(gh / ph),
        ],
        dtype=np.float64,
    )


def apply_correction(box, predicted, size, strength):
    if box is None:
        return None

    width, height = size

    box = np.asarray(box, dtype=np.float64)
    residual = np.asarray(predicted, dtype=np.float64).copy()

    residual[:2] = np.clip(
        residual[:2],
        -0.04,
        0.04,
    )

    residual[2:] = np.clip(
        residual[2:],
        -0.25,
        0.25,
    )

    residual *= float(strength)

    center = (box[:2] + box[2:]) / 2.0

    center += residual[:2] * np.array(
        [width, height],
        dtype=np.float64,
    )

    dimensions = (
        (box[2:] - box[:2])
        * np.exp(residual[2:])
    )

    result = np.r_[
        center - dimensions / 2.0,
        center + dimensions / 2.0,
    ]

    result[[0, 2]] = np.clip(
        result[[0, 2]],
        0,
        width,
    )

    result[[1, 3]] = np.clip(
        result[[1, 3]],
        0,
        height,
    )

    if np.any(result[2:] - result[:2] < 3):
        return box.astype(np.float32)

    return result.astype(np.float32)


def h2_selection_features(h1, data, classifier, prior, box, score):
    box = np.asarray(box, dtype=np.float32)

    geometry = h1.geometry_features(
        box[None],
        data["size"],
    )[0]

    median, scale = prior

    deviations = (
        (geometry - median)
        / np.maximum(scale, 1e-6)
    )

    candidate_boxes = (
        data["boxes"].numpy().astype(np.float32)
    )

    probabilities = h1.proposal_probabilities(
        classifier,
        data,
    )

    overlaps = proposal_overlaps(
        candidate_boxes,
        box,
    )

    near = overlaps >= 0.35
    strongly_near = overlaps >= 0.60
    strong = probabilities >= 0.50

    nearby_probabilities = probabilities[near]

    if len(nearby_probabilities):
        mean_near = float(
            np.mean(nearby_probabilities)
        )

        max_near = float(
            np.max(nearby_probabilities)
        )
    else:
        mean_near = 0.0
        max_near = 0.0

    if np.any(near):
        nearby_geometry = h1.geometry_features(
            candidate_boxes[near],
            data["size"],
        )

        weights = np.maximum(
            probabilities[near],
            0.01,
        )

        weighted_mean = np.average(
            nearby_geometry,
            axis=0,
            weights=weights,
        )

        neighbor_deviations = (
            weighted_mean - geometry
        )
    else:
        neighbor_deviations = np.zeros(
            4,
            dtype=np.float64,
        )

    features = np.r_[
        geometry,
        deviations,
        float(score),
        np.log(
            max(
                float(
                    geometry[2]
                    / max(geometry[3], 1e-6)
                ),
                1e-6,
            )
        ),
        np.log(
            max(
                float(
                    geometry[2] * geometry[3]
                ),
                1e-6,
            )
        ),
        np.log1p(int(np.sum(near))),
        np.log1p(int(np.sum(strongly_near))),
        np.log1p(int(np.sum(near & strong))),
        mean_near,
        max_near,
        float(np.max(overlaps)) if len(overlaps) else 0.0,
        neighbor_deviations,
    ]

    if (
        len(features) != 21
        or not np.isfinite(features).all()
    ):
        raise ValueError(
            f"Invalid H3-B feature vector: "
            f"{len(features)} elements"
        )

    return features.astype(np.float64)


def extract_h2_prediction(h1, extractor, classifier, prior, item):
    data = extractor.extract(item.path)

    box, score, considered, total = (
        h1.select_single_head(
            classifier,
            data,
            prior,
        )
    )

    if box is None:
        return (
            data,
            None,
            None,
            float(score),
            int(considered),
            int(total),
        )

    features = h2_selection_features(
        h1,
        data,
        classifier,
        prior,
        box,
        score,
    )

    return (
        data,
        box,
        features,
        float(score),
        int(considered),
        int(total),
    )


def fit_regressor(X, Y, alpha):
    model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=float(alpha)),
    )

    model.fit(X, Y)
    return model


def crossfit_h2(h1, extractor, training):
    cv = KFold(
        n_splits=META_FOLDS,
        shuffle=True,
        random_state=23,
    )

    samples = []

    for fold, (fit_idx, eval_idx) in enumerate(
        cv.split(training),
        1,
    ):
        fit_items = [
            training[int(i)]
            for i in fit_idx
        ]

        eval_items = [
            training[int(i)]
            for i in eval_idx
        ]

        print(
            f"\nCross-fit {fold}/{META_FOLDS}: "
            f"train={len(fit_items)}, "
            f"OOF={len(eval_items)}"
        )

        classifier, prior = h1.fit_head_classifier(
            fit_items,
            extractor,
        )

        for item in eval_items:
            (
                data,
                box,
                features,
                score,
                considered,
                total,
            ) = extract_h2_prediction(
                h1,
                extractor,
                classifier,
                prior,
                item,
            )

            if box is None:
                print(
                    f"  No H2 box: {item.path.name}"
                )
                continue

            sample = {
                "path": item.path,
                "features": features,
                "box": box,
                "gt": item.ground_truth.copy(),
                "size": tuple(data["size"]),
                "target": correction_target(
                    box,
                    item.ground_truth,
                    data["size"],
                ),
                "h2_iou": iou(
                    box,
                    item.ground_truth,
                ),
                "score": score,
                "candidate_count": considered,
            }

            samples.append(sample)

    if len(samples) < 50:
        raise RuntimeError(
            f"Only {len(samples)} H2-selected OOF boxes; "
            "insufficient for H3-B"
        )

    if len(
        set(sample["path"] for sample in samples)
    ) != len(samples):
        raise RuntimeError(
            "OOF sample duplication detected"
        )

    return samples


def train_only_parameter_selection(samples):
    X = np.stack(
        [sample["features"] for sample in samples]
    )

    Y = np.stack(
        [sample["target"] for sample in samples]
    )

    cv = KFold(
        n_splits=SELECTION_FOLDS,
        shuffle=True,
        random_state=71,
    )

    results = []

    for alpha in ALPHAS:
        for strength in STRENGTHS:
            observed = []

            for fit_idx, eval_idx in cv.split(X):
                if strength == 0:
                    predictions = np.zeros(
                        (len(eval_idx), 4),
                        dtype=np.float64,
                    )
                else:
                    model = fit_regressor(
                        X[fit_idx],
                        Y[fit_idx],
                        alpha,
                    )

                    predictions = model.predict(
                        X[eval_idx]
                    )

                for pos, j in enumerate(eval_idx):
                    sample = samples[int(j)]

                    refined = apply_correction(
                        sample["box"],
                        predictions[pos],
                        sample["size"],
                        strength,
                    )

                    observed.append(
                        iou(
                            refined,
                            sample["gt"],
                        )
                    )

            mean_iou = float(np.mean(observed))

            recall50 = float(
                np.mean(
                    np.asarray(observed) >= 0.50
                )
            )

            recall65 = float(
                np.mean(
                    np.asarray(observed) >= 0.65
                )
            )

            results.append(
                {
                    "alpha": alpha,
                    "strength": strength,
                    "train_only_cv_mean_iou": mean_iou,
                    "train_only_cv_recall_0.50": recall50,
                    "train_only_cv_recall_0.65": recall65,
                }
            )

    results.sort(
        key=lambda r: (
            r["train_only_cv_mean_iou"],
            r["train_only_cv_recall_0.65"],
            -r["strength"],
        ),
        reverse=True,
    )

    best = results[0]

    model = (
        fit_regressor(
            X,
            Y,
            best["alpha"],
        )
        if best["strength"] > 0
        else None
    )

    return model, best, results


def load_h3_reference(test_ids):
    if not PRIOR_H3_CSV.is_file():
        print(
            "H3 reference CSV absent; "
            "comparing H2 with H3-B only."
        )
        return {}

    rows = read_csv(PRIOR_H3_CSV)

    reference = {
        row["specimen_id"]: row
        for row in rows
    }

    if set(reference) != set(test_ids):
        print(
            "H3 CSV has different specimen IDs; "
            "historical H3 metrics excluded."
        )
        return {}

    return reference


def draw_preview(
    image_path,
    gt,
    h2_box,
    h3b_box,
    label,
    path,
):
    with Image.open(image_path) as image:
        source = image.convert("RGB")

    width, height = source.size
    size = 512

    source = source.resize(
        (size, size),
        Image.Resampling.NEAREST,
    )

    canvas = Image.new(
        "RGB",
        (size * 2, size + 56),
        "white",
    )

    draw = ImageDraw.Draw(canvas)

    for panel, box in enumerate(
        (h2_box, h3b_box)
    ):
        ox = panel * size

        canvas.paste(
            source,
            (ox, 56),
        )

        boxes_and_colors = (
            (gt, (20, 190, 50)),
            (
                box,
                (235, 45, 45)
                if panel == 0
                else (5, 145, 220),
            ),
        )

        for current_box, color in boxes_and_colors:
            if current_box is None:
                continue

            x0, y0, x1, y1 = np.asarray(
                current_box,
                dtype=np.float32,
            )

            draw.rectangle(
                (
                    ox + x0 * size / width,
                    56 + y0 * size / height,
                    ox + x1 * size / width,
                    56 + y1 * size / height,
                ),
                outline=color,
                width=3,
            )

    draw.text(
        (8, 8),
        label[:95],
        fill=(0, 0, 0),
    )

    draw.text(
        (8, 30),
        "LEFT: H2 (red) + GT (green)",
        fill=(0, 0, 0),
    )

    draw.text(
        (size + 8, 30),
        "RIGHT: H3-B (blue) + GT (green)",
        fill=(0, 0, 0),
    )

    canvas.save(path, quality=96)


def method_summary(method, rows):
    ious = np.asarray(
        [row["iou"] for row in rows],
        dtype=np.float64,
    )

    errors = np.asarray(
        [row["center_error"] for row in rows],
        dtype=np.float64,
    )

    detections = int(
        sum(row["detected"] for row in rows)
    )

    result = {
        "method": method,
        "test_images": len(rows),
        "detections": detections,
        "mean_iou": float(ious.mean()),
        "median_iou": float(np.median(ious)),
        "mean_center_error": (
            float(np.nanmean(errors))
            if np.isfinite(errors).any()
            else None
        ),
    }

    for threshold in THRESHOLDS:
        tp = int(
            np.sum(ious >= threshold)
        )

        fp = detections - tp
        fn = len(rows) - tp

        key = f"{threshold:.2f}"

        result[f"tp_{key}"] = tp
        result[f"fp_{key}"] = fp
        result[f"fn_{key}"] = fn

        result[f"precision_{key}"] = (
            tp / max(tp + fp, 1)
        )

        result[f"recall_{key}"] = (
            tp / max(tp + fn, 1)
        )

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--validate-only",
        action="store_true",
    )

    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    h1 = h2.load_h1_module()

    records = h2.build_annotated_dataset(
        h1
    )

    shuffled = records.copy()

    random.Random(SEED).shuffle(
        shuffled
    )

    test_count = max(
        2,
        round(0.20 * len(shuffled)),
    )

    test_records = shuffled[:test_count]
    train_records = shuffled[test_count:]

    train_items = h2.make_items(
        train_records,
        h1,
        "H2_CLAHE_GRAY",
    )

    test_items = h2.make_items(
        test_records,
        h1,
        "H2_CLAHE_GRAY",
    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    assert (
        len(train_items) == 80
        and len(test_items) == 20
    )

    print(
        f"H3-B: {len(train_items)} train, "
        f"{len(test_items)} same held-out H2/H3 specimens"
    )

    config = {
        "experiment": (
            "H3B_H2_selection_plus_learned_box_refinement"
        ),
        "image_variant": "CLAHE_GRAY",
        "seed": SEED,
        "training_count": len(train_records),
        "test_count": len(test_records),
        "train_ids": [
            record["specimen_id"]
            for record in train_records
        ],
        "test_ids": [
            record["specimen_id"]
            for record in test_records
        ],
        "crossfit_folds": META_FOLDS,
        "selection_folds": SELECTION_FOLDS,
        "evaluation_status": (
            "Exploratory: the same 20 specimens have "
            "informed H2/H3 method development"
        ),
        "test_ground_truth_training_use": False,
    }

    (
        OUTPUT / "experiment_config.json"
    ).write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    if args.validate_only:
        print(
            "Validation complete: "
            "no OWLv2 model loaded"
        )
        return

    h1.CACHE_DIR = (
        h2.OUTPUT_DIR / "feature_cache"
    )

    extractor = h1.OwlCandidateExtractor()

    samples = crossfit_h2(
        h1,
        extractor,
        train_items,
    )

    model, selection, grid = (
        train_only_parameter_selection(samples)
    )

    write_csv(
        OUTPUT / "training_only_cv_grid.csv",
        grid,
    )

    write_csv(
        OUTPUT / "training_oof_diagnostics.csv",
        [
            {
                "image": sample["path"].name,
                "h2_iou": sample["h2_iou"],
                "h2_score": sample["score"],
                "candidate_count": sample["candidate_count"],
                "target_dx": sample["target"][0],
                "target_dy": sample["target"][1],
                "target_log_width": sample["target"][2],
                "target_log_height": sample["target"][3],
            }
            for sample in samples
        ],
    )

    print(
        "\nTrain-only chosen correction parameters:",
        selection,
    )

    joblib.dump(
        {
            "model": model,
            "selection": selection,
            "feature_version": "H2_selected_box_v1",
            "training_specimen_ids": config["train_ids"],
        },
        OUTPUT / "h3b_refiner.joblib",
    )

    print(
        "\nFitting final H2 selector "
        "on all 80 training specimens ..."
    )

    classifier, prior = h1.fit_head_classifier(
        train_items,
        extractor,
    )

    reference = load_h3_reference(
        config["test_ids"]
    )

    per_image = []

    method_rows = {
        name: []
        for name in (
            "H2_BASELINE",
            "H3B_REFINED",
            "H3_RERANK",
            "H3_REFINED",
        )
    }

    for n, (rec, item) in enumerate(
        zip(test_records, test_items),
        1,
    ):
        (
            data,
            baseline,
            features,
            score,
            considered,
            total,
        ) = extract_h2_prediction(
            h1,
            extractor,
            classifier,
            prior,
            item,
        )

        if baseline is not None and model is not None:
            residual = model.predict(
                features[None]
            )[0]

            refined = apply_correction(
                baseline,
                residual,
                data["size"],
                selection["strength"],
            )
        else:
            refined = baseline

        old_iou = iou(
            baseline,
            item.ground_truth,
        )

        new_iou = iou(
            refined,
            item.ground_truth,
        )

        row = {
            "specimen_id": rec["specimen_id"],
            "ruler": rec["ruler"],
            "image": item.path.name,
            "h2_iou": old_iou,
            "h3b_iou": new_iou,
            "iou_delta": new_iou - old_iou,
            "h2_center_error": center_error(
                baseline,
                item.ground_truth,
                data["size"],
            ),
            "h3b_center_error": center_error(
                refined,
                item.ground_truth,
                data["size"],
            ),
            "h2_score": score,
            "candidate_count": considered,
            "total_proposals": total,
            "h2_detected": int(
                baseline is not None
            ),
            "h3b_detected": int(
                refined is not None
            ),
        }

        for name, box in (
            ("H2_BASELINE", baseline),
            ("H3B_REFINED", refined),
        ):
            method_rows[name].append(
                {
                    "iou": iou(
                        box,
                        item.ground_truth,
                    ),
                    "center_error": center_error(
                        box,
                        item.ground_truth,
                        data["size"],
                    ),
                    "detected": int(
                        box is not None
                    ),
                }
            )

        if reference:
            historic = reference[
                rec["specimen_id"]
            ]

            historic_baseline_iou = float(
                historic["H2_BASELINE_iou"]
            )

            row["h3_h2_baseline_iou"] = (
                historic_baseline_iou
            )

            row["h3_rerank_iou"] = float(
                historic["H3_RERANK_iou"]
            )

            row["h3_refined_iou"] = float(
                historic["H3_REFINED_iou"]
            )

            if abs(
                historic_baseline_iou - old_iou
            ) > 0.005:
                raise RuntimeError(
                    "H2 reproduction mismatch for "
                    f"{rec['specimen_id']}: "
                    f"{old_iou:.4f} vs "
                    f"{historic_baseline_iou:.4f}"
                )

            for name, prefix in (
                ("H3_RERANK", "H3_RERANK"),
                ("H3_REFINED", "H3_REFINED"),
            ):
                method_rows[name].append(
                    {
                        "iou": float(
                            historic[f"{prefix}_iou"]
                        ),
                        "center_error": float(
                            historic[
                                f"{prefix}_center_error"
                            ]
                        ),
                        "detected": int(
                            historic[
                                f"{prefix}_detected"
                            ]
                        ),
                    }
                )

        per_image.append(row)

        draw_preview(
            item.path,
            item.ground_truth,
            baseline,
            refined,
            (
                f"{rec['specimen_id']} | "
                f"H2 IoU={old_iou:.3f} | "
                f"H3-B IoU={new_iou:.3f}"
            ),
            OUTPUT / (
                f"TEST__{rec['specimen_id']}.jpg"
            ),
        )

        print(
            f"TEST {n:02d}/{len(test_items)} "
            f"{rec['specimen_id']}: "
            f"H2={old_iou:.3f}, "
            f"H3-B={new_iou:.3f}"
        )

    summaries = [
        method_summary(
            name,
            method_rows[name],
        )
        for name in (
            "H2_BASELINE",
            "H3_RERANK",
            "H3_REFINED",
            "H3B_REFINED",
        )
        if method_rows[name]
    ]

    write_csv(
        OUTPUT / "per_image_metrics.csv",
        per_image,
    )

    write_csv(
        OUTPUT / "summary_metrics.csv",
        summaries,
    )

    paired = [
        {
            "specimen_id": row["specimen_id"],
            "ruler": row["ruler"],
            "h2_iou": row["h2_iou"],
            "h3b_iou": row["h3b_iou"],
            "delta": row["iou_delta"],
            "h2_pass_065": int(
                row["h2_iou"] >= 0.65
            ),
            "h3b_pass_065": int(
                row["h3b_iou"] >= 0.65
            ),
        }
        for row in per_image
    ]

    write_csv(
        OUTPUT / "paired_h2_h3b.csv",
        paired,
    )

    print(
        "\nH3-B comparison "
        "(same 20 development-test specimens)"
    )

    for row in summaries:
        print(
            f"{row['method']:14s} "
            f"meanIoU={row['mean_iou']:.4f}, "
            f"medianIoU={row['median_iou']:.4f}, "
            f"R@.50={row['recall_0.50']:.3f}, "
            f"R@.65={row['recall_0.65']:.3f}, "
            f"center={row['mean_center_error']:.4f}"
        )

    print(
        f"H3-B improves "
        f"{sum(row['delta'] > 0 for row in paired)}"
        f"/{len(paired)} IoUs"
    )

    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()
