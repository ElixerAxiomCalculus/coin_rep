
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from torchvision.models import resnet50
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from torchvision.transforms.functional import InterpolationMode
from PIL import Image

import preprocessing_integration as p0
import v10_head_classification as v10
import v11_part_ablation as v11


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent / "Image Processing" / "enhancement_study"
WORK = ROOT / "v12_multiclass"

SEEDS = (11, 23, 37, 53, 71)
BASELINE_REFERENCE = 0.3966
GLOBAL_WEIGHTS = {"D": 0.35, "T": 0.35, "M": 0.30}
LOCAL_WEIGHT = 0.20
SEED = 20261018

PROFILES = {
    "global": (),
    "global_chest": ("chestplate",),
    "global_chest_head": ("chestplate", "head"),
}


def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def write_csv(path, records):
    if not records:
        raise RuntimeError(f"No records for {path}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(records[0]),
        )
        writer.writeheader()
        writer.writerows(records)


def ensure_new_directory(path):
    path = Path(path)

    if path.exists() and any(path.iterdir()):
        raise RuntimeError(
            f"Refusing to overwrite existing results: {path}"
        )

    return path


def initialize_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.set_float32_matmul_precision("high")


def load_dataset():
    (
        ids,
        rulers,
        mapping,
        labels,
        sources,
        y,
    ) = p0.load_manifest(STUDY)

    y = np.asarray(y, dtype=np.int64)

    if (
        len(ids) != 507
        or len(rulers) != 18
        or len(set(ids)) != 507
    ):
        raise RuntimeError(
            "Expected 507 distinct specimens and 18 rulers"
        )

    manual, annotation_files = (
        v11.load_manual_annotations(
            ids,
            labels,
        )
    )

    for part, expected in (
        ("head", 160),
        ("chestplate", 100),
    ):
        if len(manual[part]) != expected:
            raise RuntimeError(
                f"{part}: wrong number of annotations"
            )

    return (
        ids,
        rulers,
        mapping,
        labels,
        sources,
        y,
        manual,
        annotation_files,
    )


def verify_classes(classifier, rulers, name):
    expected = np.arange(len(rulers))

    if not np.array_equal(
        np.asarray(classifier.classes_),
        expected,
    ):
        raise RuntimeError(
            f"{name}: classifier class ordering mismatch"
        )


def vector_scores(
    classifier,
    features,
    indices,
    rulers,
    name,
):
    verify_classes(
        classifier,
        rulers,
        name,
    )

    result = np.asarray(
        p0.normalized_scores(
            classifier,
            features,
            indices,
        ),
        dtype=np.float64,
    )

    expected_shape = (
        len(indices),
        len(rulers),
    )

    if (
        result.shape != expected_shape
        or not np.isfinite(result).all()
    ):
        raise RuntimeError(
            f"{name}: invalid normalized scores "
            f"{result.shape}"
        )

    return result


def global_arrays(
    ids,
    mapping,
    model,
    transform,
    device,
    batch_size,
):
    print(
        "Extracting P0 global features from RAW_RGB ...",
        flush=True,
    )

    deep = p0.deep_features(
        ids,
        mapping,
        "RAW_RGB",
        model,
        transform,
        device,
        batch_size,
    )

    texture = p0.texture_features(
        ids,
        mapping,
        "RAW_RGB",
    )

    sift = p0.sift_features(
        ids,
        mapping,
        "RAW_RGB",
    )

    if (
        len(deep) != len(ids)
        or len(texture) != len(ids)
    ):
        raise RuntimeError(
            "Global feature/specimen mismatch"
        )

    print(
        f"Deep={np.shape(deep)}, "
        f"texture={np.shape(texture)}, "
        f"SIFT coins={len(sift['Left'])}"
    )

    return deep, texture, sift


def fit_global_models(
    deep,
    texture,
    sift,
    y,
    indices,
    rulers,
    fold_seed,
):
    vocab, descriptor_count = (
        p0.fit_vocabulary(
            sift,
            indices,
            fold_seed,
        )
    )

    motif = p0.motif_features(
        sift,
        vocab,
    )

    arrays = {
        "D": deep,
        "T": texture,
        "M": motif,
    }

    models = {}

    for part, matrix in arrays.items():
        models[part] = p0.fit_svm(
            matrix,
            y,
            indices,
            fold_seed,
        )

        verify_classes(
            models[part],
            rulers,
            part,
        )

    return (
        models,
        vocab,
        descriptor_count,
        arrays,
    )


def fused_global_scores(
    global_models,
    arrays,
    indices,
    rulers,
):
    return sum(
        GLOBAL_WEIGHTS[name]
        * vector_scores(
            global_models[name],
            arrays[name],
            indices,
            rulers,
            name,
        )
        for name in ("D", "T", "M")
    )


def local_part(
    ids,
    mapping,
    manual,
    part,
    indices,
    model,
    transform,
    device,
    batch_size,
):
    prior, manual_count = (
        v11.geometry_prior(
            manual[part],
            indices,
            ids,
        )
    )

    side = v11.PARTS[part][0]

    features = (
        v11.side_aware_roi_embeddings(
            ids,
            mapping,
            side,
            prior,
            model,
            transform,
            device,
            batch_size,
        )
    )

    if features.shape != (len(ids), 2048):
        raise RuntimeError(
            f"{part}: invalid ROI embedding "
            f"shape {features.shape}"
        )

    return prior, manual_count, features


def combine_scores(
    global_score,
    roi_scores,
    profile,
):
    parts = PROFILES[profile]

    if not parts:
        return global_score

    local_mean = np.mean(
        np.stack(
            [
                roi_scores[part]
                for part in parts
            ]
        ),
        axis=0,
    )

    return (
        (1.0 - LOCAL_WEIGHT) * global_score
        + LOCAL_WEIGHT * local_mean
    )


def evaluate(args):
    output = ensure_new_directory(
        args.output_dir
        or (WORK / "evaluation_v1")
    )

    (
        ids,
        rulers,
        mapping,
        _,
        _,
        y,
        manual,
        annotation_files,
    ) = load_dataset()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model, transform = (
        v10.setup_global_model(device)
    )

    print(
        f"V12 evaluation: {len(ids)} specimens, "
        f"{len(rulers)} classes, device={device}"
    )

    deep, texture, sift = global_arrays(
        ids,
        mapping,
        model,
        transform,
        device,
        args.batch_size,
    )

    rows = []
    predictions = []
    priors = []
    fold_counter = 0

    for seed in SEEDS:
        splitter = StratifiedKFold(
            n_splits=2,
            shuffle=True,
            random_state=seed,
        )

        for fold, (
            train,
            test,
        ) in enumerate(
            splitter.split(
                np.zeros(len(y)),
                y,
            ),
            1,
        ):
            fold_counter += 1

            if fold_counter > args.max_folds:
                break

            fold_seed = (
                seed * 100 + fold
            )

            print(
                f"\nFold "
                f"{fold_counter}/{args.max_folds}: "
                f"seed={seed}, half={fold}, "
                f"train={len(train)}, "
                f"test={len(test)}",
                flush=True,
            )

            (
                global_models,
                vocab,
                descriptor_count,
                arrays,
            ) = fit_global_models(
                deep,
                texture,
                sift,
                y,
                train,
                rulers,
                fold_seed,
            )

            global_score = (
                fused_global_scores(
                    global_models,
                    arrays,
                    test,
                    rulers,
                )
            )

            print(
                "  SIFT vocabulary trained; "
                f"descriptors={descriptor_count}"
            )

            del vocab, global_models, arrays

            roi_scores = {}

            for part in (
                "chestplate",
                "head",
            ):
                (
                    prior,
                    n_manual,
                    features,
                ) = local_part(
                    ids,
                    mapping,
                    manual,
                    part,
                    train,
                    model,
                    transform,
                    device,
                    args.batch_size,
                )

                classifier = p0.fit_svm(
                    features,
                    y,
                    train,
                    fold_seed,
                )

                roi_scores[part] = (
                    vector_scores(
                        classifier,
                        features,
                        test,
                        rulers,
                        part,
                    )
                )

                priors.append(
                    {
                        "seed": seed,
                        "fold": fold,
                        "part": part,
                        "side": v11.PARTS[part][0],
                        "training_manual_boxes": (
                            n_manual
                        ),
                        "x0": float(prior[0]),
                        "y0": float(prior[1]),
                        "x1": float(prior[2]),
                        "y1": float(prior[3]),
                    }
                )

                del features, classifier

                print(
                    f"  {part}: prior fitted "
                    f"from {n_manual} "
                    f"training annotations",
                    flush=True,
                )

            for profile in PROFILES:
                scores = combine_scores(
                    global_score,
                    roi_scores,
                    profile,
                )

                predicted, metrics = (
                    p0.score_metrics(
                        y[test],
                        scores,
                    )
                )

                rows.append(
                    {
                        "profile": profile,
                        "seed": seed,
                        "fold": fold,
                        "train_images": len(train),
                        "test_images": len(test),
                        **metrics,
                    }
                )

                top3_indices = (
                    np.argsort(
                        -scores,
                        axis=1,
                    )[:, :3]
                )

                for j, i in enumerate(test):
                    i = int(i)

                    predictions.append(
                        {
                            "profile": profile,
                            "seed": seed,
                            "fold": fold,
                            "specimen_id": ids[i],
                            "ruler": rulers[
                                int(y[i])
                            ],
                            "predicted_ruler": rulers[
                                int(predicted[j])
                            ],
                            "correct": int(
                                predicted[j] == y[i]
                            ),
                            "top3_rulers": (
                                " | ".join(
                                    rulers[int(k)]
                                    for k in top3_indices[j]
                                )
                            ),
                            "top3_correct": int(
                                y[i] in top3_indices[j]
                            ),
                        }
                    )

                print(
                    f"  {profile:20s}: "
                    f"Macro-F1="
                    f"{metrics['macro_f1']:.4f}, "
                    f"Top3="
                    f"{metrics['top3_accuracy']:.4f}"
                )

            write_csv(
                output / "fold_metrics.csv",
                rows,
            )

            write_csv(
                output / "predictions.csv",
                predictions,
            )

            write_csv(
                output / "roi_priors.csv",
                priors,
            )

        if fold_counter >= args.max_folds:
            break

    frame = pd.DataFrame(rows)

    summary = frame.groupby("profile")[
        [
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "top3_accuracy",
        ]
    ].agg(
        ["mean", "std"]
    )

    summary.columns = [
        f"{name}_{stat}"
        for name, stat in summary.columns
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

    baseline = (
        frame[
            frame.profile == "global"
        ].set_index(
            ["seed", "fold"]
        )
    )

    delta_rows = []

    for profile in (
        "global_chest",
        "global_chest_head",
    ):
        alternatives = (
            frame[
                frame.profile == profile
            ].set_index(
                ["seed", "fold"]
            )
        )

        for key in baseline.index:
            other = alternatives.loc[key]
            base = baseline.loc[key]

            delta_rows.append(
                {
                    "profile": profile,
                    "seed": int(key[0]),
                    "fold": int(key[1]),
                    "delta_macro_f1": float(
                        other.macro_f1
                        - base.macro_f1
                    ),
                    "delta_accuracy": float(
                        other.accuracy
                        - base.accuracy
                    ),
                    "delta_top3_accuracy": float(
                        other.top3_accuracy
                        - base.top3_accuracy
                    ),
                }
            )

    write_csv(
        output / "paired_deltas.csv",
        delta_rows,
    )

    class_frame = pd.DataFrame(
        predictions
    )

    per_class = class_frame.groupby(
        [
            "profile",
            "ruler",
        ],
        as_index=False,
    ).agg(
        appearances=(
            "correct",
            "size",
        ),
        correct=(
            "correct",
            "sum",
        ),
    )

    per_class["recall"] = (
        per_class.correct
        / per_class.appearances
    )

    per_class.to_csv(
        output / "per_class_recall.csv",
        index=False,
    )

    write_json(
        output / "config.json",
        {
            "experiment": (
                "V12 prespecified three-profile "
                "development comparison"
            ),
            "profiles": {
                name: list(parts)
                for name, parts in PROFILES.items()
            },
            "global_weights": GLOBAL_WEIGHTS,
            "global_fraction": (
                1.0 - LOCAL_WEIGHT
            ),
            "shared_local_fraction": (
                LOCAL_WEIGHT
            ),
            "part_geometry": (
                "Median manual boxes in "
                "outer train fold only"
            ),
            "input_variant": (
                "RAW_RGB, 128x128, both sides"
            ),
            "roi_context_factor": (
                v10.HEAD_CONTEXT
            ),
            "seeds": list(SEEDS),
            "outer_folds_completed": (
                len(baseline)
            ),
            "selection_warning": (
                "Prior chestplate choice selected "
                "on the same reused development data. "
                "Not an independent test."
            ),
            "annotation_sha256": {
                part: sha256(
                    annotation_files[part]
                )
                for part in (
                    "chestplate",
                    "head",
                )
            },
        },
    )

    print(
        "\nV12 FINAL EVALUATION SUMMARY"
    )

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    print(
        "\nPaired changes versus global"
    )

    for profile in (
        "global_chest",
        "global_chest_head",
    ):
        differences = [
            row["delta_macro_f1"]
            for row in delta_rows
            if row["profile"] == profile
        ]

        print(
            f"  {profile}: "
            f"mean delta="
            f"{np.mean(differences):+.4f}, "
            f"improved="
            f"{sum(v > 0 for v in differences)}"
            f"/{len(differences)}"
        )

    if args.max_folds == 10:
        reproduced = float(
            summary.loc[
                summary.profile == "global",
                "macro_f1_mean",
            ].iloc[0]
        )

        if abs(
            reproduced - BASELINE_REFERENCE
        ) > 0.005:
            raise RuntimeError(
                "Global baseline mismatch: "
                f"{reproduced:.4f} "
                "vs 0.3966"
            )

    print("Saved:", output)


def fit(args):
    profile = args.profile

    output = ensure_new_directory(
        args.output_dir
        or (
            WORK
            / f"model_{profile}_v1"
        )
    )

    (
        ids,
        rulers,
        mapping,
        _,
        _,
        y,
        manual,
        annotation_files,
    ) = load_dataset()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model, transform = (
        v10.setup_global_model(device)
    )

    indices = np.arange(
        len(ids),
        dtype=np.int64,
    )

    print(
        f"Training FINAL {profile} model "
        f"from all 507 specimens on {device} ..."
    )

    deep, texture, sift = global_arrays(
        ids,
        mapping,
        model,
        transform,
        device,
        args.batch_size,
    )

    (
        global_models,
        vocab,
        descriptor_count,
        arrays,
    ) = fit_global_models(
        deep,
        texture,
        sift,
        y,
        indices,
        rulers,
        SEED,
    )

    print(
        "  Global models fitted, "
        f"vocabulary descriptors="
        f"{descriptor_count}"
    )

    roi_models = {}
    roi_priors = {}
    roi_counts = {}

    for part in PROFILES[profile]:
        (
            prior,
            count,
            features,
        ) = local_part(
            ids,
            mapping,
            manual,
            part,
            indices,
            model,
            transform,
            device,
            args.batch_size,
        )

        roi_models[part] = p0.fit_svm(
            features,
            y,
            indices,
            SEED,
        )

        verify_classes(
            roi_models[part],
            rulers,
            part,
        )

        roi_priors[part] = prior
        roi_counts[part] = count

        print(
            f"  ROI {part}: {count} manual "
            "boxes used for fixed "
            "geometric prior"
        )

        del features

    bundle = {
        "schema_version": 1,
        "profile": profile,
        "rulers": list(rulers),
        "global_weights": GLOBAL_WEIGHTS,
        "local_weight": LOCAL_WEIGHT,
        "vocabulary": vocab,
        "global_models": global_models,
        "roi_models": roi_models,
        "roi_priors": roi_priors,
        "roi_sides": {
            part: v11.PARTS[part][0]
            for part in PROFILES[profile]
        },
        "expected_side_size": [
            128,
            128,
        ],
        "trained_specimen_count": len(ids),
        "trained_specimen_ids": list(ids),
    }

    if not output.exists():
        output.mkdir(
            parents=True,
            exist_ok=False,
        )

    joblib.dump(
        bundle,
        output / "multiclass_model.joblib",
        compress=3,
    )

    torch.save(
        model.cpu().state_dict(),
        output / "resnet50_backbone.pt",
    )

    write_json(
        output / "model_card.json",
        {
            "model": (
                "Gupta 18-class P0 global hybrid "
                "+ optional fixed part ROIs"
            ),
            "profile": profile,
            "ruler_classes": list(rulers),
            "trained_specimens": len(ids),
            "roi_manual_training_counts": (
                roi_counts
            ),
            "roi_priors_xyxy_128": {
                part: [
                    float(value)
                    for value in box
                ]
                for part, box in roi_priors.items()
            },
            "input": (
                "Canonical V2 RAW_RGB "
                "Left and Right 128x128 images; "
                "not arbitrary unprocessed "
                "coin photos"
            ),
            "torchvision_backbone": (
                "ResNet50 ImageNet1K V2, "
                "fc=Identity, saved state "
                "in resnet50_backbone.pt"
            ),
            "score_semantics": (
                "Relative uncalibrated "
                "class scores, not probabilities"
            ),
            "global_weights": (
                GLOBAL_WEIGHTS
            ),
            "local_weight": (
                LOCAL_WEIGHT
            ),
            "roi_context_factor": (
                v10.HEAD_CONTEXT
            ),
            "training_data": (
                "All 507 specimens, "
                "all 18 ruler labels"
            ),
            "generalization_metrics": (
                "Use separate evaluation_v1; "
                "in-sample training is "
                "not a held-out test"
            ),
            "source_script_sha256": {
                "p0": sha256(
                    Path(p0.__file__)
                ),
                "v10": sha256(
                    Path(v10.__file__)
                ),
                "v11": sha256(
                    Path(v11.__file__)
                ),
            },
            "annotations_sha256": {
                part: sha256(
                    annotation_files[part]
                )
                for part in PROFILES[profile]
            },
            "variant_manifest_sha256": sha256(
                STUDY / "variant_manifest.csv"
            ),
        },
    )

    print(
        "\nFinal model saved:",
        output,
    )

    print(
        "  multiclass_model.joblib"
    )
    print(
        "  resnet50_backbone.pt"
    )
    print(
        "  model_card.json"
    )

    print(
        "This model is fitted on all 507 "
        "coins and is ready for inference."
    )


def transform_for_saved_resnet():
    return Compose(
        [
            Resize(
                (224, 224),
                interpolation=(
                    InterpolationMode.BILINEAR
                ),
                antialias=True,
            ),
            ToTensor(),
            Normalize(
                mean=(
                    0.485,
                    0.456,
                    0.406,
                ),
                std=(
                    0.229,
                    0.224,
                    0.225,
                ),
            ),
        ]
    )


def predict(args):
    model_dir = Path(
        args.model_dir
    )

    bundle_path = (
        model_dir
        / "multiclass_model.joblib"
    )

    backbone_path = (
        model_dir
        / "resnet50_backbone.pt"
    )

    if (
        not bundle_path.is_file()
        or not backbone_path.is_file()
    ):
        raise FileNotFoundError(
            "Model bundle or saved ResNet50 "
            "state missing"
        )

    # Load only artifacts generated by a
    # trusted local training run.
    bundle = joblib.load(
        bundle_path
    )

    if bundle["schema_version"] != 1:
        raise RuntimeError(
            "Unsupported model bundle schema"
        )

    rulers = bundle["rulers"]

    if len(rulers) != 18:
        raise RuntimeError(
            "Expected 18 ruler classes in model"
        )

    if args.specimen_id:
        (
            ids,
            _,
            mapping,
            _,
            _,
            _,
            _,
            _,
        ) = load_dataset()

        if args.specimen_id not in mapping:
            raise RuntimeError(
                f"Unknown specimen: "
                f"{args.specimen_id}"
            )

        sid = args.specimen_id

        example_mapping = {
            sid: mapping[sid]
        }

    else:
        if not args.left or not args.right:
            raise RuntimeError(
                "Provide --left and --right, "
                "or --specimen-id"
            )

        sid = "INFERENCE_COIN"

        example_mapping = {
            sid: {
                ("RAW_RGB", "Left"): (
                    Path(args.left).resolve()
                ),
                ("RAW_RGB", "Right"): (
                    Path(args.right).resolve()
                ),
            }
        }

    for side in (
        "Left",
        "Right",
    ):
        path = Path(
            example_mapping[sid][
                ("RAW_RGB", side)
            ]
        )

        if not path.is_file():
            raise FileNotFoundError(path)

        with Image.open(path) as image:
            if image.size != (128, 128):
                raise RuntimeError(
                    f"{side}: expected canonical "
                    "RAW_RGB 128x128 image; "
                    f"got {image.size}. "
                    "Preprocess with V2 first."
                )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = resnet50(
        weights=None
    )

    model.fc = nn.Identity()

    state = torch.load(
        backbone_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        state,
        strict=True,
    )

    model = model.eval().to(device)

    transform = (
        transform_for_saved_resnet()
    )

    sample_ids = [sid]

    sample_indices = np.array(
        [0],
        dtype=np.int64,
    )

    deep, texture, sift = global_arrays(
        sample_ids,
        example_mapping,
        model,
        transform,
        device,
        args.batch_size,
    )

    motif = p0.motif_features(
        sift,
        bundle["vocabulary"],
    )

    arrays = {
        "D": deep,
        "T": texture,
        "M": motif,
    }

    global_score = (
        fused_global_scores(
            bundle["global_models"],
            arrays,
            sample_indices,
            rulers,
        )
    )

    roi_scores = {}

    for part, classifier in (
        bundle["roi_models"].items()
    ):
        features = (
            v11.side_aware_roi_embeddings(
                sample_ids,
                example_mapping,
                bundle["roi_sides"][part],
                np.asarray(
                    bundle["roi_priors"][part],
                    dtype=np.float32,
                ),
                model,
                transform,
                device,
                args.batch_size,
            )
        )

        roi_scores[part] = (
            vector_scores(
                classifier,
                features,
                sample_indices,
                rulers,
                part,
            )
        )

    fused = combine_scores(
        global_score,
        roi_scores,
        bundle["profile"],
    )[0]

    order = np.argsort(
        -fused
    )

    top = [
        {
            "rank": int(rank),
            "ruler": rulers[int(index)],
            "relative_score": float(
                fused[index]
            ),
        }
        for rank, index in enumerate(
            order[:args.top_k],
            1,
        )
    ]

    result = {
        "specimen_id": sid,
        "model_profile": (
            bundle["profile"]
        ),
        "predicted_ruler": (
            top[0]["ruler"]
        ),
        "top_candidates": top,
        "score_warning": (
            "Scores are uncalibrated "
            "and are NOT probabilities"
        ),
        "input_preprocessing": (
            "Canonical V2 RAW_RGB, "
            "two sides, 128x128"
        ),
    }

    print(
        "\nV12 18-CLASS RULER PREDICTION"
    )

    print(
        "Predicted ruler: "
        f"{result['predicted_ruler']}"
    )

    for row in top:
        print(
            f"  {row['rank']:2d}. "
            f"{row['ruler']:32s} "
            f"score="
            f"{row['relative_score']:+.4f}"
        )

    print(
        "Scores are relative, uncalibrated "
        "classifier margins (not probabilities)."
    )

    if args.output_json:
        write_json(
            args.output_json,
            result,
        )

        print(
            "Saved prediction:",
            args.output_json,
        )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Gupta V12 multiclass classification"
        )
    )

    subs = parser.add_subparsers(
        dest="command",
        required=True,
    )

    subs.add_parser(
        "validate",
        help="Verify input files and labels",
    )

    evaluate_parser = subs.add_parser(
        "evaluate",
        help="Grouped 5x2 development evaluation",
    )

    evaluate_parser.add_argument(
        "--max-folds",
        type=int,
        default=10,
        choices=range(1, 11),
    )

    evaluate_parser.add_argument(
        "--output-dir",
        type=Path,
    )

    evaluate_parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    fit_parser = subs.add_parser(
        "fit",
        help=(
            "Fit final 18-class model "
            "on all 507 specimens"
        ),
    )

    fit_parser.add_argument(
        "--profile",
        choices=tuple(PROFILES),
        default="global_chest",
    )

    fit_parser.add_argument(
        "--output-dir",
        type=Path,
    )

    fit_parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    predict_parser = subs.add_parser(
        "predict",
        help=(
            "Predict ruler using saved fitted model"
        ),
    )

    predict_parser.add_argument(
        "--model-dir",
        type=Path,
        default=(
            WORK
            / "model_global_chest_v1"
        ),
    )

    source_group = (
        predict_parser.add_mutually_exclusive_group(
            required=True,
        )
    )

    source_group.add_argument(
        "--specimen-id"
    )

    source_group.add_argument(
        "--left",
        type=Path,
    )

    predict_parser.add_argument(
        "--right",
        type=Path,
    )

    predict_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    predict_parser.add_argument(
        "--output-json",
        type=Path,
    )

    predict_parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    args = parser.parse_args()

    initialize_seed()

    if args.command == "validate":
        (
            ids,
            rulers,
            _,
            labels,
            _,
            y,
            manual,
            _,
        ) = load_dataset()

        print(
            f"Validated {len(ids)} "
            "distinct specimens and "
            f"{len(rulers)} ruler classes"
        )

        print(
            "Class frequencies:",
            dict(
                sorted(
                    Counter(
                        labels[sid]
                        for sid in ids
                    ).items()
                )
            ),
        )

        print(
            "Head annotations: "
            f"{len(manual['head'])}; "
            "chestplate: "
            f"{len(manual['chestplate'])}"
        )

        print(
            "V12 validation passed; "
            "no model weights loaded"
        )

    elif args.command == "evaluate":
        evaluate(args)

    elif args.command == "fit":
        fit(args)

    elif args.command == "predict":
        if (
            args.top_k < 1
            or args.top_k > 18
        ):
            parser.error(
                "--top-k must be between 1 and 18"
            )

        predict(args)


if __name__ == "__main__":
    main()
