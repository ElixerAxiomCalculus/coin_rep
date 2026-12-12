
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import re
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.ops import box_iou


WORKSPACE = Path(__file__).resolve().parent
EXPERIMENTS = WORKSPACE.parent

LEGACY_CANDIDATES = [
    EXPERIMENTS / "Features Engineering",
    EXPERIMENTS / "Feature Engineering",
]

LEGACY_ROOT = next(
    (
        path
        for path in LEGACY_CANDIDATES
        if (path / "head" / "coin_autolabel.py").is_file()
    ),
    LEGACY_CANDIDATES[0],
)

LEGACY_HEAD = LEGACY_ROOT / "head"
LEGACY_IMAGES = LEGACY_ROOT / "images"

DATA_DIR = EXPERIMENTS / "data"
STUDY_DIR = (
    EXPERIMENTS
    / "Image Processing"
    / "enhancement_study"
)

OUTPUT_DIR = (
    WORKSPACE
    / "head"
    / "h2_comparison"
)

PROFILES = [
    "H1_ORIGINAL_JPG",
    "H2_RAW_RGB",
    "H2_CLAHE_GRAY",
]

VARIANTS = [
    "RAW_RGB",
    "CLAHE_GRAY",
]

SEED = 0
EXPECTED_MANUAL = 100
EXPECTED_SPECIMENS = 507
EXPECTED_SIZE = (128, 128)
UPSCALE_FACTOR = 4

EVALUATION_THRESHOLDS = (0.50, 0.65)


def load_h1_module():
    script = LEGACY_HEAD / "coin_autolabel.py"

    if not script.is_file():
        raise FileNotFoundError(
            f"Original H1 script not found: {script}"
        )

    spec = importlib.util.spec_from_file_location(
        "gupta_original_h1",
        script,
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[spec.name] = module

    spec.loader.exec_module(module)

    module.IMAGE_DIR = LEGACY_IMAGES
    module.COCO_JSON = LEGACY_HEAD / "result.json"
    module.MANIFEST_CSV = LEGACY_HEAD / "manifest.csv"
    module.CACHE_DIR = OUTPUT_DIR / "feature_cache"
    module.SEED = SEED

    return module


def identity_key(value):
    value = str(value).replace("\\", "/").split("/")[-1]
    value = Path(value).stem
    value = value.replace("Â©", "©")
    value = value.replace("Â®", "®")
    value = value.replace("Â ", " ")

    value = unicodedata.normalize(
        "NFKD",
        value,
    ).casefold()

    return "".join(
        character
        for character in value
        if character.isalnum()
        and not unicodedata.combining(character)
    )


def load_variant_manifest():
    path = STUDY_DIR / "variant_manifest.csv"

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        rows = list(csv.DictReader(handle))

    specimens = {}

    for row in rows:
        if row["side"] != "Left":
            continue

        variant = row["variant"]

        if variant not in VARIANTS:
            continue

        specimen_id = row["specimen_id"]

        if specimen_id not in specimens:
            specimens[specimen_id] = {
                "specimen_id": specimen_id,
                "ruler": row["ruler"],
                "source": row["source_relative_path"],
                "views": {},
            }

        specimen = specimens[specimen_id]

        if specimen["ruler"] != row["ruler"]:
            raise RuntimeError(
                f"Conflicting ruler for {specimen_id}"
            )

        if specimen["source"] != row["source_relative_path"]:
            raise RuntimeError(
                f"Conflicting source for {specimen_id}"
            )

        image_path = (
            STUDY_DIR
            / row["output_relative_path"]
        ).resolve()

        if variant in specimen["views"]:
            raise RuntimeError(
                f"Duplicate {variant} for {specimen_id}"
            )

        specimen["views"][variant] = image_path

    if len(specimens) != EXPECTED_SPECIMENS:
        raise RuntimeError(
            f"Expected {EXPECTED_SPECIMENS} specimens, "
            f"found {len(specimens)}"
        )

    for specimen in specimens.values():
        for variant in VARIANTS:
            path = specimen["views"].get(variant)

            if path is None or not path.is_file():
                raise FileNotFoundError(
                    f"Missing {variant}: "
                    f"{specimen['specimen_id']}"
                )

            with Image.open(path) as image:
                if image.size != EXPECTED_SIZE:
                    raise RuntimeError(
                        f"Unexpected size {image.size}: {path}"
                    )

        source_path = DATA_DIR / specimen["source"]

        if not source_path.is_file():
            raise FileNotFoundError(source_path)

    return specimens


def build_source_lookup(specimens):
    alias_lookup = {}
    stem_lookup = {}

    for specimen in specimens.values():
        specimen_id = specimen["specimen_id"]

        source_path = Path(
            specimen["source"].replace("\\", "/")
        )

        source_stem = source_path.stem
        original_parent = source_path.parent.name
        ruler = specimen["ruler"]

        prefixes = {
            original_parent,
            ruler,
        }

        for prefix in prefixes:
            alias = f"{prefix}_Left_{source_stem}"
            key = identity_key(alias)

            alias_lookup.setdefault(key, {})[
                specimen_id
            ] = specimen

        stem_key = identity_key(source_stem)

        stem_lookup.setdefault(stem_key, {})[
            specimen_id
        ] = specimen

    return {
        "aliases": {
            key: list(group.values())
            for key, group in alias_lookup.items()
        },
        "stems": {
            key: list(group.values())
            for key, group in stem_lookup.items()
        },
    }



def reconstruct_original_crop(source_path):
    with Image.open(source_path) as image:
        rgb = np.asarray(
            image.convert("RGB"),
            dtype=np.uint8,
        )

    if rgb.shape[:2] != (128, 256):
        raise RuntimeError(
            f"Unexpected original image size: {source_path}"
        )

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY,
    )

    _, threshold = cv2.threshold(
        gray,
        240,
        255,
        cv2.THRESH_BINARY_INV,
    )

    contours, _ = cv2.findContours(
        threshold,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    crops = []

    for contour in contours:
        x, y, width, height = cv2.boundingRect(
            contour
        )

        if width > 30 and height > 30:
            crops.append(
                (x, y, width, height)
            )

    if len(crops) != 2:
        raise RuntimeError(
            f"Cannot reproduce old two-contour crop "
            f"for {source_path}: found {len(crops)}"
        )

    crops.sort(
        key=lambda crop: crop[0]
    )

    x, y, width, height = crops[0]

    if (
        x < 0
        or y < 0
        or x >= 128
        or x + width > 256
        or y + height > 128
    ):
        raise RuntimeError(
            f"Invalid original left crop geometry "
            f"for {source_path}: "
            f"x={x}, y={y}, w={width}, h={height}"
        )

    if x + width > 128:
        print(
            f"INFO: Original left contour crosses "
            f"the midpoint by {x + width - 128} pixels: "
            f"{source_path.name}"
        )

    return x, y, width, height



def transfer_annotation(
    annotation,
    specimen,
    h1,
):
    source_path = (
        DATA_DIR
        / specimen["source"]
    )

    crop_x, crop_y, crop_w, crop_h = (
        reconstruct_original_crop(source_path)
    )

    with Image.open(annotation.path) as image:
        old_width, old_height = image.size

    expected_width = crop_w * UPSCALE_FACTOR
    expected_height = crop_h * UPSCALE_FACTOR

    if (
        abs(old_width - expected_width) > 1
        or abs(old_height - expected_height) > 1
    ):
        raise RuntimeError(
            "Old annotation geometry could not be verified.\n"
            f"Image: {annotation.path.name}\n"
            f"Actual JPG size: {old_width}x{old_height}\n"
            f"Expected from crop: "
            f"{expected_width}x{expected_height}\n"
            "Do not transfer this annotation automatically."
        )

    old_box = annotation.ground_truth.astype(
        np.float32
    )

    new_box = np.array(
        [
            crop_x + old_box[0] * crop_w / old_width,
            crop_y + old_box[1] * crop_h / old_height,
            crop_x + old_box[2] * crop_w / old_width,
            crop_y + old_box[3] * crop_h / old_height,
        ],
        dtype=np.float32,
    )

    if (
        new_box[0] < -0.5
        or new_box[1] < -0.5
        or new_box[2] > 128.5
        or new_box[3] > 128.5
    ):
        raise RuntimeError(
            f"Transferred box leaves image: "
            f"{annotation.path.name}"
        )

    new_box = np.clip(
        new_box,
        0,
        128,
    )

    if (
        new_box[2] <= new_box[0]
        or new_box[3] <= new_box[1]
    ):
        raise RuntimeError(
            f"Invalid transferred box: "
            f"{annotation.path.name}"
        )

    return new_box


def build_annotated_dataset(h1):
    original = h1.load_annotations(
        h1.find_images()
    )

    if len(original) != EXPECTED_MANUAL:
        raise RuntimeError(
            f"Expected {EXPECTED_MANUAL} manually "
            f"annotated images, found {len(original)}"
        )

    specimens = load_variant_manifest()
    lookups = build_source_lookup(specimens)

    records = []
    problems = []
    used_specimens = set()

    direct_matches = 0
    fallback_matches = 0
    nested_matches = 0

    for annotation in original:
        manual_name = annotation.path.name
        manual_key = identity_key(manual_name)

        candidates = lookups["aliases"].get(
            manual_key,
            [],
        )

        match_method = "alias"

        if not candidates:
            components = re.split(
                r"_left_",
                annotation.path.stem,
                maxsplit=1,
                flags=re.IGNORECASE,
            )

            if len(components) == 2:
                source_stem_key = identity_key(
                    components[1]
                )

                candidates = lookups["stems"].get(
                    source_stem_key,
                    [],
                )

                match_method = "unique_stem"

        if len(candidates) != 1:
            candidate_paths = [
                candidate["source"]
                for candidate in candidates
            ]

            problems.append(
                f"{manual_name}: "
                f"{len(candidates)} matching specimens; "
                f"candidates={candidate_paths}"
            )

            continue

        specimen = candidates[0]
        specimen_id = specimen["specimen_id"]

        if specimen_id in used_specimens:
            problems.append(
                f"{manual_name}: specimen "
                f"{specimen_id} matched more than once"
            )

            continue

        try:
            transferred = transfer_annotation(
                annotation,
                specimen,
                h1,
            )

        except Exception as error:
            problems.append(
                f"{manual_name}: annotation transfer "
                f"failed for {specimen['source']}: "
                f"{type(error).__name__}: {error}"
            )

            continue

        used_specimens.add(specimen_id)

        if match_method == "alias":
            direct_matches += 1
        else:
            fallback_matches += 1

        source_path = Path(
            specimen["source"].replace("\\", "/")
        )

        if (
            source_path.parent.name.casefold()
            != specimen["ruler"].casefold()
        ):
            nested_matches += 1

            print(
                f"Nested specimen matched: "
                f"{manual_name} -> "
                f"{specimen['source']}"
            )

        records.append(
            {
                "specimen_id": specimen_id,
                "ruler": specimen["ruler"],
                "source": specimen["source"],
                "original": annotation,
                "ground_truth_v2": transferred,
                "raw_path": specimen["views"]["RAW_RGB"],
                "clahe_path": specimen["views"]["CLAHE_GRAY"],
            }
        )

    print()
    print("Annotation matching diagnostics")
    print(f"  Original annotations: {len(original)}")
    print(f"  Direct alias matches: {direct_matches}")
    print(f"  Unique-stem fallback matches: {fallback_matches}")
    print(f"  Nested class specimens: {nested_matches}")
    print(f"  Successful transfers: {len(records)}")
    print(f"  Problems: {len(problems)}")

    if problems:
        print()
        print("Annotation issues requiring attention:")

        for index, problem in enumerate(
            problems,
            start=1,
        ):
            print(f"  {index}. {problem}")

        raise RuntimeError(
            f"Annotation validation failed for "
            f"{len(problems)} of {len(original)} images. "
            f"No detector training will run."
        )

    if len(records) != EXPECTED_MANUAL:
        raise RuntimeError(
            f"Expected {EXPECTED_MANUAL} verified "
            f"annotation transfers, found {len(records)}"
        )

    records.sort(
        key=lambda record: (
            record["original"].path.name.casefold()
        )
    )

    print()
    print(
        f"Mapped manual annotations: "
        f"{len(records)}/{EXPECTED_MANUAL}"
    )

    print(
        f"Available processed specimens: "
        f"{len(specimens)}"
    )

    return records


def make_items(records, h1, profile):
    items = []

    for record in records:
        if profile == "H1_ORIGINAL_JPG":
            items.append(
                record["original"]
            )

        elif profile == "H2_RAW_RGB":
            items.append(
                h1.AnnotatedImage(
                    path=record["raw_path"],
                    ground_truth=record["ground_truth_v2"],
                )
            )

        elif profile == "H2_CLAHE_GRAY":
            items.append(
                h1.AnnotatedImage(
                    path=record["clahe_path"],
                    ground_truth=record["ground_truth_v2"],
                )
            )

        else:
            raise ValueError(profile)

    return items


def write_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def save_transferred_annotations(records):
    images = []
    annotations = []

    for index, record in enumerate(
        records,
        start=1,
    ):
        images.append(
            {
                "id": index,
                "file_name": str(
                    record["raw_path"].relative_to(
                        STUDY_DIR
                    )
                ).replace("\\", "/"),
                "width": 128,
                "height": 128,
            }
        )

        x0, y0, x1, y1 = (
            record["ground_truth_v2"].tolist()
        )

        annotations.append(
            {
                "id": index,
                "image_id": index,
                "category_id": 1,
                "iscrowd": 0,
                "bbox": [
                    round(x0, 3),
                    round(y0, 3),
                    round(x1 - x0, 3),
                    round(y1 - y0, 3),
                ],
                "area": round(
                    (x1 - x0) * (y1 - y0),
                    3,
                ),
            }
        )

    coco = {
        "info": {
            "description": (
                "Transferred manual head boxes "
                "for fixed-split Gupta obverses"
            ),
            "image_root": str(STUDY_DIR),
            "annotation_source": str(
                LEGACY_HEAD / "result.json"
            ),
            "verification": (
                "Geometry reconstructed automatically; "
                "visual validation required"
            ),
        },
        "images": images,
        "annotations": annotations,
        "categories": [
            {
                "id": 1,
                "name": "head",
            }
        ],
    }

    output = (
        OUTPUT_DIR
        / "transferred_head_annotations_RAW_RGB.json"
    )

    output.write_text(
        json.dumps(coco, indent=2),
        encoding="utf-8",
    )


def draw_preview(path, ground_truth, prediction, label, output):
    with Image.open(path) as source:
        image = source.convert("RGB")

    width, height = image.size

    display_size = 512

    scale_x = display_size / width
    scale_y = display_size / height

    image = image.resize(
        (display_size, display_size),
        Image.Resampling.NEAREST,
    )

    canvas = Image.new(
        "RGB",
        (display_size, display_size + 32),
        "white",
    )

    canvas.paste(
        image,
        (0, 32),
    )

    painter = ImageDraw.Draw(canvas)

    def scaled(box):
        return [
            float(box[0]) * scale_x,
            32 + float(box[1]) * scale_y,
            float(box[2]) * scale_x,
            32 + float(box[3]) * scale_y,
        ]

    painter.rectangle(
        scaled(ground_truth),
        outline=(0, 190, 0),
        width=3,
    )

    if prediction is not None:
        painter.rectangle(
            scaled(prediction),
            outline=(235, 35, 35),
            width=3,
        )

    painter.text(
        (7, 9),
        label,
        fill="black",
    )

    canvas.save(
        output,
        quality=95,
    )


def box_iou_score(h1, predicted, truth):
    return h1.iou_with_gt(
        predicted,
        truth,
    )


def center_error(predicted, truth, size):
    if predicted is None:
        return float("nan")

    predicted_center = (
        np.asarray(predicted[:2])
        + np.asarray(predicted[2:])
    ) / 2

    true_center = (
        np.asarray(truth[:2])
        + np.asarray(truth[2:])
    ) / 2

    distance = np.linalg.norm(
        predicted_center - true_center
    )

    return float(
        distance / math.hypot(*size)
    )


def evaluate_profile(
    h1,
    extractor,
    profile,
    train_records,
    test_records,
):
    train_items = make_items(
        train_records,
        h1,
        profile,
    )

    test_items = make_items(
        test_records,
        h1,
        profile,
    )

    print(
        f"\nTraining {profile} "
        f"on {len(train_items)} images ..."
    )

    classifier, geometry_prior = (
        h1.fit_head_classifier(
            train_items,
            extractor,
        )
    )

    rows = []

    for record, item in zip(
        test_records,
        test_items,
    ):
        data = extractor.extract(
            item.path
        )

        predicted, score, considered, total = (
            h1.select_single_head(
                classifier,
                data,
                geometry_prior,
            )
        )

        iou = box_iou_score(
            h1,
            predicted,
            item.ground_truth,
        )

        if len(data["boxes"]):
            reachable_ious = box_iou(
                torch.from_numpy(
                    item.ground_truth[None, :]
                ),
                data["boxes"],
            )[0]

            max_proposal_iou = float(
                reachable_ious.max()
            )
        else:
            max_proposal_iou = 0.0

        image_size = tuple(
            data["size"]
        )

        normalized_center_error = center_error(
            predicted,
            item.ground_truth,
            image_size,
        )

        rows.append(
            {
                "profile": profile,
                "specimen_id": record["specimen_id"],
                "ruler": record["ruler"],
                "original_image": record["original"].path.name,
                "iou": iou,
                "max_proposal_iou": max_proposal_iou,
                "normalized_center_error": normalized_center_error,
                "score": float(score),
                "predicted": int(predicted is not None),
                "considered_proposals": considered,
                "total_proposals": total,
            }
        )

        safe_name = re.sub(
            r"[^\w.-]",
            "_",
            record["specimen_id"],
        )

        label = (
            f"{profile} | "
            f"IoU {iou:.2f} | "
            f"score {score:.2f}"
        )

        draw_preview(
            item.path,
            item.ground_truth,
            predicted,
            label,
            OUTPUT_DIR
            / f"TEST__{profile}__{safe_name}.jpg",
        )

    return rows


def summarize(results):
    rows = []

    for profile in PROFILES:
        subset = [
            row
            for row in results
            if row["profile"] == profile
        ]

        if not subset:
            continue

        ious = np.asarray(
            [row["iou"] for row in subset],
            dtype=np.float64,
        )

        proposal_ious = np.asarray(
            [
                row["max_proposal_iou"]
                for row in subset
            ],
            dtype=np.float64,
        )

        errors = np.asarray(
            [
                row["normalized_center_error"]
                for row in subset
            ],
            dtype=np.float64,
        )

        summary = {
            "profile": profile,
            "test_images": len(subset),
            "detections": sum(
                row["predicted"]
                for row in subset
            ),
            "mean_iou": float(ious.mean()),
            "median_iou": float(np.median(ious)),
            "mean_center_error": float(
                np.nanmean(errors)
            ) if np.isfinite(errors).any() else None,
        }

        for threshold in EVALUATION_THRESHOLDS:
            correct = int(
                (ious >= threshold).sum()
            )

            reachable = int(
                (
                    proposal_ious >= threshold
                ).sum()
            )

            tp = correct

            fp = sum(
                row["predicted"]
                for row in subset
            ) - tp

            fn = len(subset) - tp

            summary[
                f"precision_at_{threshold:.2f}"
            ] = tp / max(tp + fp, 1)

            summary[
                f"recall_at_{threshold:.2f}"
            ] = tp / len(subset)

            summary[
                f"proposal_reachable_at_{threshold:.2f}"
            ] = reachable

        rows.append(summary)

    return rows


def paired_comparison(results):
    indexed = {}

    for row in results:
        indexed[
            (
                row["profile"],
                row["specimen_id"],
            )
        ] = row

    pairs = []

    baseline = "H1_ORIGINAL_JPG"

    for profile in [
        "H2_RAW_RGB",
        "H2_CLAHE_GRAY",
    ]:
        specimen_ids = sorted(
            row["specimen_id"]
            for row in results
            if row["profile"] == profile
        )

        for specimen_id in specimen_ids:
            old = indexed[
                (baseline, specimen_id)
            ]

            new = indexed[
                (profile, specimen_id)
            ]

            pairs.append(
                {
                    "profile": profile,
                    "specimen_id": specimen_id,
                    "old_iou": old["iou"],
                    "new_iou": new["iou"],
                    "iou_delta": new["iou"] - old["iou"],
                    "improved": int(
                        new["iou"] > old["iou"]
                    ),
                }
            )

    return pairs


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

    h1 = load_h1_module()

    records = build_annotated_dataset(h1)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_transferred_annotations(records)

    validation_rows = []

    for record in records:
        box = record["ground_truth_v2"]

        validation_rows.append(
            {
                "specimen_id": record["specimen_id"],
                "ruler": record["ruler"],
                "source": record["source"],
                "original_jpg": record["original"].path.name,
                "raw_path": str(record["raw_path"]),
                "clahe_path": str(record["clahe_path"]),
                "x0": float(box[0]),
                "y0": float(box[1]),
                "x1": float(box[2]),
                "y1": float(box[3]),
            }
        )

        draw_preview(
            record["raw_path"],
            box,
            None,
            "TRANSFERRED GT | GREEN",
            OUTPUT_DIR
            / f"GT__{record['specimen_id']}.jpg",
        )

    write_csv(
        OUTPUT_DIR / "annotation_transfer.csv",
        validation_rows,
    )

    print(
        f"Saved {len(records)} transferred-GT previews "
        f"to {OUTPUT_DIR}"
    )

    if args.validate_only:
        print(
            "Validation-only complete. "
            "No OWLv2 training performed."
        )

        return

    shuffled = records.copy()

    random.Random(SEED).shuffle(
        shuffled
    )

    test_count = max(
        2,
        round(
            len(shuffled) * 0.20
        ),
    )

    test_records = shuffled[:test_count]
    train_records = shuffled[test_count:]

    print(
        f"Training specimens: {len(train_records)} | "
        f"Held-out specimens: {len(test_records)}"
    )

    print(
        "The same specimen split is used "
        "for all three profiles."
    )

    write_csv(
        OUTPUT_DIR / "test_specimens.csv",
        [
            {
                "specimen_id": record["specimen_id"],
                "ruler": record["ruler"],
                "original_jpg": record["original"].path.name,
            }
            for record in test_records
        ],
    )

    extractor = h1.OwlCandidateExtractor()

    results = []

    for profile in PROFILES:
        current = evaluate_profile(
            h1,
            extractor,
            profile,
            train_records,
            test_records,
        )

        results.extend(current)

        print(
            f"Completed {profile}"
        )

    summary = summarize(results)
    paired = paired_comparison(results)

    write_csv(
        OUTPUT_DIR / "per_image_metrics.csv",
        results,
    )

    write_csv(
        OUTPUT_DIR / "summary_metrics.csv",
        summary,
    )

    write_csv(
        OUTPUT_DIR / "paired_iou_comparison.csv",
        paired,
    )

    print("\nH1 vs H2 held-out summary")

    for row in summary:
        print(
            f"\n{row['profile']}"
        )

        print(
            f"  Mean IoU: "
            f"{row['mean_iou']:.4f}"
        )

        print(
            f"  Median IoU: "
            f"{row['median_iou']:.4f}"
        )

        print(
            f"  Center error: "
            f"{row['mean_center_error']}"
        )

        for threshold in EVALUATION_THRESHOLDS:
            print(
                f"  IoU {threshold:.2f}: "
                f"precision="
                f"{row[f'precision_at_{threshold:.2f}']:.4f}, "
                f"recall="
                f"{row[f'recall_at_{threshold:.2f}']:.4f}, "
                f"reachable="
                f"{row[f'proposal_reachable_at_{threshold:.2f}']}"
                f"/{row['test_images']}"
            )

    for profile in [
        "H2_RAW_RGB",
        "H2_CLAHE_GRAY",
    ]:
        current = [
            row
            for row in paired
            if row["profile"] == profile
        ]

        print(
            f"\n{profile} vs H1"
        )

        print(
            f"  Mean paired IoU change: "
            f"{np.mean([row['iou_delta'] for row in current]):+.4f}"
        )

        print(
            f"  IoU improved: "
            f"{sum(row['improved'] for row in current)}"
            f"/{len(current)} specimens"
        )

    print(
        f"\nResults saved in: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
