from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


VARIANTS = (
    "RAW_RGB",
    "GRAY",
    "CLAHE_GRAY",
    "BICUBIC_RGB_X4",
    "BICUBIC_CLAHE_X4",
    "ESRGAN_RGB_X4",
    "ESRGAN_CLAHE_X4",
)

ESRGAN_VARIANTS = {"ESRGAN_RGB_X4", "ESRGAN_CLAHE_X4"}
EXPECTED_SPECIMENS = 507
EXPECTED_CLASSES = 18
EXPECTED_SIZE = (256, 128)
UPSCALE_FACTOR = 4
SEED = 42


def parse_args():
    script_directory = Path(__file__).resolve().parent
    experiment_directory = script_directory.parent

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=experiment_directory / "data")
    parser.add_argument("--output-dir", type=Path, default=script_directory / "enhancement_study")
    parser.add_argument("--previous-dir", type=Path, default=experiment_directory / "highres_output")
    parser.add_argument("--weights", type=Path, default=script_directory / "weights" / "RealESRGAN_x4plus.pth")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--skip-esrgan", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_rgb(path):
    with Image.open(path) as source:
        return np.asarray(source.convert("RGB"), dtype=np.uint8)


def save_rgb(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(rgb), mode="RGB").save(path, format="PNG", compress_level=3)


def discover_records(data_dir):
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Raw Gupta directory is missing: {data_dir}")

    records = []
    class_dirs = sorted((p for p in data_dir.iterdir() if p.is_dir()), key=lambda p: p.name.casefold())
    if len(class_dirs) != EXPECTED_CLASSES:
        raise RuntimeError(f"Expected {EXPECTED_CLASSES} ruler folders, found {len(class_dirs)}")

    for class_dir in class_dirs:
        paths = sorted(
            (p for p in class_dir.rglob("*") if p.is_file() and p.suffix.casefold() in {".tif", ".tiff"}),
            key=lambda p: p.relative_to(data_dir).as_posix().casefold(),
        )
        for path in paths:
            relative = path.relative_to(data_dir)
            digest = hashlib.sha256(relative.as_posix().encode("utf-8")).hexdigest()[:12]
            record_id = f"G{len(records):04d}_{digest}"
            records.append(
                {
                    "path": path,
                    "relative_path": relative.as_posix(),
                    "ruler": class_dir.name,
                    "nested_group": "/".join(relative.parts[1:-1]),
                    "specimen_id": record_id,
                    "source_filename": path.name,
                }
            )

    if len(records) != EXPECTED_SPECIMENS:
        raise RuntimeError(f"Expected {EXPECTED_SPECIMENS} TIFF specimens, found {len(records)}")
    return records


def round_robin_subset(records, count):
    if count <= 0 or count >= len(records):
        return records
    grouped = defaultdict(list)
    for record in records:
        grouped[record["ruler"]].append(record)
    rng = np.random.default_rng(SEED)
    for group in grouped.values():
        rng.shuffle(group)
    selected = []
    index = 0
    while len(selected) < count:
        found = False
        for ruler in sorted(grouped):
            if index < len(grouped[ruler]) and len(selected) < count:
                selected.append(grouped[ruler][index])
                found = True
        if not found:
            break
        index += 1
    return selected


def old_pipeline_output_matches(record, old_root):
    original = record["path"]
    old_prefix = f"{original.parent.name}_"
    left_name = old_prefix + "Left_" + original.stem + ".tiff"
    right_name = old_prefix + "Right_" + original.stem + ".tiff"
    return (old_root / "Left" / left_name).exists(), (old_root / "Right" / right_name).exists(), left_name, right_name


def audit_records(records, selected, args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.output_dir / "source_audit.csv"
    size_counts = Counter()
    old_left_found = 0
    old_right_found = 0
    old_name_collisions = Counter()
    rows = []
    selected_ids = {record["specimen_id"] for record in selected}
    for record in records:
        with Image.open(record["path"]) as image:
            size = tuple(image.size)
            mode = image.mode
        size_counts[str(size)] += 1
        old_left, old_right, old_left_name, old_right_name = old_pipeline_output_matches(record, args.previous_dir)
        old_left_found += int(old_left)
        old_right_found += int(old_right)
        old_name_collisions[old_left_name.casefold()] += 1
        rows.append(
            {
                "specimen_id": record["specimen_id"],
                "ruler": record["ruler"],
                "nested_group": record["nested_group"],
                "source_relative_path": record["relative_path"],
                "source_filename": record["source_filename"],
                "width": size[0],
                "height": size[1],
                "mode": mode,
                "old_left_exists": int(old_left),
                "old_right_exists": int(old_right),
                "old_expected_left_name": old_left_name,
                "old_expected_right_name": old_right_name,
                "selected_for_processing": int(record["specimen_id"] in selected_ids),
            }
        )
    write_csv(audit_path, rows)
    summary = {
        "raw_specimens": len(records),
        "ruler_classes": len({r["ruler"] for r in records}),
        "sizes": dict(size_counts),
        "old_left_file_matches": old_left_found,
        "old_right_file_matches": old_right_found,
        "old_expected_filename_collisions": sum(n > 1 for n in old_name_collisions.values()),
        "selected_specimens": len(selected),
        "old_output": str(args.previous_dir),
        "input": str(args.data_dir),
    }
    (args.output_dir / "source_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    bad = [row for row in rows if (row["width"], row["height"]) != EXPECTED_SIZE]
    if bad:
        raise RuntimeError(f"Found {len(bad)} non-{EXPECTED_SIZE[0]}x{EXPECTED_SIZE[1]} raw images. See {audit_path}")
    return rows


def split_fixed(rgb):
    height, width = rgb.shape[:2]
    if (width, height) != EXPECTED_SIZE:
        raise ValueError(f"Raw image shape {width}x{height} differs from expected {EXPECTED_SIZE}")
    left = rgb[:, : width // 2].copy()
    right = rgb[:, width // 2 :].copy()
    return {"Left": left, "Right": right}


def gray_rgb(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def clahe_rgb(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def bicubic_x4(rgb):
    return cv2.resize(rgb, None, fx=UPSCALE_FACTOR, fy=UPSCALE_FACTOR, interpolation=cv2.INTER_CUBIC)


def load_esrgan(script_directory, weights):
    weights = weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"ESRGAN weights missing: {weights}")
    root = script_directory.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import src.super_resolution as super_resolution
    super_resolution.WEIGHTS_PATH = weights
    upsampler = super_resolution.load_model()
    return upsampler


def esrgan_x4(rgb, upsampler):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    enlarged_bgr, _ = upsampler.enhance(bgr, outscale=UPSCALE_FACTOR)
    return cv2.cvtColor(enlarged_bgr, cv2.COLOR_BGR2RGB)


def make_variants(rgb, upsampler):
    grayscale = gray_rgb(rgb)
    clahe = clahe_rgb(rgb)
    variants = {
        "RAW_RGB": rgb,
        "GRAY": grayscale,
        "CLAHE_GRAY": clahe,
        "BICUBIC_RGB_X4": bicubic_x4(rgb),
        "BICUBIC_CLAHE_X4": bicubic_x4(clahe),
    }
    if upsampler is not None:
        variants["ESRGAN_RGB_X4"] = esrgan_x4(rgb, upsampler)
        variants["ESRGAN_CLAHE_X4"] = esrgan_x4(clahe, upsampler)
    for name, candidate in variants.items():
        expected = (rgb.shape[0] * (UPSCALE_FACTOR if name.endswith("_X4") else 1), rgb.shape[1] * (UPSCALE_FACTOR if name.endswith("_X4") else 1), 3)
        if tuple(candidate.shape) != expected:
            raise ValueError(f"Variant {name} unexpected shape {candidate.shape}, expected {expected}")
    return variants


def coin_mask(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    foreground = np.uint8(gray < 245)
    if int(foreground.sum()) < rgb.shape[0] * rgb.shape[1] * 0.02:
        foreground = np.ones(gray.shape, dtype=np.uint8)
    eroded = cv2.erode(foreground, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    if int(eroded.sum()) < 100:
        return foreground.astype(bool)
    return eroded.astype(bool)


def edge_f1(reference, comparison, mask):
    ref_edges = cv2.Canny(reference, 50, 130) > 0
    cmp_edges = cv2.Canny(comparison, 50, 130) > 0
    ref_edges &= mask
    cmp_edges &= mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ref_tolerant = cv2.dilate(ref_edges.astype(np.uint8), kernel) > 0
    cmp_tolerant = cv2.dilate(cmp_edges.astype(np.uint8), kernel) > 0
    true_precision = int((cmp_edges & ref_tolerant).sum())
    true_recall = int((ref_edges & cmp_tolerant).sum())
    precision = true_precision / max(int(cmp_edges.sum()), 1)
    recall = true_recall / max(int(ref_edges.sum()), 1)
    score = 2 * precision * recall / max(precision + recall, 1e-12)
    return float(score), float(precision), float(recall)


def gradient_direction_score(reference, comparison, mask):
    original = reference.astype(np.float32)
    reproduced = comparison.astype(np.float32)
    rx, ry = cv2.Sobel(original, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(original, cv2.CV_32F, 0, 1, ksize=3)
    sx, sy = cv2.Sobel(reproduced, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(reproduced, cv2.CV_32F, 0, 1, ksize=3)
    rm = np.hypot(rx, ry)
    sm = np.hypot(sx, sy)
    eligible = mask & (rm >= max(8.0, float(np.percentile(rm[mask], 60))))
    if not eligible.any():
        return 1.0
    cosine = (rx * sx + ry * sy) / np.maximum(rm * sm, 1e-6)
    return float(np.clip((np.average(cosine[eligible], weights=rm[eligible]) + 1) / 2, 0, 1))


def measure_variant(original_rgb, output_rgb):
    native_size = (original_rgb.shape[1], original_rgb.shape[0])
    reprojection = cv2.resize(output_rgb, native_size, interpolation=cv2.INTER_AREA) if output_rgb.shape[:2] != original_rgb.shape[:2] else output_rgb
    ref_gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)
    new_gray = cv2.cvtColor(reprojection, cv2.COLOR_RGB2GRAY)
    mask = coin_mask(original_rgb)
    ssim, ssim_map = structural_similarity(ref_gray, new_gray, data_range=255, full=True)
    masked_ssim = float(np.mean(ssim_map[mask]))
    difference = ref_gray.astype(np.float32) - new_gray.astype(np.float32)
    mse = float(np.mean(np.square(difference[mask])))
    psnr = 99.0 if mse == 0 else 10 * math.log10(255**2 / mse)
    ef1, ep, er = edge_f1(ref_gray, new_gray, mask)
    direction = gradient_direction_score(ref_gray, new_gray, mask)
    native_bicubic = bicubic_x4(original_rgb)
    target = output_rgb if output_rgb.shape[:2] == native_bicubic.shape[:2] else bicubic_x4(output_rgb)
    ref_sharp = cv2.Laplacian(cv2.cvtColor(native_bicubic, cv2.COLOR_RGB2GRAY), cv2.CV_32F)
    out_sharp = cv2.Laplacian(cv2.cvtColor(target, cv2.COLOR_RGB2GRAY), cv2.CV_32F)
    highres_mask = cv2.resize(mask.astype(np.uint8), (native_bicubic.shape[1], native_bicubic.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    ref_var = float(np.var(ref_sharp[highres_mask]))
    out_var = float(np.var(out_sharp[highres_mask]))
    sharpness_ratio = out_var / max(ref_var, 1e-8)
    fpi = 0.4 * np.clip(masked_ssim, 0, 1) + 0.4 * ef1 + 0.2 * direction
    return {
        "masked_reprojection_ssim": round(masked_ssim, 6),
        "masked_reprojection_psnr_db": round(psnr, 5),
        "edge_f1_vs_raw": round(ef1, 6),
        "edge_precision_vs_raw": round(ep, 6),
        "edge_recall_vs_raw": round(er, 6),
        "gradient_direction_agreement": round(direction, 6),
        "high_res_laplacian_variance_ratio": round(sharpness_ratio, 6),
        "exploratory_feature_preservation_index": round(float(fpi), 6),
        "output_width": int(output_rgb.shape[1]),
        "output_height": int(output_rgb.shape[0]),
    }


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_metrics(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["variant"]].append(row)
    output = []
    fields = (
        "masked_reprojection_ssim",
        "masked_reprojection_psnr_db",
        "edge_f1_vs_raw",
        "edge_precision_vs_raw",
        "edge_recall_vs_raw",
        "gradient_direction_agreement",
        "high_res_laplacian_variance_ratio",
        "exploratory_feature_preservation_index",
    )
    for variant in VARIANTS:
        group = grouped.get(variant)
        if not group:
            continue
        row = {"variant": variant, "side_images": len(group), "specimens": len(group) // 2}
        for field in fields:
            values = [float(item[field]) for item in group]
            row[field + "_mean"] = round(float(np.mean(values)), 6)
            row[field + "_median"] = round(float(np.median(values)), 6)
        output.append(row)
    return output


def main():
    args = parse_args()
    started = time.time()
    records = discover_records(args.data_dir)
    selected = round_robin_subset(records, args.limit)
    audit_records(records, selected, args)
    if args.audit_only:
        print("Audit-only run finished without processing images.")
        return

    existing_variants = args.output_dir / "variants"
    if existing_variants.exists() and any(existing_variants.rglob("*.png")) and not args.overwrite:
        raise FileExistsError(f"Existing variant images in {existing_variants}. Choose a fresh --output-dir or pass --overwrite deliberately.")
    script_directory = Path(__file__).resolve().parent
    upsampler = None if args.skip_esrgan else load_esrgan(script_directory, args.weights)
    variants_expected = [name for name in VARIANTS if not (args.skip_esrgan and name in ESRGAN_VARIANTS)]
    metrics = []
    inventory = []
    errors = []
    for index, record in enumerate(selected, 1):
        try:
            rgb = read_rgb(record["path"])
            for side, original in split_fixed(rgb).items():
                variants = make_variants(original, upsampler)
                for name, output in variants.items():
                    relative_output = Path("variants") / name / side / (record["specimen_id"] + ".png")
                    destination = args.output_dir / relative_output
                    save_rgb(destination, output)
                    measurement = measure_variant(original, output)
                    metrics.append({"specimen_id": record["specimen_id"], "ruler": record["ruler"], "side": side, "variant": name, **measurement})
                    inventory.append({"specimen_id": record["specimen_id"], "ruler": record["ruler"], "source_relative_path": record["relative_path"], "nested_group": record["nested_group"], "side": side, "variant": name, "output_relative_path": relative_output.as_posix(), "width": int(output.shape[1]), "height": int(output.shape[0])})
        except Exception as exc:
            errors.append({"specimen_id": record["specimen_id"], "source_relative_path": record["relative_path"], "error": repr(exc)})
        if index % 10 == 0 or index == len(selected):
            print(f"Processed {index}/{len(selected)} specimens; failures={len(errors)}", flush=True)

    write_csv(args.output_dir / "variant_manifest.csv", inventory)
    write_csv(args.output_dir / "metrics_per_view.csv", metrics)
    write_csv(args.output_dir / "metrics_summary.csv", aggregate_metrics(metrics))
    write_csv(args.output_dir / "failures.csv", errors)
    successful_ids = {row["specimen_id"] for row in inventory}
    per_specimen_counts = Counter(row["specimen_id"] for row in inventory)
    expected_per_specimen = 2 * len(variants_expected)
    incomplete = sorted(specimen_id for specimen_id in successful_ids if per_specimen_counts[specimen_id] != expected_per_specimen)
    summary = {
        "source_specimens": len(records),
        "selected_specimens": len(selected),
        "complete_specimens": sum(per_specimen_counts.get(record["specimen_id"], 0) == expected_per_specimen for record in selected),
        "failed_specimens": len(errors),
        "incomplete_specimens": incomplete,
        "variants": variants_expected,
        "total_output_images": len(inventory),
        "runtime_seconds": round(time.time() - started, 3),
        "input_directory": str(args.data_dir),
        "output_directory": str(args.output_dir),
        "note": "All comparison metrics are descriptive low-resolution self-consistency metrics, not historical-feature fidelity ground truth. Ruler classification is required for downstream utility.",
    }
    (args.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Comparison metrics:")
    for row in aggregate_metrics(metrics):
        print(f"  {row['variant']:23s} SSIM={row['masked_reprojection_ssim_mean']:.4f}  edgeF1={row['edge_f1_vs_raw_mean']:.4f}  FPI={row['exploratory_feature_preservation_index_mean']:.4f}  sharpness={row['high_res_laplacian_variance_ratio_median']:.2f}x")
    if errors or incomplete:
        raise SystemExit("Processing incomplete. Inspect failures.csv and run_summary.json before proceeding.")


if __name__ == "__main__":
    main()
