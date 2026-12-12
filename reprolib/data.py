"""Acquire the pinned TIFFs and verify prepared inputs against the frozen split."""

import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from .files import (
    PROVENANCE, ROOT, SIDES, SPLIT, SPLIT_FILE_SHA, SPLIT_SHA, STUDY,
    add_historical_imports, canonical_hash, load_json, read_csv, sha_file, within,
    writable, write_csv, write_json,
)

DATASET_REVISION = "c90ec390c5877a3fe2ef23e040beaaf237bba804"
DATASET_NAME = "Dataset-of-Gupta-Archer-Type-Coins-with-Annotations"
DATASET_ZIP = f"https://codeload.github.com/Dataset-of-Ancient-Coins/{DATASET_NAME}/zip/{DATASET_REVISION}"
INPUT_EVIDENCE_SHA = "a9182fa200cf184c02b8f002d8257695e9075d228edc3495682fd077effd693a"
ANNOTATION_EVIDENCE_SHA = "53d318f03f09efcc0ca8ef5b03c66f096c0980a53e5debc198dc21284cd4cd23"
VARIANT_MANIFEST_SHA = "91518b86ff45a7531f992ae8912197dac673bf5fd6b6665255696680b1d98d58"


def frozen_split():
    path = SPLIT / "split_manifest.json"
    split = load_json(path)
    payload = {key: value for key, value in split.items() if key not in {"created_utc", "split_sha256"}}
    if sha_file(path) != SPLIT_FILE_SHA or canonical_hash(payload) != SPLIT_SHA or split["split_sha256"] != SPLIT_SHA:
        raise ValueError("Frozen split failed its file or canonical-payload checksum")
    dev, reserve = split["development_ids"], split["reserved_ids"]
    if len(dev) != 410 or len(reserve) != 97 or len(set(dev + reserve)) != 507:
        raise ValueError("Frozen partition counts or disjointness failed")
    if set(dev + reserve) != set(split["specimens"]):
        raise ValueError("Frozen partition IDs differ from the specimen records")
    for name, ids in (("development", dev), ("reserved", reserve)):
        rows = read_csv(SPLIT / f"{name}_specimens.csv")
        if [r["specimen_id"] for r in rows] != ids or any(
            r["ruler"] != split["specimens"][r["specimen_id"]]["ruler"] for r in rows
        ):
            raise ValueError(f"Frozen {name} CSV differs from the split manifest")
    return split


def source_evidence():
    split = frozen_split()
    path = PROVENANCE / "input_fingerprints.csv"
    if sha_file(path) != INPUT_EVIDENCE_SHA:
        raise ValueError("Portable input fingerprint evidence has changed")
    evidence = {}
    for row in read_csv(path):
        sid, side = row["specimen_id"], row["side"]
        if (sid, side) in evidence or side not in SIDES:
            raise ValueError(f"Invalid input fingerprint key for {sid} {side}")
        historical = split["specimens"][sid]
        if row["ruler"] != historical["ruler"] or row["frozen_png_sha256"] != historical[f"{side.lower()}_sha256"]:
            raise ValueError(f"Input fingerprint does not refer to the frozen record: {sid} {side}")
        if row["reference_status"] == "frozen_png_bytes_recovered" and (
            row["observed_local_png_sha256"] != row["frozen_png_sha256"]
            or row["observed_local_rgb_sha256"] != row["portable_rgb_sha256"]
        ):
            raise ValueError(f"Invalid historical pixel evidence for {sid} {side}")
        evidence[sid, side] = row
    if set(evidence) != {(sid, side) for sid in split["specimens"] for side in SIDES}:
        raise ValueError("Input evidence does not cover the frozen split")
    return split, evidence


def acquire(destination, archive=None):
    destination = writable(destination)
    if destination.exists():
        raise ValueError(f"Dataset destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    _, evidence = source_evidence()
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        temporary = Path(work)
        if archive is None:
            archive = temporary / "dataset.zip"
            with urllib.request.urlopen(DATASET_ZIP, timeout=60) as remote, archive.open("wb") as handle:
                shutil.copyfileobj(remote, handle)
        extracted = temporary / "data"
        with zipfile.ZipFile(archive) as zip_file:
            for (sid, side), row in evidence.items():
                if side != "Left":
                    continue
                relative = row["source_relative_path"]
                member = f"{DATASET_NAME}-{DATASET_REVISION}/data/{relative}"
                target = within(extracted, relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                with zip_file.open(member) as source, target.open("wb") as handle:
                    shutil.copyfileobj(source, handle)
                if sha_file(target) != row["tiff_sha256"]:
                    raise ValueError(f"TIFF checksum failed in downloaded archive: {sid}")
        extracted.rename(destination)
    return destination


def check_annotations(split):
    path = PROVENANCE / "annotations.json"
    if sha_file(path) != ANNOTATION_EVIDENCE_SHA:
        raise ValueError("Annotation fingerprint evidence has changed")
    entries = load_json(path)
    if set(entries) != set(split["annotation_sha256"]):
        raise ValueError("Packaged annotations differ from the frozen set")
    for part, row in entries.items():
        if (row["frozen_file_sha256"] != split["annotation_sha256"][part]
                or row["windows_archive_sha256"] != split["annotation_sha256"][part]
                or sha_file(within(ROOT, row["path"])) != row["runtime_sha256"]):
            raise ValueError(f"Annotation integrity check failed: {part}")
    return entries


PREPARED_FINGERPRINTS = "prepared_input_fingerprints.csv"
PREPARATION_PROVENANCE = "preparation_provenance.json"
ESRGAN_VARIANTS = {"ESRGAN_RGB_X4", "ESRGAN_CLAHE_X4"}


def checked_esrgan_checkpoint(path):
    expected = load_json(PROVENANCE / "model_fingerprints.json")["optional_observed_realesrgan_x4plus_sha256"]
    observed = sha_file(path)
    if observed != expected:
        raise ValueError(f"Real-ESRGAN checkpoint SHA-256 differs from the recorded portable checksum: {observed}")
    return observed


def variant_manifest():
    path = STUDY / "variant_manifest.csv"
    if sha_file(path) != VARIANT_MANIFEST_SHA:
        raise ValueError("Archived variant manifest failed its checksum")
    manifest = read_csv(path)
    keyed = {(r["specimen_id"], r["side"], r["variant"]): r for r in manifest}
    if len(keyed) != len(manifest):
        raise ValueError("Packaged variant manifest contains duplicate keys")
    return keyed


def image_fingerprints(path, width, height):
    from PIL import Image

    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (width, height):
            raise ValueError(f"Incorrect image mode, dimensions or orientation: {path}")
        rgb = hashlib.sha256(image.tobytes()).hexdigest()
    return rgb, sha_file(path)


def check_inputs(raw, prepared, *, generate=False, extra=False, esrgan_weights=None):
    add_historical_imports()
    import pipeline_v2 as imaging

    split, evidence = source_evidence()
    annotations = check_annotations(split)
    records = imaging.discover_records(raw)
    if [r["specimen_id"] for r in records] != sorted(split["specimens"]):
        raise ValueError("TIFF discovery does not yield all 507 frozen IDs in order")
    by_key = variant_manifest()
    upsampler = imaging.load_esrgan(Path(imaging.__file__).parent, esrgan_weights) if esrgan_weights else None
    results = []
    for record in records:
        sid = record["specimen_id"]
        known = evidence[sid, "Left"]
        right = evidence[sid, "Right"]
        if any(right[key] != known[key] for key in ("source_relative_path", "ruler", "tiff_sha256")):
            raise ValueError(f"Evidence refers to different source TIFFs for {sid}")
        if (known["source_relative_path"] != record["relative_path"] or known["ruler"] != record["ruler"]
                or sha_file(record["path"]) != known["tiff_sha256"]):
            raise ValueError(f"Original TIFF path, label or checksum differs for {sid}")
        for side, crop in imaging.split_fixed(imaging.read_rgb(record["path"])).items():
            row = evidence[sid, side]
            variants = imaging.make_variants(crop, upsampler) if extra else {
                "RAW_RGB": crop, "CLAHE_GRAY": imaging.clahe_rgb(crop),
            }
            for variant, expected in variants.items():
                entry = by_key.get((sid, side, variant))
                if entry is None:
                    raise ValueError(f"Missing variant manifest entry: {sid} {side} {variant}")
                if entry["ruler"] != record["ruler"] or entry["source_relative_path"] != record["relative_path"]:
                    raise ValueError(f"Inconsistent variant manifest metadata for {sid} {side} {variant}")
                width, height = int(entry["width"]), int(entry["height"])
                path = within(prepared, entry["output_relative_path"])
                if generate:
                    imaging.save_rgb(path, expected)
                rgb, png = image_fingerprints(path, width, height)
                if rgb != hashlib.sha256(expected.tobytes()).hexdigest():
                    raise ValueError(f"Incorrect decoded pixels or side assignment: {path}")
                status = "regenerated_from_verified_tiff"
                if variant == "RAW_RGB":
                    if row["reference_status"] != "frozen_png_bytes_recovered" or rgb != row["portable_rgb_sha256"]:
                        raise ValueError(f"Historical RGB identity could not be established: {sid} {side}")
                    status = "exact_file_bytes" if png == row["frozen_png_sha256"] else "decoded_pixels_match"
                results.append(dict(specimen_id=sid, side=side, variant=variant,
                                    width=width, height=height, rgb_sha256=rgb, png_sha256=png, status=status))
    return results, annotations


def prepare(raw, destination, *, extra=False, esrgan_weights=None):
    destination = writable(destination)
    if destination.exists():
        raise ValueError(f"Prepared data already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        prepared = Path(work) / "prepared"
        prepared.mkdir()
        checkpoint_sha = checked_esrgan_checkpoint(esrgan_weights) if esrgan_weights else None
        results, _ = check_inputs(raw, prepared, generate=True, extra=extra or bool(esrgan_weights),
                                  esrgan_weights=esrgan_weights)
        shutil.copyfile(STUDY / "variant_manifest.csv", prepared / "variant_manifest.csv")
        write_csv(prepared / PREPARED_FINGERPRINTS, results)
        write_json(prepared / PREPARATION_PROVENANCE, {
            "frozen_split_sha256": SPLIT_SHA, "variant_manifest_sha256": VARIANT_MANIFEST_SHA,
            "prepared_fingerprints_sha256": sha_file(prepared / PREPARED_FINGERPRINTS),
            "real_esrgan_checkpoint_sha256": checkpoint_sha,
            "prepared_variants": sorted({r["variant"] for r in results}),
            "reference_scope": "historical decoded-pixel identity for RAW_RGB only",
        })
        prepared.rename(destination)


def verify_prepared_variants(prepared, requested, report=None):
    required = set(requested)
    if not required or len(required) != len(requested):
        raise ValueError("Request at least one distinct image variant")
    manifest = variant_manifest()
    unknown = required - {variant for (_, _, variant) in manifest}
    if unknown:
        raise ValueError(f"Unknown image variant(s): {', '.join(sorted(unknown))}")
    if sha_file(prepared / "variant_manifest.csv") != VARIANT_MANIFEST_SHA:
        raise ValueError("Prepared variant manifest differs from the archived manifest")
    path = prepared / PREPARED_FINGERPRINTS
    record_path = prepared / PREPARATION_PROVENANCE
    if not path.is_file() or not record_path.is_file():
        raise ValueError("Prepared image fingerprints are absent. Run prepare-data into a new directory.")
    record = load_json(record_path)
    if (record.get("frozen_split_sha256") != SPLIT_SHA or record.get("variant_manifest_sha256") != VARIANT_MANIFEST_SHA
            or record.get("prepared_fingerprints_sha256") != sha_file(path)):
        raise ValueError("Preparation provenance does not match its split, variant manifest or image fingerprints")
    if required & ESRGAN_VARIANTS:
        expected = load_json(PROVENANCE / "model_fingerprints.json")["optional_observed_realesrgan_x4plus_sha256"]
        if record.get("real_esrgan_checkpoint_sha256") != expected:
            raise ValueError("Prepared Real-ESRGAN variants lack the verified portable checkpoint fingerprint")
    rows = read_csv(path)
    prepared_by_key = {(r["specimen_id"], r["side"], r["variant"]): r for r in rows}
    if len(rows) != len(prepared_by_key):
        raise ValueError("Duplicate prepared image fingerprint")
    present = {r["variant"] for r in rows}
    if present != set(record["prepared_variants"]):
        raise ValueError("Prepared variant set differs from preparation provenance")
    missing = required - present
    if missing:
        raise ValueError(f"Requested image variant(s) were not prepared: {', '.join(sorted(missing))}")

    split, evidence = source_evidence()
    keys = {(sid, side, variant) for sid in split["specimens"] for side in SIDES for variant in required}
    if {k for k in prepared_by_key if k[2] in required} != keys or not keys <= manifest.keys():
        raise ValueError("Prepared fingerprints do not cover each requested specimen, side and variant")
    verification = []
    for sid, side, variant in sorted(keys):
        row, entry = prepared_by_key[sid, side, variant], manifest[sid, side, variant]
        width, height = int(entry["width"]), int(entry["height"])
        if (int(row["width"]), int(row["height"])) != (width, height):
            raise ValueError(f"Prepared image dimensions differ from the variant manifest: {sid} {side} {variant}")
        image_path = within(prepared, entry["output_relative_path"])
        rgb, png = image_fingerprints(image_path, width, height)
        if rgb != row["rgb_sha256"] or png != row["png_sha256"]:
            raise ValueError(f"Prepared image fingerprint mismatch: {sid} {side} {variant}")
        status = "portable_preparation_fingerprint_match"
        if variant == "RAW_RGB":
            historical = evidence[sid, side]
            if historical["reference_status"] != "frozen_png_bytes_recovered" or rgb != historical["portable_rgb_sha256"]:
                raise ValueError(f"Historical RGB identity could not be established: {sid} {side}")
            status = "decoded_pixels_match"
        verification.append(dict(row, status=status))
    summary = {
        "variants_verified": dict(sorted(Counter(row["variant"] for row in verification).items())),
        "preparation_provenance": record,
        "historical_pixel_references": sorted(required & {"RAW_RGB"}),
    }
    if report:
        report = writable(report)
        write_csv(report / "verified_requested_variants.csv", verification)
        write_json(report / "variant_verification.json", summary)
    return summary


def verify(raw, prepared, report=None):
    from .protocol import fold_manifest

    if sha_file(prepared / "variant_manifest.csv") != sha_file(STUDY / "variant_manifest.csv"):
        raise ValueError("Prepared variant manifest differs from the archived manifest")
    results, annotations = check_inputs(raw, prepared)
    folds = fold_manifest()
    summary = {
        "frozen_split_sha256": SPLIT_SHA, "tiffs_verified": 507,
        "decoded_views_by_status": dict(Counter(r["status"] for r in results)),
        "annotation_rows": {part: record["coordinate_and_label_rows_verified"] for part, record in annotations.items()},
        "development_folds_verified": len(folds),
    }
    if report:
        report = writable(report)
        write_csv(report / "verified_input_pixels.csv", results)
        write_json(report / "data_verification.json", summary)
    return summary
