"""Shared package paths and integrity primitives."""

import csv
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "Features Engineering v2"
IMAGING = ROOT / "Image Processing"
STUDY = IMAGING / "enhancement_study"
PROVENANCE = ROOT / "provenance"
REFERENCE = ROOT / "reference_results"
SPLIT = FEATURES / "v16_research" / "split"
SPLIT_SHA = "295629959934fe16cba364a3c24d6dfa4c88c8caa96c1a3beb177baa93c441fc"
SPLIT_FILE_SHA = "1f026fe3bf65cd4160fba34759e8b6ed392fb81e07bd10ef377f698c8e708ef7"
SEEDS = (11, 23, 37, 53, 71)
SIDES = ("Left", "Right")
V18J = "V18_J_FULL_BALANCED_HYBRID"


def add_historical_imports():
    for path in (ROOT, FEATURES, IMAGING):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def sha_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def canonical_hash(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, columns=None):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def within(root, relative):
    value = PurePosixPath(relative)
    if value.is_absolute() or ".." in value.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"Unsafe relative path: {relative}")
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path leaves the intended directory: {relative}")
    return path


def writable(path):
    path = path.resolve()
    protected = (FEATURES, IMAGING, PROVENANCE, REFERENCE, ROOT / "reprolib", ROOT / "tests")
    if path in ROOT.parents or any(path == base or base in path.parents for base in protected):
        raise ValueError(f"Output would overlap package source or historical evidence: {path}")
    if path.is_relative_to(ROOT) and not path.is_relative_to(ROOT / "generated"):
        raise ValueError("Use generated/ for writable paths inside the package")
    return path
