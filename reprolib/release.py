"""Validate the exact public archive file list and SHA-256 manifest."""
from .files import FEATURES, IMAGING, PROVENANCE, ROOT, canonical_hash, load_json, sha_file, within

ALLOWLIST = "PUBLIC_ARCHIVE_ALLOWLIST.txt"
MANIFEST = "PACKAGE_CHECKSUMS.sha256"


def verify_package():
    allow = (ROOT / ALLOWLIST).read_text(encoding="utf-8").splitlines()
    manifest = {}
    for line in (ROOT / MANIFEST).read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        if relative in manifest:
            raise ValueError(f"Duplicate package checksum entry: {relative}")
        manifest[relative] = digest
    if len(set(allow)) != len(allow) or set(allow) != (set(manifest) | {MANIFEST}) or ALLOWLIST not in manifest:
        raise ValueError("Archive allowlist does not match the checksum manifest")
    total = (ROOT / MANIFEST).stat().st_size
    for relative, digest in manifest.items():
        path = within(ROOT, relative)
        if sha_file(path) != digest:
            raise ValueError(f"Package checksum failed: {relative}")
        total += path.stat().st_size
    return {"allowed_files": len(allow), "checksum_verified_files": len(manifest), "uncompressed_bytes": total}


SOURCE_MANIFEST = PROVENANCE / "final_execution_source.json"


def source_manifest():
    """Hash the packaged implementation and the declared execution configuration."""
    sources = {ROOT / "reproduce.py", ROOT / "method.json", PROVENANCE / "model_fingerprints.json",
               PROVENANCE / "comparison_policy.json", *ROOT.glob("requirements*.txt")}
    for directory in (FEATURES, IMAGING, ROOT / "reprolib", ROOT / "tests"):
        sources.update(directory.rglob("*.py"))
    files = {p.relative_to(ROOT).as_posix(): sha_file(p) for p in sorted(sources)}
    return {"algorithm": "sha256 of canonical sorted path-to-file-sha256 JSON",
            "aggregate_sha256": canonical_hash(files), "files": files}


def verify_source():
    expected = load_json(SOURCE_MANIFEST)
    current = source_manifest()
    if expected != current:
        old, new = expected["files"], current["files"]
        changed = sorted(name for name in old.keys() | new.keys() if old.get(name) != new.get(name))
        raise ValueError(f"Frozen execution source verification failed: {', '.join(changed)}")
    return current
