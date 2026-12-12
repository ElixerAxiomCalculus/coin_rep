"""Run-scoped integrity, model provenance, and opt-in feature caches."""
import hashlib
import importlib.metadata
import platform
import os
from functools import lru_cache
import subprocess
import tempfile
from pathlib import Path

from .data import verify
from .release import verify_source
from .files import FEATURES, PROVENANCE, ROOT, SIDES, canonical_hash, load_json, sha_file, writable, write_json
from .protocol import development_folds

DINO_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DINO_FILES = {
    "dinov2_vits14": "dinov2_vits14_pretrain.pth",
    "dinov2_vitb14_reg": "dinov2_vitb14_reg4_pretrain.pth",
    "dinov2_vitl14_reg": "dinov2_vitl14_reg4_pretrain.pth",
}
CNN_FILES = {"resnet_sha": "resnet50-11ad3fa6.pth", "cnx_sha": "convnext_base-6075fbad.pth"}
WEIGHT_KEYS = dict(zip(DINO_FILES, ("s14_sha", "b14_sha", "l14_sha")))
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "scikit-image", "opencv-python",
            "Pillow", "joblib", "matplotlib", "torch", "torchvision", "threadpoolctl")
ACTIVE = None


def versions():
    found = {}
    for name in PACKAGES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def checked_dino_tree(repo):
    repo = repo.resolve()
    def git(*args):
        result = subprocess.run(
            ["git", "-c", f"safe.directory={repo.as_posix()}", "-C", str(repo), *args],
            capture_output=True, check=True,
        )
        return result.stdout

    if git("rev-parse", "HEAD").decode().strip() != DINO_REVISION or git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError(f"DINOv2 checkout must be clean and pinned to {DINO_REVISION}")
    tracked = {p.decode() for p in git("ls-files", "-z").split(b"\0") if p}
    for path in repo.rglob("*.py"):
        if path.relative_to(repo).as_posix() not in tracked:
            raise ValueError("DINOv2 checkout contains untracked Python code")
    return canonical_hash({str(p.relative_to(repo).as_posix()): sha_file(p) for p in sorted(repo.rglob("*.py"))})


@lru_cache(maxsize=1)
def nvidia_driver():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, check=True, timeout=10)
        return result.stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None


def runtime_info(device):
    import cv2
    import torch
    from threadpoolctl import threadpool_info

    try:
        xformers = importlib.metadata.version("xformers")
    except importlib.metadata.PackageNotFoundError:
        xformers = None

    cuda = device.type == "cuda"
    properties = torch.cuda.get_device_properties(device) if cuda else None
    return {
        "python": platform.python_version(), "platform": platform.system(),
        "packages": versions(), "device": str(device), "machine": platform.machine(),
        "xformers_version": xformers, "xformers_disabled": os.environ.get("XFORMERS_DISABLED"),
        "opencv_threads": cv2.getNumThreads(),
        "numerical_threadpools": [{k: v for k, v in item.items() if k != "filepath"} for item in threadpool_info()],
        "gpu": properties.name if properties else None,
        "compute_capability": [properties.major, properties.minor] if properties else None,
        "cuda_runtime": torch.version.cuda, "nvidia_driver": nvidia_driver() if cuda else None,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32 if cuda else None,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32 if cuda else None,
        "dense_amp": "float16" if cuda else "float32", "stored_features": "float32",
        "torch_num_threads": torch.get_num_threads(),
    }


class Run:
    def __init__(self, args, output, stage):
        import torch

        self.execution_source_sha256 = verify_source()["aggregate_sha256"]
        self.args = args
        self.output = writable(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.working = self.output / "results"
        self.cache = writable(args.cache_dir) if args.cache else None
        self.device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        self.model_dir = args.model_dir.resolve()
        self.dino = (args.dino_repo or self.model_dir / "dinov2").resolve()
        self.hub = self.model_dir
        self.states = {}
        self.sources = {}
        self.checkpoints = {}
        self.stage = stage
        self.integrity = verify(args.data_dir, args.prepared_dir, self.output)
        self.scientific_config = load_json(ROOT / "method.json")
        self.code = canonical_hash({p.relative_to(ROOT).as_posix(): sha_file(p) for directory in
                                    (FEATURES, ROOT / "reprolib") for p in directory.glob("*.py")})
        historical = load_json(PROVENANCE / "model_fingerprints.json")
        self.expected_states = historical["historical_state_sha256"]
        self.expected_checkpoints = historical["observed_checkpoint_sha256"]
        torch.hub.set_dir(str(self.hub))

    def require_files(self, *, dino=(), convnext=False):
        files = [CNN_FILES["resnet_sha"]]
        files += [DINO_FILES[name] for name in dino]
        if convnext:
            files.append(CNN_FILES["cnx_sha"])
        for name in files:
            path = self.hub / "checkpoints" / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing checkpoint {name}. See pretrained model acquisition in README.md.")
            digest = sha_file(path)
            expected = self.expected_checkpoints.get(name)
            if expected and digest != expected:
                raise ValueError(f"Checkpoint byte fingerprint mismatch for {name}")
            self.checkpoints[name] = digest
        if dino:
            self.sources["dinov2_revision"] = DINO_REVISION
            self.sources["dinov2_python_tree_sha256"] = checked_dino_tree(self.dino)
        self.report()

    def record_model(self, key, digest):
        if digest != self.expected_states[key]:
            raise ValueError(f"Historical model-state SHA-256 mismatch for {key}: {digest}")
        self.states[key] = digest
        self.report()
        return digest

    def check_dimensions(self, count, **features):
        expected = self.scientific_config["representation_dimensions"]
        dimensions = {name: int(matrix.shape[1]) for name, matrix in features.items()}
        if set(dimensions) != set(expected) or dimensions != expected or any(
            len(matrix) != count for matrix in features.values()
        ):
            raise ValueError(f"V18-J representation dimensions differ: {dimensions}")
        self.dimensions = dimensions

    def report(self):
        write_json(self.output / "execution_provenance.json", {
            "stage": self.stage, "execution": runtime_info(self.device),
            "historical_state_sha256": self.expected_states, "matched_state_sha256": self.states,
            "checkpoint_sha256": self.checkpoints, "sources": self.sources,
            "data_integrity": self.integrity, "feature_code_sha256": self.code,
            "execution_source_sha256": self.execution_source_sha256,
            "batch_size": self.args.batch_size, "viT_l14_fixed_batch_size": 8,
            "acknowledged_reused_internal_reserve": self.args.acknowledge_reused_reserve,
            "feature_cache": "enabled" if self.cache else "disabled",
            "verified_v18j_feature_dimensions": getattr(self, "dimensions", None),
        })


def current():
    if ACTIVE is None:
        raise RuntimeError("Start this experiment through reproduce.py")
    return ACTIVE


def checked_frozen(ids, mapping, labels, annotations):
    from .data import check_annotations, frozen_split
    from .files import within
    run = current()
    split = frozen_split()
    annotation_entries = check_annotations(split)
    if set(ids) != set(split["specimens"]) or any(labels[sid] != split["specimens"][sid]["ruler"] for sid in ids):
        raise ValueError("Historical loader IDs or labels differ from the verified split")
    for part, path in annotations.items():
        if path.resolve() != within(ROOT, annotation_entries[part]["path"]):
            raise ValueError(f"Historical loader resolved an unexpected annotation file: {part}")
    for sid in ids:
        for side in SIDES:
            path = mapping[sid]["RAW_RGB", side].resolve()
            expected = run.args.prepared_dir / "variants" / "RAW_RGB" / side / f"{sid}.png"
            if path != expected.resolve():
                raise ValueError(f"Historical loader resolved an unexpected prepared view: {sid} {side}")
    return split


def architecture_folds(ids, seed):
    current()
    return development_folds(ids, seed)


def cache_token(ids, views, models, params):
    run = current()
    return canonical_hash({
        "ordered_ids": ids, "input_pixels": [
            [sid, side, list(views[sid, side].shape), hashlib.sha256(views[sid, side].tobytes()).hexdigest()]
            for sid in ids for side in SIDES
        ],
        "models": models, "pretrained_source": run.sources, "checkpoints": run.checkpoints,
        "runtime": runtime_info(run.device), "feature_code": run.code,
        "method": run.scientific_config, "arguments": params,
    })


def feature_path(enabled, name, ids, views, models, params):
    if not enabled:
        return None, None
    run = current()
    if run.cache is None:
        raise ValueError("Feature cache requested while run cache is disabled")
    token = cache_token(ids, views, models, params)
    return run.cache / f"{name}_{token}.npz", token


def read_features(path, token, ids):
    if path is None or not path.is_file():
        return None
    import numpy as np

    with np.load(path, allow_pickle=False) as record:
        if record["token"].item() != token or record["ids"].tolist() != list(ids):
            raise ValueError("Feature cache failed its key or ordering check")
        arrays = {name: record[name].copy() for name in record.files if name not in {"token", "ids"}}
        if any(value.shape[0] != len(ids) or not np.isfinite(value).all() for value in arrays.values()):
            raise ValueError("Feature cache contains misaligned or non-finite arrays")
        return arrays


def write_features(path, token, ids, arrays):
    if path is None:
        return
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temp = Path(handle.name)
        try:
            np.savez_compressed(handle, token=token, ids=ids, **arrays)
            handle.close()
            temp.replace(path)
        finally:
            handle.close()
            temp.unlink(missing_ok=True)

