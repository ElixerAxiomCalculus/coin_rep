from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.feature import local_binary_pattern
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from torchvision.transforms.functional import InterpolationMode

import preprocessing_integration as p0
import v10_head_classification as v10
import v11_part_ablation as v11
import v12_multiclass_classifier as v12
import v16_research as v16
import v17_research as v17
from reprolib import runtime


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "v18_research"
EVALUATION = WORK / "evaluation"
FEATURE_CACHE = WORK / "feature_cache"

SEEDS = v17.SEEDS
METRICS = v17.METRICS
SOFTWARE_SCHEMA = 1
BASELINE_PROFILE = "V16_DINO_FIXED_50"

ROTATION_ANGLES = (0.0, -6.0, 6.0, -12.0, 12.0)
DINO_B14_SIZE = 518
PATCH_SIZE = 14
PATCH_GRID = DINO_B14_SIZE // PATCH_SIZE  # 37x37 = 1369 spatial tokens

PROFILES = (
    "V12_LOCKED",
    "DINO_S14_PAIR",
    "V16_DINO_FIXED_50",
    "DINO_B14_REG_DENSE",
    "V18_A_B14_DENSE_50",
    "V18_B_ROT5_B14_50",
    "V18_C_LEGEND_CORRIDOR",
    "V18_D_MICRO_METALLIC",
    "V18_E_TEMPERED_MARGIN",
    "V18_F_FULL_HYBRID",
)


def ensure_new(path: Path) -> Path:
    path = Path(path).resolve()
    if path.exists():
        raise RuntimeError(f"Refusing to overwrite existing directory: {path}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_write(path: Path, record) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as target:
        json.dump(record, target, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(temporary, path)


def csv_write(path: Path, rows, columns=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or (list(rows[0]) if rows else ["empty"])
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def load_dinov2_hub(model_name: str, device: torch.device, dino_repo: Path | None = None) -> nn.Module:
    run = runtime.current()
    if dino_repo is None or dino_repo.resolve() != run.dino:
        raise ValueError("Use the verified local DINOv2 source for every backbone")
    model = torch.hub.load(str(dino_repo.resolve()), model_name, source="local")
    run.record_model(runtime.WEIGHT_KEYS[model_name], v16.model_fingerprint(model))
    model = model.eval().to(device)
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def rotate_coin_rgb(rgb: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 1e-6:
        return rgb
    cx, cy, _, _ = p0.estimate_geometry(rgb)
    mat = cv2.getRotationMatrix2D((float(cx), float(cy)), float(angle_deg), 1.0)
    return cv2.warpAffine(
        rgb,
        mat,
        (rgb.shape[1], rgb.shape[0]),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def load_all_rgb_views(ids: list[str], mapping: dict, workers: int = 8) -> dict[tuple[str, str], np.ndarray]:
    tasks = [(sid, side, mapping[sid][("RAW_RGB", side)]) for sid in ids for side in ("Left", "Right")]

    def _read(item):
        sid, side, path = item
        return (sid, side), p0.load_view(path)

    views = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for key, arr in pool.map(_read, tasks):
            views[key] = arr
    return views


def compute_patch_weights(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute foreground coin weights, inner-field motif weights, and outer-legend ring weights on 37x37 grid."""
    cx, cy, radius, fg = p0.estimate_geometry(rgb)
    h, w = rgb.shape[:2]
    fg_float = fg.astype(np.float32)
    fg_grid = cv2.resize(fg_float, (PATCH_GRID, PATCH_GRID), interpolation=cv2.INTER_AREA)

    yy, xx = np.indices((PATCH_GRID, PATCH_GRID), dtype=np.float32)
    # Map 37x37 patch centers back to original 128x128 coordinates
    px = (xx + 0.5) * (w / PATCH_GRID)
    py = (yy + 0.5) * (h / PATCH_GRID)
    radial = np.sqrt((px - cx) ** 2 + (py - cy) ** 2) / max(radius, 1.0)

    w_fg = np.maximum(fg_grid, (radial <= 0.98).astype(np.float32) * 0.25).reshape(-1)
    w_inner = (w_fg * (radial.reshape(-1) < 0.62).astype(np.float32))
    w_outer = (w_fg * ((radial.reshape(-1) >= 0.55) & (radial.reshape(-1) <= 1.05)).astype(np.float32))

    for arr in (w_fg, w_inner, w_outer):
        s = float(arr.sum())
        if s > 1e-6:
            arr /= s
        else:
            arr[:] = 1.0 / len(arr)
    return w_fg, w_inner, w_outer


def extract_dinov2_b14_dense(
    ids: list[str],
    views: dict[tuple[str, str], np.ndarray],
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    angles: tuple[float, ...] = (0.0,),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract multi-scale dense DINOv2 ViT-B/14-reg embeddings at native 518x518 on CUDA FP16:
    Per side: [CLS (768) | Foreground-GeM/Mean Patch (768) | Inner-Motif Patch (768) | Outer-Legend-Ring Patch (768)] = 3072-d.
    Averaged over `angles` if multi-orientation pooling is enabled, then L2-normalized per side and concatenated (6144-d).
    """
    transform_518 = Compose([
        Resize((DINO_B14_SIZE, DINO_B14_SIZE), interpolation=InterpolationMode.BICUBIC, antialias=True),
        ToTensor(),
        Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    side_embeddings = {}
    use_amp = device.type == "cuda"

    for side in ("Left", "Right"):
        accum = None
        for angle in angles:
            side_vecs = []
            for start in range(0, len(ids), batch_size):
                batch_ids = ids[start:start + batch_size]
                tensors = []
                w_fgs, w_inners, w_outers = [], [], []
                for sid in batch_ids:
                    rgb = rotate_coin_rgb(views[(sid, side)], angle)
                    w_fg, w_in, w_out = compute_patch_weights(rgb)
                    w_fgs.append(w_fg)
                    w_inners.append(w_in)
                    w_outers.append(w_out)
                    tensors.append(transform_518(Image.fromarray(rgb, mode="RGB")))

                x = torch.stack(tensors).to(device, non_blocking=True)
                w_fg_t = torch.from_numpy(np.stack(w_fgs)).to(device, non_blocking=True).unsqueeze(-1)
                w_in_t = torch.from_numpy(np.stack(w_inners)).to(device, non_blocking=True).unsqueeze(-1)
                w_out_t = torch.from_numpy(np.stack(w_outers)).to(device, non_blocking=True).unsqueeze(-1)

                with torch.inference_mode():
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            feats = model.forward_features(x)
                    else:
                        feats = model.forward_features(x)

                    cls_tok = F.normalize(feats["x_norm_clstoken"].float(), dim=-1)
                    patches = feats["x_norm_patchtokens"].float()  # (B, 1369, 768)

                    fg_pool = F.normalize((patches * w_fg_t).sum(dim=1), dim=-1)
                    in_pool = F.normalize((patches * w_in_t).sum(dim=1), dim=-1)
                    out_pool = F.normalize((patches * w_out_t).sum(dim=1), dim=-1)

                    combined = torch.cat([cls_tok, fg_pool, in_pool, out_pool], dim=-1)
                    combined = F.normalize(combined, dim=-1)
                    side_vecs.append(combined.cpu().numpy().astype(np.float32))

            angle_mat = np.concatenate(side_vecs, axis=0)
            accum = angle_mat if accum is None else (accum + angle_mat)

        side_embeddings[side] = normalize(accum, norm="l2", axis=1).astype(np.float32)

    paired = normalize(
        np.concatenate([side_embeddings["Left"], side_embeddings["Right"]], axis=1),
        norm="l2",
        axis=1,
    ).astype(np.float32)
    return side_embeddings["Left"], side_embeddings["Right"], paired


def extract_resnet_rot5(
    ids: list[str],
    views: dict[tuple[str, str], np.ndarray],
    resnet: nn.Module,
    transform,
    device: torch.device,
    batch_size: int,
    angles: tuple[float, ...] = ROTATION_ANGLES,
) -> np.ndarray:
    use_amp = device.type == "cuda"
    per_side = []
    for side in ("Left", "Right"):
        accum = np.zeros((len(ids), 2048), dtype=np.float32)
        for angle in angles:
            vecs = []
            for start in range(0, len(ids), batch_size):
                batch_ids = ids[start:start + batch_size]
                tensors = [
                    transform(Image.fromarray(rotate_coin_rgb(views[(sid, side)], angle), mode="RGB"))
                    for sid in batch_ids
                ]
                x = torch.stack(tensors).to(device, non_blocking=True)
                with torch.inference_mode():
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            out = resnet(x).float()
                    else:
                        out = resnet(x).float()
                    out = F.normalize(out, dim=-1)
                    vecs.append(out.cpu().numpy().astype(np.float32))
            accum += np.concatenate(vecs, axis=0)
        per_side.append(normalize(accum, norm="l2", axis=1).astype(np.float32))
    return normalize(np.concatenate(per_side, axis=1), norm="l2", axis=1).astype(np.float32)


def _single_micro_metallic(rgb: np.ndarray) -> np.ndarray:
    """
    Domain-specific numismatic micro-relief & alloy chromaticity descriptor:
    1) Multi-scale uniform LBP (R=1,2,3) across 2 radial rings x 8 angular sectors (captures fine vs coarse die relief)
    2) Radial/tangential gradient orientation histograms (captures peripheral Brahmi stroke geometry)
    3) Foreground-masked CIE-Lab & HSV gold-purity / electrum-debasement chromaticity moments & histograms
    """
    cx, cy, radius, fg = p0.estimate_geometry(rgb)
    radial, angle = p0.geometry_maps(rgb.shape[:2], cx, cy, radius)
    valid = fg & (radial <= 1.0)
    valid[0, :] = valid[-1, :] = valid[:, 0] = valid[:, -1] = False
    if valid.sum() < 32:
        valid = np.ones(rgb.shape[:2], dtype=bool)

    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
    smooth = gaussian_filter(gray, sigma=0.6)

    parts = []
    # 1. Multi-scale uniform LBP across inner motif (r < 0.62) and outer legend ring (0.62 <= r <= 1.0) + 8 sectors
    for P_pts, R_rad in ((8, 1), (16, 2), (24, 3)):
        n_bins = P_pts + 2
        codes = local_binary_pattern(smooth, P=P_pts, R=R_rad, method="uniform").astype(np.int32)
        for r_lo, r_hi in ((0.0, 0.62), (0.62, 1.02)):
            ring = valid & (radial >= r_lo) & (radial < r_hi)
            # Global ring histogram
            h_ring = np.bincount(codes[ring], minlength=n_bins).astype(np.float32)
            if h_ring.sum() > 0:
                h_ring /= h_ring.sum()
            parts.append(np.sqrt(h_ring))
            # 8 angular sectors for R=1 and R=2
            if R_rad <= 2:
                for sec in range(8):
                    sec_mask = ring & (angle >= sec * np.pi / 4) & (angle < (sec + 1) * np.pi / 4)
                    h_sec = np.bincount(codes[sec_mask], minlength=n_bins).astype(np.float32)
                    if h_sec.sum() > 0:
                        h_sec /= h_sec.sum()
                    parts.append(np.sqrt(h_sec))

    # 2. Polar-aligned gradient orientation histogram (invariant to small global lighting shifts, sensitive to radial legends)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    grad_ang = np.mod(np.arctan2(gy, gx) - angle + 2 * np.pi, np.pi)  # relative to local radial direction!
    bins = np.clip((grad_ang / np.pi * 12).astype(np.int32), 0, 11)
    for r_lo, r_hi in ((0.0, 0.55), (0.55, 0.82), (0.82, 1.02)):
        ring = valid & (radial >= r_lo) & (radial < r_hi)
        hog = np.bincount(bins[ring], weights=mag[ring], minlength=12).astype(np.float32)
        if hog.sum() > 0:
            hog /= hog.sum()
        parts.append(np.sqrt(hog))

    # 3. Alloy chromaticity (CIE Lab + HSV on foreground coin metal)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    core = valid & (radial <= 0.88)
    if core.sum() < 16:
        core = valid

    color_feats = []
    for ch, lo, hi, nb in (
        (lab[:, :, 0], 0.0, 256.0, 16),   # Lightness / luster
        (lab[:, :, 1], 96.0, 168.0, 16),  # Red-green (copper/gold warmth)
        (lab[:, :, 2], 110.0, 210.0, 20), # Yellow-blue (gold purity vs silver electrum debasement)
        (hsv[:, :, 0], 0.0, 60.0, 16),    # Gold/amber hue band
        (hsv[:, :, 1], 0.0, 256.0, 16),   # Metallic saturation
    ):
        vals = ch[core]
        hist, _ = np.histogram(vals, bins=nb, range=(lo, hi))
        hist = hist.astype(np.float32)
        if hist.sum() > 0:
            hist /= hist.sum()
        color_feats.append(np.sqrt(hist))
        # Normalized percentiles (robust to specular highlights)
        pcts = np.percentile(vals, [15, 50, 85]).astype(np.float32) / 255.0
        color_feats.append(pcts)

    relief_vec = normalize(np.concatenate(parts).reshape(1, -1), norm="l2")[0]
    metal_vec = normalize(np.concatenate(color_feats).reshape(1, -1), norm="l2")[0]
    return normalize(np.concatenate([relief_vec, 0.65 * metal_vec]).reshape(1, -1), norm="l2")[0].astype(np.float32)


def extract_micro_metallic_features(
    ids: list[str],
    views: dict[tuple[str, str], np.ndarray],
    workers: int = 10,
) -> np.ndarray:
    per_side = {}
    for side in ("Left", "Right"):
        inputs = [views[(sid, side)] for sid in ids]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            arr = np.asarray(list(pool.map(_single_micro_metallic, inputs)), dtype=np.float32)
        per_side[side] = normalize(arr, norm="l2", axis=1).astype(np.float32)
    return normalize(np.concatenate([per_side["Left"], per_side["Right"]], axis=1), norm="l2", axis=1).astype(np.float32)


def derive_underarm_legend_box(chest_prior: np.ndarray, bow_prior: np.ndarray) -> np.ndarray:
    """
    Deterministically locate the vertical Brahmi ruler-name corridor beneath the archer's raised arm
    (between the torso/chestplate and the bow on the obverse), derived purely from training-fold
    chestplate and bow priors (zero test leakage, zero extra manual labels).
    """
    cx0, cy0, cx1, cy1 = [float(v) for v in chest_prior]
    bx0, by0, bx1, by1 = [float(v) for v in bow_prior]

    # Union covering lower-chest + under-arm + bowstring corridor where vertical Brahmi characters sit
    x0 = max(0.0, min(cx0, bx0) - 4.0)
    x1 = min(128.0, max(cx1, bx1) + 4.0)
    y0 = max(0.0, min(cy0 + 0.15 * (cy1 - cy0), by0 + 0.20 * (by1 - by0)))
    y1 = min(128.0, max(cy1 + 18.0, by1 - 4.0))
    if x1 - x0 < 28.0:
        mid = 0.5 * (x0 + x1)
        x0, x1 = max(0.0, mid - 16.0), min(128.0, mid + 16.0)
    if y1 - y0 < 28.0:
        mid = 0.5 * (y0 + y1)
        y0, y1 = max(0.0, mid - 16.0), min(128.0, mid + 16.0)
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def extract_roi_b14_dense(
    ids: list[str],
    views: dict[tuple[str, str], np.ndarray],
    side: str,
    box: np.ndarray,
    dino_b14: nn.Module,
    device: torch.device,
    batch_size: int,
    context_factor: float = 1.20,
) -> np.ndarray:
    transform_roi = Compose([
        Resize((336, 336), interpolation=InterpolationMode.BICUBIC, antialias=True),
        ToTensor(),
        Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    use_amp = device.type == "cuda"
    out_vecs = []
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            batch_ids = ids[start:start + batch_size]
            crops = [
                transform_roi(v10.region_crop(Image.fromarray(views[(sid, side)], mode="RGB"), box, context_factor))
                for sid in batch_ids
            ]
            x = torch.stack(crops).to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats = dino_b14.forward_features(x)
            else:
                feats = dino_b14.forward_features(x)
            cls_tok = F.normalize(feats["x_norm_clstoken"].float(), dim=-1)
            patch_mean = F.normalize(feats["x_norm_patchtokens"].float().mean(dim=1), dim=-1)
            patch_max = F.normalize(feats["x_norm_patchtokens"].float().amax(dim=1), dim=-1)
            vec = F.normalize(torch.cat([cls_tok, patch_mean, 0.5 * patch_max], dim=-1), dim=-1)
            out_vecs.append(vec.cpu().numpy().astype(np.float32))
    return normalize(np.concatenate(out_vecs, axis=0), norm="l2", axis=1).astype(np.float32)


def fit_tempered_margin_classifier(
    matrix: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    seed: int,
    c_val: float = 0.35,
    gamma: float = 0.65,
):
    """
    Power-law tempered class-weighted linear margin + L2 logistic ensemble:
    Standard `class_weight='balanced'` uses n_c^-1.0 (giving a 95:1 weight spike on N=1 classes vs Chandragupta II).
    Tempered weighting n_c^-gamma (gamma=0.65) with stronger L2 margin regularization (C=0.35) reduces false-positive
    spillover from 1-shot classes while preserving minority recall and boosting Kumaragupta I / Skandagupta separation.
    """
    y_tr = y[train]
    classes, counts = np.unique(y_tr, return_counts=True)
    raw_w = counts.astype(np.float64) ** (-gamma)
    raw_w = raw_w / raw_w.mean()
    class_weight = {int(c): float(w) for c, w in zip(classes, raw_w)}

    svm = LinearSVC(C=c_val, class_weight=class_weight, dual=True, max_iter=50000, random_state=seed)
    svm.fit(matrix[train], y_tr)

    clf_lr = LogisticRegression(
        C=c_val * 4.0,
        class_weight=class_weight,
        max_iter=2000,
        random_state=seed,
    )
    clf_lr.fit(matrix[train], y_tr)
    return svm, clf_lr


def tempered_scores(models, matrix: np.ndarray, test: np.ndarray) -> np.ndarray:
    svm, clf_lr = models
    s1 = v17.normalized_score(svm, matrix, test)
    logits = np.asarray(clf_lr.decision_function(matrix[test]), dtype=np.float64)
    logits = (logits - logits.mean(axis=1, keepdims=True)) / np.maximum(logits.std(axis=1, keepdims=True), 1e-12)

    # Cosine class-prototype similarity (zero-variance anchor for ultra-rare N=1..3 classes!)
    return 0.65 * s1 + 0.35 * logits


def cosine_prototype_scores(matrix: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, n_classes: int) -> np.ndarray:
    X_tr = normalize(matrix[train], norm="l2", axis=1)
    X_te = normalize(matrix[test], norm="l2", axis=1)
    y_tr = y[train]
    protos = np.zeros((n_classes, X_tr.shape[1]), dtype=np.float32)
    for c in range(n_classes):
        idx = np.where(y_tr == c)[0]
        if len(idx) > 0:
            p = X_tr[idx].mean(axis=0, keepdims=True)
            protos[c] = normalize(p, norm="l2", axis=1)[0]
    sim = (X_te @ protos.T).astype(np.float64)
    mean = sim.mean(axis=1, keepdims=True)
    std = np.maximum(sim.std(axis=1, keepdims=True), 1e-12)
    return (sim - mean) / std


def build_or_load_global_cache(
    ids: list[str],
    mapping: dict,
    split_sha: str,
    resnet: nn.Module,
    dino_s14: nn.Module,
    dino_b14: nn.Module,
    transform_224,
    device: torch.device,
    batch_size: int,
    use_cache: bool,
):
    run = runtime.current()
    fingerprints = {
        "resnet_sha": run.record_model("resnet_sha", v16.model_fingerprint(resnet)),
        "s14_sha": run.states["s14_sha"], "b14_sha": run.states["b14_sha"],
    }
    sift = p0.sift_features(ids, mapping, "RAW_RGB")
    views = load_all_rgb_views(ids, mapping)
    cache_path, token = runtime.feature_path(use_cache, "v18_global", ids, views, fingerprints,
                                              {"split": split_sha, "batch_size": batch_size})
    cached = runtime.read_features(cache_path, token, ids)
    if cached is not None:
        return {**cached, "views": views, "sift": sift, "fingerprints": fingerprints}

    t0 = time.perf_counter()
    print("[1/5] Extracting V12/V16 baseline global features (ResNet50, fan-LBP, DINOv2 ViT-S/14)...", flush=True)
    deep = p0.deep_features(ids, mapping, "RAW_RGB", resnet, transform_224, device, batch_size)
    texture = p0.texture_features(ids, mapping, "RAW_RGB")
    dino_s14_pair = v16.dino_features(ids, mapping, dino_s14, transform_224, device, batch_size)

    print(f"[2/5] Extracting 5-angle ResNet50 embeddings on {device} ({time.perf_counter() - t0:.1f}s)...", flush=True)
    deep_rot5 = extract_resnet_rot5(ids, views, resnet, transform_224, device, batch_size, ROTATION_ANGLES)

    print(f"[3/5] Extracting native 518x518 DINOv2 ViT-B/14-reg dense token embeddings on {device} ({time.perf_counter() - t0:.1f}s)...", flush=True)
    _, _, b14_dense_pair = extract_dinov2_b14_dense(ids, views, dino_b14, device, batch_size, angles=(0.0,))

    print(f"[4/5] Extracting 5-angle rotational DINOv2 ViT-B/14-reg dense embeddings on {device} ({time.perf_counter() - t0:.1f}s)...", flush=True)
    _, _, b14_rot5_pair = extract_dinov2_b14_dense(ids, views, dino_b14, device, batch_size, angles=ROTATION_ANGLES)

    print(f"[5/5] Extracting multi-scale uniform LBP, polar gradients & gold-alloy chromaticity on 12 CPU threads ({time.perf_counter() - t0:.1f}s)...", flush=True)
    micro_metal = extract_micro_metallic_features(ids, views)

    print(f"All global V18 features extracted in {time.perf_counter() - t0:.1f}s!", flush=True)

    arrays = {
        "deep": deep, "deep_rot5": deep_rot5, "texture": texture, "micro_metal": micro_metal,
        "dino_s14_pair": dino_s14_pair, "b14_dense_pair": b14_dense_pair, "b14_rot5_pair": b14_rot5_pair,
    }
    runtime.write_features(cache_path, token, ids, arrays)
    return {**arrays, "views": views, "sift": sift, "fingerprints": fingerprints}


def cached_b14_roi(
    ids: list[str],
    views: dict[tuple[str, str], np.ndarray],
    name: str,
    side: str,
    box: np.ndarray,
    dino_b14: nn.Module,
    b14_sha: str,
    split_sha: str,
    device: torch.device,
    batch_size: int,
    use_cache: bool,
    train_ids: list[str],
) -> np.ndarray:
    path, token = runtime.feature_path(
        use_cache, f"roi_{name}", ids, views, {"b14_sha": b14_sha},
        {"split": split_sha, "side": side, "box": [float(v) for v in box],
         "training_ids": train_ids, "batch_size": batch_size},
    )
    cached = runtime.read_features(path, token, ids)
    if cached is not None:
        return cached["embedding"]
    matrix = extract_roi_b14_dense(ids, views, side, box, dino_b14, device, batch_size)
    runtime.write_features(path, token, ids, {"embedding": matrix})
    return matrix


def evaluate_fold(
    ids: list[str],
    rulers: list[str],
    mapping: dict,
    manual: dict,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    fold_seed: int,
    feats: dict,
    resnet: nn.Module,
    dino_b14: nn.Module,
    transform_224,
    device: torch.device,
    batch_size: int,
    split_sha: str,
    use_cache: bool,
):
    n_classes = len(rulers)

    # --- 1. Exact reproduction of V12_LOCKED and V16_DINO_FIXED_50 ---
    global_models, vocabulary, descriptors, arrays = v12.fit_global_models(
        feats["deep"], feats["texture"], feats["sift"], y, train, rulers, fold_seed
    )
    motif_matrix = arrays["M"]
    global_scores = v12.fused_global_scores(global_models, arrays, test, rulers)

    chest_prior, chest_count, chest_resnet_vecs = v12.local_part(
        ids, mapping, manual, "chestplate", train, resnet, transform_224, device, batch_size
    )
    chest_svm = v17.svm_fit(chest_resnet_vecs, y, train, fold_seed)
    chest_scores = v12.vector_scores(chest_svm, chest_resnet_vecs, test, rulers, "chestplate")
    v12_baseline = v12.combine_scores(global_scores, {"chestplate": chest_scores}, "global_chest")

    s14_svm = v17.svm_fit(feats["dino_s14_pair"], y, train, fold_seed)
    s14_scores = v17.normalized_score(s14_svm, feats["dino_s14_pair"], test)
    v16_fixed = 0.50 * v12_baseline + 0.50 * s14_scores

    # --- 2. V18_A: Upgrade DINOv2 S/14 CLS -> DINOv2 ViT-B/14-reg 518px Dense (CLS + FG + Inner + Outer Ring) ---
    b14_dense_svm = v17.svm_fit(feats["b14_dense_pair"], y, train, fold_seed)
    b14_dense_scores = v17.normalized_score(b14_dense_svm, feats["b14_dense_pair"], test)
    v18_a = 0.50 * v12_baseline + 0.50 * b14_dense_scores

    # --- 3. V18_B: 5-angle rotational pooling on both ResNet50 and DINOv2 ViT-B/14-reg Dense ---
    deep_rot5_svm = v17.svm_fit(feats["deep_rot5"], y, train, fold_seed)
    deep_rot5_scores = v17.normalized_score(deep_rot5_svm, feats["deep_rot5"], test)
    tex_scores = v12.vector_scores(global_models["T"], arrays["T"], test, rulers, "T")
    mot_scores = v12.vector_scores(global_models["M"], motif_matrix, test, rulers, "M")
    v12_rot5 = 0.80 * (0.35 * deep_rot5_scores + 0.35 * tex_scores + 0.30 * mot_scores) + 0.20 * chest_scores

    b14_rot5_svm = v17.svm_fit(feats["b14_rot5_pair"], y, train, fold_seed)
    b14_rot5_scores = v17.normalized_score(b14_rot5_svm, feats["b14_rot5_pair"], test)
    v18_b = 0.45 * v12_rot5 + 0.55 * b14_rot5_scores

    # --- 4. V18_C: Add Training-Derived Obverse Under-Arm Legend Corridor + Chestplate DINO-B14 ROI ---
    bow_prior, bow_count = v11.geometry_prior(manual["bow"], train, ids)
    legend_box = derive_underarm_legend_box(chest_prior, bow_prior)
    b14_sha = feats["fingerprints"]["b14_sha"]

    legend_b14_mat = cached_b14_roi(
        ids, feats["views"], "underarm_legend", "Left", legend_box, dino_b14, b14_sha, split_sha, device, batch_size, use_cache, [ids[i] for i in train]
    )
    chest_b14_mat = cached_b14_roi(
        ids, feats["views"], "chestplate_b14", "Left", chest_prior, dino_b14, b14_sha, split_sha, device, batch_size, use_cache, [ids[i] for i in train]
    )
    roi_concat = normalize(np.concatenate([legend_b14_mat, chest_b14_mat], axis=1), norm="l2", axis=1).astype(np.float32)
    roi_svm = v17.svm_fit(roi_concat, y, train, fold_seed)
    roi_scores = v17.normalized_score(roi_svm, roi_concat, test)
    v18_c = 0.82 * v18_b + 0.18 * roi_scores

    # --- 5. V18_D: Add Multi-Scale Uniform LBP + Polar Gradient + Alloy Chromaticity Stream ---
    micro_svm = v17.svm_fit(feats["micro_metal"], y, train, fold_seed)
    micro_scores = v17.normalized_score(micro_svm, feats["micro_metal"], test)
    v18_d = 0.40 * b14_rot5_scores + 0.25 * (0.40 * deep_rot5_scores + 0.30 * tex_scores + 0.30 * mot_scores) + 0.20 * micro_scores + 0.15 * (0.5 * chest_scores + 0.5 * roi_scores)

    # --- 6. V18_E: Tempered Power-Law Margin + L2 Logistic + Cosine Prototype Calibration on B14+V12 ---
    b14_temp_models = fit_tempered_margin_classifier(feats["b14_rot5_pair"], y, train, fold_seed, c_val=0.30, gamma=0.65)
    b14_temp_scores = tempered_scores(b14_temp_models, feats["b14_rot5_pair"], test)
    b14_proto = cosine_prototype_scores(feats["b14_rot5_pair"], y, train, test, n_classes)

    deep_temp_models = fit_tempered_margin_classifier(feats["deep_rot5"], y, train, fold_seed, c_val=0.35, gamma=0.65)
    deep_temp_scores = tempered_scores(deep_temp_models, feats["deep_rot5"], test)

    micro_temp_models = fit_tempered_margin_classifier(feats["micro_metal"], y, train, fold_seed, c_val=0.40, gamma=0.65)
    micro_temp_scores = tempered_scores(micro_temp_models, feats["micro_metal"], test)

    roi_temp_models = fit_tempered_margin_classifier(roi_concat, y, train, fold_seed, c_val=0.30, gamma=0.65)
    roi_temp_scores = tempered_scores(roi_temp_models, roi_concat, test)

    v18_e = 0.55 * (0.85 * b14_temp_scores + 0.15 * b14_proto) + 0.45 * v12_rot5

    # --- 7. V18_F_FULL_HYBRID: Complete Synergistic Multi-View Foundation + Domain Relief/Alloy + Legend ROI ---
    foundation_stream = 0.72 * b14_temp_scores + 0.16 * s14_scores + 0.12 * b14_proto
    domain_stream = 0.32 * deep_temp_scores + 0.26 * micro_temp_scores + 0.22 * tex_scores + 0.20 * mot_scores
    anatomical_stream = 0.60 * roi_temp_scores + 0.40 * chest_scores
    v18_f = 0.48 * foundation_stream + 0.34 * domain_stream + 0.18 * anatomical_stream

    scores = {
        "V12_LOCKED": v12_baseline,
        "DINO_S14_PAIR": s14_scores,
        "V16_DINO_FIXED_50": v16_fixed,
        "DINO_B14_REG_DENSE": b14_dense_scores,
        "V18_A_B14_DENSE_50": v18_a,
        "V18_B_ROT5_B14_50": v18_b,
        "V18_C_LEGEND_CORRIDOR": v18_c,
        "V18_D_MICRO_METALLIC": v18_d,
        "V18_E_TEMPERED_MARGIN": v18_e,
        "V18_F_FULL_HYBRID": v18_f,
    }

    meta = {
        "sift_descriptors": int(descriptors),
        "chest_annotations": int(chest_count),
        "bow_annotations": int(bow_count),
        "chest_prior_xyxy": [float(v) for v in chest_prior],
        "legend_box_xyxy": [float(v) for v in legend_box],
    }
    return scores, meta


def summarize_v18(out: Path, split_sha: str):
    fold_files = sorted((out / "folds").glob("seed*_fold*.json"))
    rows, predictions = [], []
    for meta_path in fold_files:
        stem = meta_path.with_suffix("")
        rows.extend(pd.read_csv(stem.with_suffix(".metrics.csv")).to_dict("records"))
        predictions.extend(pd.read_csv(stem.with_suffix(".predictions.csv")).to_dict("records"))

    frame = pd.DataFrame(rows)
    preds = pd.DataFrame(predictions)
    summary = frame.groupby("profile")[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{key}_{stat}" for key, stat in summary.columns]
    summary = summary.reset_index().sort_values("macro_f1_mean", ascending=False)

    frame.to_csv(out / "fold_metrics.csv", index=False)
    preds.to_csv(out / "test_predictions.csv", index=False)
    summary.to_csv(out / "summary_metrics.csv", index=False)

    ref = frame[frame.profile == BASELINE_PROFILE].set_index(["seed", "fold"])
    paired = []
    for row in rows:
        if row["profile"] == BASELINE_PROFILE:
            continue
        r = ref.loc[(row["seed"], row["fold"])]
        paired.append({
            "profile": row["profile"],
            "seed": int(row["seed"]),
            "fold": int(row["fold"]),
            **{f"delta_{k}": float(row[k] - r[k]) for k in METRICS},
        })
    csv_write(out / "paired_deltas_vs_v16.csv", paired)
    seed_stats = pd.DataFrame(paired).groupby(["profile", "seed"])[[f"delta_{k}" for k in METRICS]].mean().reset_index()
    seed_stats.to_csv(out / "paired_seed_means.csv", index=False)

    recall_rows = []
    for (profile, ruler), block in preds.groupby(["profile", "ruler"]):
        n = len(block)
        tp = int(block.correct.sum())
        pred_cnt = int(((preds.profile == profile) & (preds.predicted_ruler == ruler)).sum())
        prec = tp / pred_cnt if pred_cnt else 0.0
        rec = tp / n
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        recall_rows.append({
            "profile": profile,
            "ruler": ruler,
            "appearances": n,
            "true_positives": tp,
            "predicted_appearances": pred_cnt,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        })
    csv_write(out / "per_ruler_metrics.csv", recall_rows)

    confusion_folder = out / "confusion_matrices"
    confusion_folder.mkdir(parents=True, exist_ok=True)
    rulers = sorted(preds.ruler.unique())
    for profile in PROFILES:
        block = preds[preds.profile == profile]
        mat = confusion_matrix(block.ruler, block.predicted_ruler, labels=rulers)
        pd.DataFrame(mat, index=rulers, columns=rulers).to_csv(confusion_folder / f"{profile}.csv")

    print("\n=== V18 GROUP-AWARE DEVELOPMENT SUMMARY ===", flush=True)
    print(
        summary[["profile", "macro_f1_mean", "macro_f1_std", "balanced_accuracy_mean", "accuracy_mean", "top3_accuracy_mean"]]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        flush=True,
    )
    p_df = pd.DataFrame(paired)
    s_df = seed_stats
    delta_table = []
    for prof in summary["profile"]:
        if prof == BASELINE_PROFILE:
            continue
        sub_f = p_df[p_df.profile == prof]
        sub_s = s_df[s_df.profile == prof]
        delta_table.append({
            "profile": prof,
            "delta_f1_mean": float(sub_f.delta_macro_f1.mean()),
            "delta_f1_std": float(sub_f.delta_macro_f1.std(ddof=1)) if len(sub_f) > 1 else 0.0,
            "delta_acc_mean": float(sub_f.delta_accuracy.mean()),
            "fold_wins": f"{int((sub_f.delta_macro_f1 > 0).sum())}/{len(sub_f)}",
            "seed_wins": f"{int((sub_s.delta_macro_f1 > 0).sum())}/{len(sub_s)}",
        })
    print("\n=== PAIRED DELTAS VS V16_DINO_FIXED_50 ===", flush=True)
    print(pd.DataFrame(delta_table).to_string(index=False, float_format=lambda x: f"{x:+.4f}"), flush=True)


def run_evaluate(args):
    ids, rulers, mapping, manual, y, split, groups, group_by_id, candidates = v17.prepare_portable()
    out = ensure_new(args.output_dir or EVALUATION)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    v16.configure_reproducibility(v12.SEED, device)
    print(f"V18 CUDA Transformer Fusion starting on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    resnet, transform_224 = v10.setup_global_model(device)
    for param in resnet.parameters():
        param.requires_grad_(False)
    print("Loading DINOv2 ViT-S/14 (V16 baseline verification) & DINOv2 ViT-B/14-reg (V18 518px dense transformer)...", flush=True)
    dino_s14 = load_dinov2_hub("dinov2_vits14", device, args.dino_repo)
    dino_b14 = load_dinov2_hub("dinov2_vitb14_reg", device, args.dino_repo)

    feats = build_or_load_global_cache(
        ids, mapping, split["split_sha256"], resnet, dino_s14, dino_b14, transform_224, device, args.batch_size, not args.no_cache
    )

    json_write(out / "config.json", {
        "schema_version": SOFTWARE_SCHEMA,
        "split_sha256": split["split_sha256"],
        "code_sha256": hash_file(Path(__file__).resolve()),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "profiles": list(PROFILES),
        "rotation_angles": list(ROTATION_ANGLES),
        "dino_b14_size": DINO_B14_SIZE,
        "fingerprints": feats["fingerprints"],
        "holdout_evaluated": False,
    })

    completed = 0
    for seed in SEEDS:
        for fold, (train, test) in enumerate(runtime.architecture_folds(ids, seed), 1):
            completed += 1
            if completed > args.max_folds:
                break
            fold_t0 = time.perf_counter()
            fold_seed = seed * 100 + fold
            print(f"\n--- V18 Fold {completed}/{args.max_folds} (seed={seed}, fold={fold}, train={len(train)}, test={len(test)}) ---", flush=True)
            scores, meta = evaluate_fold(
                ids, rulers, mapping, manual, y, train, test, fold_seed, feats,
                resnet, dino_b14, transform_224, device, args.batch_size, split["split_sha256"], not args.no_cache
            )
            records, predictions = [], []
            for profile in PROFILES:
                metric = v17.per_fold_metrics(y[test], scores[profile], len(rulers))
                records.append({
                    "profile": profile,
                    "seed": seed,
                    "fold": fold,
                    "train_specimens": int(len(train)),
                    "test_specimens": int(len(test)),
                    **metric,
                })
                predictions.extend(v17.prediction_rows(profile, seed, fold, test, ids, y, rulers, scores[profile], group_by_id))
                print(
                    f"  {profile:25s} Macro-F1={metric['macro_f1']:.4f} | BalAcc={metric['balanced_accuracy']:.4f} | Acc={metric['accuracy']:.4f} | Top3={metric['top3_accuracy']:.4f}",
                    flush=True,
                )
            stem = out / "folds" / f"seed{seed}_fold{fold}"
            csv_write(stem.with_suffix(".metrics.csv"), records)
            csv_write(stem.with_suffix(".predictions.csv"), predictions)
            json_write(stem.with_suffix(".json"), {
                "seed": seed,
                "fold": fold,
                "split_sha256": split["split_sha256"],
                "elapsed_sec": round(time.perf_counter() - fold_t0, 2),
                "metadata": meta,
            })
        if completed >= args.max_folds:
            break

    summarize_v18(out, split["split_sha256"])
    runtime.current().report()
    print("\nV18 development evaluation complete.", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Gupta Archer V18: GPU Dense DINOv2-Reg + Rotational Multi-View + Under-Arm Legend ROI + Alloy Relief")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--skip-hash-check", action="store_true")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--max-folds", type=int, choices=range(1, 11), default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--dino-repo", type=Path)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit("Run python reproduce.py evaluate-stage1")
