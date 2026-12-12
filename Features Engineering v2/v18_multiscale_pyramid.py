from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import normalize
from torchvision.models import ConvNeXt_Base_Weights, convnext_base
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from torchvision.transforms.functional import InterpolationMode

import preprocessing_integration as p0
import v10_head_classification as v10
import v11_part_ablation as v11
import v12_multiclass_classifier as v12
import v16_research as v16
import v17_research as v17
import v18_research as v18
from reprolib import runtime


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "v18_research"
EVALUATION_V2 = WORK / "evaluation_v2"
FEATURE_CACHE = WORK / "feature_cache"

BASELINE_PROFILE = "V16_DINO_FIXED_50"
PROFILES = (
    "V12_LOCKED",
    "V16_DINO_FIXED_50",
    "V18_A_B14_DENSE_50",
    "V18_B_ROT5_B14_50",
    "DINO_L14_REG_ROT5",
    "CONVNEXT_BASE_ROT5",
    "V18_G_DUAL_DINO_SB_50",
    "V18_H_TRI_DINO_SBL_50",
    "V18_I_QUAD_BACKBONE_50",
    "V18_J_FULL_BALANCED_HYBRID",
)


def extract_dinov2_s14_rot5_dense(
    ids: list[str],
    views: dict[tuple[str, str], np.ndarray],
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    angles: tuple[float, ...] = v18.ROTATION_ANGLES,
) -> np.ndarray:
    """5-angle rotational dense (CLS + FG + Inner + Outer) for DINOv2 ViT-S/14-reg or S/14 at 518x518."""
    _, _, paired = v18.extract_dinov2_b14_dense(ids, views, model, device, batch_size, angles=angles)
    return paired


def load_convnext(device):
    model = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1).eval().to(device)
    model.classifier[2] = nn.Identity()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    runtime.current().record_model("cnx_sha", v16.model_fingerprint(model))
    return model


def extract_convnext_rot5(
    ids: list[str],
    views: dict[tuple[str, str], np.ndarray],
    device: torch.device,
    batch_size: int,
    angles: tuple[float, ...] = v18.ROTATION_ANGLES,
    model: nn.Module | None = None,
) -> tuple[np.ndarray, str]:
    model = load_convnext(device) if model is None else model
    sha = runtime.current().states["cnx_sha"]

    transform_cnx = Compose([
        Resize((256, 256), interpolation=InterpolationMode.BICUBIC, antialias=True),
        ToTensor(),
        Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    use_amp = device.type == "cuda"
    per_side = []
    for side in ("Left", "Right"):
        accum = np.zeros((len(ids), 1024), dtype=np.float32)
        for angle in angles:
            vecs = []
            for start in range(0, len(ids), batch_size):
                batch_ids = ids[start:start + batch_size]
                tensors = [
                    transform_cnx(Image.fromarray(v18.rotate_coin_rgb(views[(sid, side)], angle), mode="RGB"))
                    for sid in batch_ids
                ]
                x = torch.stack(tensors).to(device, non_blocking=True)
                with torch.inference_mode():
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            out = model(x).float()
                    else:
                        out = model(x).float()
                    out = F.normalize(out, dim=-1)
                    vecs.append(out.cpu().numpy().astype(np.float32))
            accum += np.concatenate(vecs, axis=0)
        per_side.append(normalize(accum, norm="l2", axis=1).astype(np.float32))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    paired = normalize(np.concatenate(per_side, axis=1), norm="l2", axis=1).astype(np.float32)
    return paired, sha


def build_or_load_v2_cache(
    ids: list[str],
    mapping: dict,
    split_sha: str,
    base_feats: dict,
    dino_s14: nn.Module,
    device: torch.device,
    batch_size: int,
    dino_repo: Path,
    use_cache: bool,
):
    run = runtime.current()
    dino_l14 = v18.load_dinov2_hub("dinov2_vitl14_reg", device, dino_repo)
    convnext = load_convnext(device)
    fingerprints = {key: run.states[key] for key in ("s14_sha", "l14_sha", "cnx_sha")}
    views = base_feats["views"]
    cache_path, token = runtime.feature_path(use_cache, "v18_stage2", ids, views, fingerprints,
                                              {"split": split_sha, "batch_size": batch_size, "l14_batch_size": 8})
    arrays = runtime.read_features(cache_path, token, ids)
    if arrays is None:
        print("Extracting Stage 2 dense S/14, L/14-reg and ConvNeXt-Base", flush=True)
        s14 = extract_dinov2_s14_rot5_dense(ids, views, dino_s14, device, batch_size)
        _, _, l14 = v18.extract_dinov2_b14_dense(ids, views, dino_l14, device, batch_size=8, angles=v18.ROTATION_ANGLES)
        del dino_l14
        cnx, _ = extract_convnext_rot5(ids, views, device, batch_size, model=convnext)
        arrays = {"s14_rot5_dense": s14, "l14_rot5_dense": l14, "cnx_rot5": cnx}
        runtime.write_features(cache_path, token, ids, arrays)
    return {**arrays, "l14_sha": fingerprints["l14_sha"], "cnx_sha": fingerprints["cnx_sha"]}


def svm_branch_score(matrix: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, seed: int) -> np.ndarray:
    clf = v17.svm_fit(matrix, y, train, seed)
    return v17.normalized_score(clf, matrix, test)


def evaluate(args):
    ids, rulers, mapping, manual, y, split, groups, group_by_id, _ = v17.prepare_portable()
    out = v18.ensure_new(args.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    v16.configure_reproducibility(v12.SEED, device)

    resnet, transform_224 = v10.setup_global_model(device)
    for p in resnet.parameters():
        p.requires_grad_(False)
    dino_s14 = v18.load_dinov2_hub("dinov2_vits14", device, args.dino_repo)
    dino_b14 = v18.load_dinov2_hub("dinov2_vitb14_reg", device, args.dino_repo)

    base_feats = v18.build_or_load_global_cache(
        ids, mapping, split["split_sha256"], resnet, dino_s14, dino_b14, transform_224, device, args.batch_size, not args.no_cache
    )
    v2_feats = build_or_load_v2_cache(ids, mapping, split["split_sha256"], base_feats, dino_s14, device, args.batch_size, args.dino_repo, not args.no_cache)

    v18.json_write(out / "config.json", {
        "split_sha256": split["split_sha256"],
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "profiles": list(PROFILES),
        "fingerprints": {**base_feats["fingerprints"], "l14_sha": v2_feats["l14_sha"], "cnx_sha": v2_feats["cnx_sha"]},
        "holdout_evaluated": False,
    })

    fold_idx = 0
    for seed in v18.SEEDS:
        for fold, (train, test) in enumerate(runtime.architecture_folds(ids, seed), 1):
            fold_idx += 1
            fold_seed = seed * 100 + fold
            print(f"\n--- V18-V2 Fold {fold_idx}/10 (seed={seed}, fold={fold}) ---", flush=True)

            # Base V12 & V16
            global_models, _, _, arrays = v12.fit_global_models(
                base_feats["deep"], base_feats["texture"], base_feats["sift"], y, train, rulers, fold_seed
            )
            global_scores = v12.fused_global_scores(global_models, arrays, test, rulers)
            chest_prior, _, chest_resnet_vecs = v12.local_part(
                ids, mapping, manual, "chestplate", train, resnet, transform_224, device, args.batch_size
            )
            chest_scores = svm_branch_score(chest_resnet_vecs, y, train, test, fold_seed)
            v12_baseline = 0.80 * global_scores + 0.20 * chest_scores

            s14_cls_scores = svm_branch_score(base_feats["dino_s14_pair"], y, train, test, fold_seed)
            v16_fixed = 0.50 * v12_baseline + 0.50 * s14_cls_scores

            # V18_A & V18_B
            b14_dense_scores = svm_branch_score(base_feats["b14_dense_pair"], y, train, test, fold_seed)
            v18_a = 0.50 * v12_baseline + 0.50 * b14_dense_scores

            deep_rot5_scores = svm_branch_score(base_feats["deep_rot5"], y, train, test, fold_seed)
            tex_scores = v12.vector_scores(global_models["T"], arrays["T"], test, rulers, "T")
            mot_scores = v12.vector_scores(global_models["M"], arrays["M"], test, rulers, "M")
            v12_rot5 = 0.80 * (0.35 * deep_rot5_scores + 0.35 * tex_scores + 0.30 * mot_scores) + 0.20 * chest_scores

            b14_rot5_scores = svm_branch_score(base_feats["b14_rot5_pair"], y, train, test, fold_seed)
            v18_b = 0.45 * v12_rot5 + 0.55 * b14_rot5_scores

            # New Multi-Scale Transformer & ConvNeXt Class-Balanced LinearSVC Streams
            s14_rot5_scores = svm_branch_score(v2_feats["s14_rot5_dense"], y, train, test, fold_seed)
            l14_rot5_scores = svm_branch_score(v2_feats["l14_rot5_dense"], y, train, test, fold_seed)
            cnx_rot5_scores = svm_branch_score(v2_feats["cnx_rot5"], y, train, test, fold_seed)
            micro_scores = svm_branch_score(base_feats["micro_metal"], y, train, test, fold_seed)

            # ROI stream (Under-arm legend + Chestplate B14)
            bow_prior, _ = v11.geometry_prior(manual["bow"], train, ids)
            legend_box = v18.derive_underarm_legend_box(chest_prior, bow_prior)
            b14_sha = base_feats["fingerprints"]["b14_sha"]
            legend_b14 = v18.cached_b14_roi(
                ids, base_feats["views"], "underarm_legend", "Left", legend_box, dino_b14, b14_sha, split["split_sha256"], device, args.batch_size, not args.no_cache, [ids[i] for i in train]
            )
            chest_b14 = v18.cached_b14_roi(
                ids, base_feats["views"], "chestplate_b14", "Left", chest_prior, dino_b14, b14_sha, split["split_sha256"], device, args.batch_size, not args.no_cache, [ids[i] for i in train]
            )
            roi_concat = normalize(np.concatenate([legend_b14, chest_b14], axis=1), norm="l2", axis=1).astype(np.float32)
            roi_scores = svm_branch_score(roi_concat, y, train, test, fold_seed)

            runtime.current().check_dimensions(
                len(ids), dinov2_vits14=v2_feats["s14_rot5_dense"], dinov2_vitb14_reg=base_feats["b14_rot5_pair"],
                dinov2_vitl14_reg=v2_feats["l14_rot5_dense"], resnet50=base_feats["deep_rot5"],
                convnext_base=v2_feats["cnx_rot5"], fan_lbp=arrays["T"], spatial_rootsift=arrays["M"],
                surface_texture_chromaticity=base_feats["micro_metal"], chestplate_resnet50=chest_resnet_vecs,
                chestplate_corridor_transformer=roi_concat,
            )

            # V18_G: Dual-scale DINOv2 (ViT-S/14 + ViT-B/14-reg 5-angle dense) + V12_rot5 (resolves Seed 37 variance!)
            dual_dino = 0.40 * s14_rot5_scores + 0.60 * b14_rot5_scores
            v18_g = 0.45 * v12_rot5 + 0.55 * dual_dino

            # V18_H: Tri-scale DINOv2 Pyramid (ViT-S/14 + ViT-B/14-reg + ViT-L/14-reg 5-angle dense) + V12_rot5
            tri_dino = 0.25 * s14_rot5_scores + 0.40 * b14_rot5_scores + 0.35 * l14_rot5_scores
            v18_h = 0.42 * v12_rot5 + 0.58 * tri_dino

            # V18_I: Quad-Backbone (ResNet50 + ConvNeXt-Base + Tri-DINOv2 Pyramid + LBP/RootSIFT + Chest)
            cnn_domain = 0.80 * (0.22 * deep_rot5_scores + 0.23 * cnx_rot5_scores + 0.30 * tex_scores + 0.25 * mot_scores) + 0.20 * chest_scores
            v18_i = 0.42 * cnn_domain + 0.58 * tri_dino

            # V18_J: Full Class-Balanced Synergistic Hybrid (Tri-DINOv2 + ConvNeXt/ResNet + Micro-Metallic Alloy + Under-Arm Legend ROI)
            domain_plus_metal = 0.20 * deep_rot5_scores + 0.20 * cnx_rot5_scores + 0.22 * tex_scores + 0.18 * mot_scores + 0.20 * micro_scores
            anat_roi = 0.55 * chest_scores + 0.45 * roi_scores
            v18_j = 0.50 * tri_dino + 0.35 * domain_plus_metal + 0.15 * anat_roi

            scores = {
                "V12_LOCKED": v12_baseline,
                "V16_DINO_FIXED_50": v16_fixed,
                "V18_A_B14_DENSE_50": v18_a,
                "V18_B_ROT5_B14_50": v18_b,
                "DINO_L14_REG_ROT5": l14_rot5_scores,
                "CONVNEXT_BASE_ROT5": cnx_rot5_scores,
                "V18_G_DUAL_DINO_SB_50": v18_g,
                "V18_H_TRI_DINO_SBL_50": v18_h,
                "V18_I_QUAD_BACKBONE_50": v18_i,
                "V18_J_FULL_BALANCED_HYBRID": v18_j,
            }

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
                    f"  {profile:27s} Macro-F1={metric['macro_f1']:.4f} | BalAcc={metric['balanced_accuracy']:.4f} | Acc={metric['accuracy']:.4f} | Top3={metric['top3_accuracy']:.4f}",
                    flush=True,
                )

            stem = out / "folds" / f"seed{seed}_fold{fold}"
            v18.csv_write(stem.with_suffix(".metrics.csv"), records)
            v18.csv_write(stem.with_suffix(".predictions.csv"), predictions)
            v18.json_write(stem.with_suffix(".json"), {
                "seed": seed, "fold": fold, "split_sha256": split["split_sha256"],
                "training_ids": [ids[i] for i in train], "validation_ids": [ids[i] for i in test],
                "chest_prior_xyxy": chest_prior.tolist(), "inscription_corridor_xyxy": legend_box.tolist(),
            })

    # Summarize
    old_profiles = v18.PROFILES
    v18.PROFILES = PROFILES
    v18.summarize_v18(out, split["split_sha256"])
    v18.PROFILES = old_profiles
    runtime.current().report()
    print("\nV18 Stage 2 development evaluation complete.", flush=True)


if __name__ == "__main__":
    raise SystemExit("Run python reproduce.py evaluate-stage2")
