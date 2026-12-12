from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import normalize

import gupta_finalization as fin
import preprocessing_integration as p0
import v10_head_classification as v10
import v11_part_ablation as v11
import v12_multiclass_classifier as v12
import v16_research as v16
import v17_research as v17
import v18_multiscale_pyramid as v18p
import v18_research as v18
from reprolib import runtime


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "v18_research"
HOLDOUT_OUT = WORK / "holdout_evaluation"
FEATURE_CACHE = WORK / "feature_cache"
SEED = fin.SEED  # 20261104 (exact same seed as gupta_finalization.py)

EVAL_PROFILES = (
    "V12_LOCKED",
    "V16_DINO_FIXED_50",
    "V18_H_TRI_DINO_SBL_50",
    "V18_J_FULL_BALANCED_HYBRID",
)


def svm_score(matrix: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, seed: int) -> np.ndarray:
    clf = p0.fit_svm(matrix, y, train, seed)
    return v17.normalized_score(clf, matrix, test)


def extract_or_load_reserved_features(
    res_ids: list[str],
    mapping: dict,
    split_sha: str,
    resnet: torch.nn.Module,
    dino_s14: torch.nn.Module,
    dino_b14: torch.nn.Module,
    transform_224,
    device: torch.device,
    batch_size: int,
    dino_repo: Path,
    use_cache: bool,
) -> dict:
    run = runtime.current()
    views = v18.load_all_rgb_views(res_ids, mapping)
    sift = p0.sift_features(res_ids, mapping, "RAW_RGB")
    dino_l14 = v18.load_dinov2_hub("dinov2_vitl14_reg", device, dino_repo)
    convnext = v18p.load_convnext(device)
    cache_path, token = runtime.feature_path(use_cache, "v18_reserve", res_ids, views, run.states,
                                              {"split": split_sha, "batch_size": batch_size, "l14_batch_size": 8})
    cached = runtime.read_features(cache_path, token, res_ids)
    if cached is not None:
        return {**cached, "views": views, "sift": sift}

    t0 = time.perf_counter()
    print(f"Extracting GPU/CPU features for {len(res_ids)} reserved specimens on {device}...", flush=True)
    deep = p0.deep_features(res_ids, mapping, "RAW_RGB", resnet, transform_224, device, batch_size)
    texture = p0.texture_features(res_ids, mapping, "RAW_RGB")
    dino_s14_pair = v16.dino_features(res_ids, mapping, dino_s14, transform_224, device, batch_size)
    deep_rot5 = v18.extract_resnet_rot5(res_ids, views, resnet, transform_224, device, batch_size, v18.ROTATION_ANGLES)
    s14_rot5_dense = v18p.extract_dinov2_s14_rot5_dense(res_ids, views, dino_s14, device, batch_size)
    _, _, b14_rot5_pair = v18.extract_dinov2_b14_dense(res_ids, views, dino_b14, device, batch_size, angles=v18.ROTATION_ANGLES)

    _, _, l14_rot5_dense = v18.extract_dinov2_b14_dense(res_ids, views, dino_l14, device, batch_size=8, angles=v18.ROTATION_ANGLES)
    del dino_l14
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("  Extracting ConvNeXt-Base & micro-metallic features for 97 reserved specimens...", flush=True)
    cnx_rot5, _ = v18p.extract_convnext_rot5(res_ids, views, device, batch_size, model=convnext)
    micro_metal = v18.extract_micro_metallic_features(res_ids, views)
    print(f"Reserved 97 feature extraction done in {time.perf_counter() - t0:.1f}s!", flush=True)

    arrays = {
        "deep": deep, "deep_rot5": deep_rot5, "texture": texture, "micro_metal": micro_metal,
        "dino_s14_pair": dino_s14_pair, "s14_rot5_dense": s14_rot5_dense, "b14_rot5_pair": b14_rot5_pair,
        "l14_rot5_dense": l14_rot5_dense, "cnx_rot5": cnx_rot5,
    }
    runtime.write_features(cache_path, token, res_ids, arrays)
    return {**arrays, "views": views, "sift": sift}


def evaluate(args):
    if not args.acknowledge_reused_reserve:
        raise ValueError("Acknowledge the previously examined internal reserve explicitly")

    out = v18.ensure_new(args.output_dir)
    ids_all, rulers, mapping, labels, sources, y_all, manual, annotations = v16.load_data()
    split = runtime.checked_frozen(ids_all, mapping, labels, annotations)

    dev_ids = list(split["development_ids"])
    res_ids = list(split["reserved_ids"])
    ids = dev_ids + res_ids
    lookup = {sid: i for i, sid in enumerate(ids_all)}
    y = y_all[np.asarray([lookup[sid] for sid in ids], dtype=np.int64)]
    dev = np.arange(len(dev_ids), dtype=np.int64)
    held = np.arange(len(dev_ids), len(ids), dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    fin.reproducibility(device)

    resnet, transform_224 = v10.setup_global_model(device)
    for p in resnet.parameters():
        p.requires_grad_(False)
    dino_s14 = v18.load_dinov2_hub("dinov2_vits14", device, args.dino_repo)
    dino_b14 = v18.load_dinov2_hub("dinov2_vitb14_reg", device, args.dino_repo)

    # Load already-computed 410 dev caches + extract 97 reserve features
    dev_base = v18.build_or_load_global_cache(
        dev_ids, mapping, split["split_sha256"], resnet, dino_s14, dino_b14, transform_224, device, args.batch_size, not args.no_cache
    )
    dev_v2 = v18p.build_or_load_v2_cache(dev_ids, mapping, split["split_sha256"], dev_base, dino_s14, device, args.batch_size, args.dino_repo, not args.no_cache)
    res_feats = extract_or_load_reserved_features(
        res_ids, mapping, split["split_sha256"], resnet, dino_s14, dino_b14, transform_224, device, args.batch_size, args.dino_repo, not args.no_cache
    )

    # Concatenate dev(410) + held(97) = 507 in exact evaluation order
    def cat(arr_dev, arr_res):
        return np.concatenate([arr_dev, arr_res], axis=0)

    deep = cat(dev_base["deep"], res_feats["deep"])
    deep_rot5 = cat(dev_base["deep_rot5"], res_feats["deep_rot5"])
    texture = cat(dev_base["texture"], res_feats["texture"])
    micro_metal = cat(dev_base["micro_metal"], res_feats["micro_metal"])
    dino_s14_pair = cat(dev_base["dino_s14_pair"], res_feats["dino_s14_pair"])
    s14_rot5_dense = cat(dev_v2["s14_rot5_dense"], res_feats["s14_rot5_dense"])
    b14_rot5_pair = cat(dev_base["b14_rot5_pair"], res_feats["b14_rot5_pair"])
    l14_rot5_dense = cat(dev_v2["l14_rot5_dense"], res_feats["l14_rot5_dense"])
    cnx_rot5 = cat(dev_v2["cnx_rot5"], res_feats["cnx_rot5"])
    sift = {
        "Left": dev_base["sift"]["Left"] + res_feats["sift"]["Left"],
        "Right": dev_base["sift"]["Right"] + res_feats["sift"]["Right"],
    }
    views = {**dev_base["views"], **res_feats["views"]}

    print(f"\nFitting all classifiers strictly on {len(dev)} development coins (SEED={SEED}); scoring once on {len(held)} reserved coins...", flush=True)

    # 1. V12_LOCKED & V16_DINO_FIXED_50 (exact gupta_finalization.py specification)
    global_models, vocab, desc_count, arrays = v12.fit_global_models(deep, texture, sift, y, dev, rulers, SEED)
    global_scores = v12.fused_global_scores(global_models, arrays, held, rulers)

    chest_prior, chest_n, chest_resnet_vecs = v12.local_part(
        ids, mapping, manual, "chestplate", dev, resnet, transform_224, device, args.batch_size
    )
    chest_scores = svm_score(chest_resnet_vecs, y, dev, held, SEED)
    v12_locked_scores = 0.80 * global_scores + 0.20 * chest_scores

    s14_cls_scores = svm_score(dino_s14_pair, y, dev, held, SEED)
    v16_scores = 0.50 * v12_locked_scores + 0.50 * s14_cls_scores

    # 2. V18_H_TRI_DINO_SBL_50 & V18_J_FULL_BALANCED_HYBRID (exact weights from development V18)
    deep_rot5_scores = svm_score(deep_rot5, y, dev, held, SEED)
    tex_scores = v12.vector_scores(global_models["T"], arrays["T"], held, rulers, "T")
    mot_scores = v12.vector_scores(global_models["M"], arrays["M"], held, rulers, "M")
    v12_rot5_scores = 0.80 * (0.35 * deep_rot5_scores + 0.35 * tex_scores + 0.30 * mot_scores) + 0.20 * chest_scores

    s14_rot5_scores = svm_score(s14_rot5_dense, y, dev, held, SEED)
    b14_rot5_scores = svm_score(b14_rot5_pair, y, dev, held, SEED)
    l14_rot5_scores = svm_score(l14_rot5_dense, y, dev, held, SEED)
    cnx_rot5_scores = svm_score(cnx_rot5, y, dev, held, SEED)
    micro_scores = svm_score(micro_metal, y, dev, held, SEED)

    bow_prior, bow_n = v11.geometry_prior(manual["bow"], dev, ids)
    legend_box = v18.derive_underarm_legend_box(chest_prior, bow_prior)
    legend_b14 = v18.extract_roi_b14_dense(ids, views, "Left", legend_box, dino_b14, device, args.batch_size)
    chest_b14 = v18.extract_roi_b14_dense(ids, views, "Left", chest_prior, dino_b14, device, args.batch_size)
    roi_concat = normalize(np.concatenate([legend_b14, chest_b14], axis=1), norm="l2", axis=1).astype(np.float32)
    roi_scores = svm_score(roi_concat, y, dev, held, SEED)

    runtime.current().check_dimensions(
        len(ids), dinov2_vits14=s14_rot5_dense, dinov2_vitb14_reg=b14_rot5_pair, dinov2_vitl14_reg=l14_rot5_dense,
        resnet50=deep_rot5, convnext_base=cnx_rot5, fan_lbp=texture, spatial_rootsift=arrays["M"],
        surface_texture_chromaticity=micro_metal, chestplate_resnet50=chest_resnet_vecs,
        chestplate_corridor_transformer=roi_concat,
    )

    tri_dino = 0.25 * s14_rot5_scores + 0.40 * b14_rot5_scores + 0.35 * l14_rot5_scores
    v18_h_scores = 0.42 * v12_rot5_scores + 0.58 * tri_dino

    domain_plus_metal = 0.20 * deep_rot5_scores + 0.20 * cnx_rot5_scores + 0.22 * tex_scores + 0.18 * mot_scores + 0.20 * micro_scores
    anat_roi = 0.55 * chest_scores + 0.45 * roi_scores
    v18_j_scores = 0.50 * tri_dino + 0.35 * domain_plus_metal + 0.15 * anat_roi

    score_map = {
        "V12_LOCKED": v12_locked_scores,
        "V16_DINO_FIXED_50": v16_scores,
        "V18_H_TRI_DINO_SBL_50": v18_h_scores,
        "V18_J_FULL_BALANCED_HYBRID": v18_j_scores,
    }

    rows, predictions, class_rows, bootstrap = [], [], [], {}
    for name in EVAL_PROFILES:
        sc = score_map[name]
        correct_cnt = int(np.sum(np.argmax(sc, axis=1) == y[held]))
        top3_cnt = int(np.sum(np.any(np.argsort(-sc, axis=1)[:, :3] == y[held][:, None], axis=1)))
        wilson = fin.wilson_interval(correct_cnt, len(held))
        met = fin.evaluation_metrics(y[held], sc, rulers)
        rows.append({
            "profile": name,
            "correct_top1": correct_cnt,
            "correct_top3": top3_cnt,
            **met,
            "accuracy_wilson_95_low": wilson[0],
            "accuracy_wilson_95_high": wilson[1],
        })
        predictions.extend(fin.rows_for_predictions(name, ids, held, y, sc, rulers))
        class_rows.extend(fin.per_class_rows(name, y[held], sc, rulers))
        bootstrap[name] = fin.stratified_bootstrap(y[held], sc, rulers, replicates=args.bootstrap, seed=SEED)
        cm = confusion_matrix(y[held], sc.argmax(axis=1), labels=np.arange(len(rulers)))
        pd.DataFrame(cm, index=rulers, columns=rulers).to_csv(out / f"confusion_matrix_{name}.csv", encoding="utf-8")

    v18.csv_write(out / "metrics.csv", rows)
    v18.csv_write(out / "predictions.csv", predictions)
    v18.csv_write(out / "per_ruler_metrics.csv", class_rows)
    v18.json_write(out / "metrics.json", {
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "split_sha256": split["split_sha256"],
        "dev_training_count": int(len(dev)),
        "holdout_count": int(len(held)),
        "metrics": rows,
        "bootstrap_percentile_intervals": bootstrap,
        "chest_prior_xyxy": [float(v) for v in chest_prior],
        "legend_box_xyxy": [float(v) for v in legend_box],
        "caveat": "Reproduction of the previously examined internal reserve. V18-H and V18-J weights were fixed from grouped development evaluation.",
    })

    runtime.current().report()
    print("\n=== 97-SPECIMEN INTERNAL RESERVE EVALUATION ===", flush=True)
    df_out = pd.DataFrame(rows)[
        ["profile", "macro_f1_present_classes", "macro_f1_all18", "balanced_accuracy_present_classes", "accuracy", "correct_top1", "top3_accuracy", "correct_top3"]
    ]
    print(df_out.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)


if __name__ == "__main__":
    raise SystemExit("Run python reproduce.py evaluate-reserve with explicit acknowledgement")
