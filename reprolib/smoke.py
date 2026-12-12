"""A small, real-data smoke test of historical extraction, fitting and fusion inputs."""
from collections import defaultdict

import numpy as np

from .files import ROOT, load_json, write_json


def run_smoke(run):
    import preprocessing_integration as p0
    import v10_head_classification as v10
    import v12_multiclass_classifier as v12
    import v16_research as v16
    import v18_research as v18

    import v17_research as v17

    ids, classes, mapping, manual, y, _, _, _, _ = v17.prepare_portable()
    by_class = defaultdict(list)
    for sid, label in zip(ids, y):
        by_class[int(label)].append(sid)
    training = [members[0] for members in by_class.values()]
    validation = [members[1] for members in by_class.values()]
    # The original prior estimator needs at least ten manual training boxes.
    for sid in ids:
        if sid not in training and sid not in validation and sid in manual["chestplate"]:
            training.append(sid)
        if len(set(training) & manual["chestplate"].keys()) >= 12:
            break
    selection = training + validation
    labels_by_id = dict(zip(ids, y))
    train, test = np.arange(len(training)), np.arange(len(training), len(selection))
    labels = np.asarray([labels_by_id[sid] for sid in selection])
    model, transform = v10.setup_global_model(run.device)
    run.record_model("resnet_sha", v16.model_fingerprint(model))
    rgb = v18.load_all_rgb_views(selection, mapping)
    deep = p0.deep_features(selection, mapping, "RAW_RGB", model, transform, run.device, 8)
    sift = p0.sift_features(selection, mapping, "RAW_RGB")
    texture = p0.texture_features(selection, mapping, "RAW_RGB")
    micro = v18.extract_micro_metallic_features(selection, rgb)
    models, _, training_desc, arrays = v12.fit_global_models(deep, texture, sift, labels, train, classes, 1101)
    chest, used, region = v12.local_part(selection, mapping, manual, "chestplate", train, model, transform, run.device, 8)
    global_scores = v12.fused_global_scores(models, arrays, test, classes)
    chest_scores = p0.normalized_scores(p0.fit_svm(region, labels, train, 1101), region, test)
    final = 0.80 * global_scores + 0.20 * chest_scores
    representations = {"resnet50": deep, "fan_lbp": texture, "spatial_rootsift": arrays["M"],
                       "surface_texture_chromaticity": micro, "chestplate_resnet50": region}
    dimensions = load_json(ROOT / "method.json")["representation_dimensions"]
    if any(matrix.shape != (len(selection), dimensions[name]) or not np.isfinite(matrix).all()
           for name, matrix in representations.items()):
        raise ValueError("Smoke feature dimension or numerical check failed")
    if final.shape != (18, 18) or not np.isfinite(final).all():
        raise ValueError("Smoke classifier produced invalid scores")
    write_json(run.output / "smoke.json", {
        "specimens": len(selection), "train": train.size, "validation": test.size,
        "feature_dimensions": {k: v.shape[1] for k, v in representations.items()},
        "sift_training_descriptors": training_desc, "chestplate_training_boxes": used,
        "chestplate_prior": chest.tolist(), "score_shape": list(final.shape),
        "classification_profile": "Historical V12 comparator plus V18 surface extraction",
    })
    run.report()
    print("Smoke test passed: real image features and 18-class fit/score")

