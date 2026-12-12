import importlib
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from reprolib import data, runtime
from reprolib.files import (
    FEATURES, REFERENCE, ROOT, SEEDS, SIDES, V18J, add_historical_imports, load_json,
    read_csv, within, writable,
)
from reprolib.protocol import development_folds, fold_manifest
from reprolib.results import aggregate, verify_reference

add_historical_imports()
import preprocessing_integration as p0
import v11_part_ablation as v11
import v17_research as v17
import v18_research as v18


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split, cls.source = data.source_evidence()
        cls.folds = fold_manifest()

    def test_imports_and_syntax(self):
        directories = (ROOT, FEATURES, ROOT / "Image Processing", ROOT / "Image Processing" / "src",
                       ROOT / "reprolib", ROOT / "tests")
        for path in (p for directory in directories for p in directory.glob("*.py")):
            compile(path.read_bytes(), path.name, "exec")
        for name in ("pipeline_v2", "classification_ablation", "head_detector_v2",
                     "v18_multiscale_pyramid", "v18_holdout_evaluation"):
            self.assertIsNotNone(importlib.import_module(name))
        self.assertNotIn(None, runtime.versions().values())

    def test_dataset_counts_labels_ids_and_annotations(self):
        self.assertEqual(len(self.source), 1014)
        self.assertEqual(len(self.split["development_ids"]), 410)
        self.assertEqual(len(self.split["reserved_ids"]), 97)
        labels = {key: record["ruler"] for key, record in self.split["specimens"].items()}
        self.assertEqual(len(set(labels.values())), 18)
        manual, files = v11.load_manual_annotations(list(labels), labels)
        checked = data.check_annotations(self.split)
        self.assertEqual(sum(len(x) for x in manual.values()), 760)
        for part, path in files.items():
            self.assertEqual(within(ROOT, checked[part]["path"]), path)
        for (sid, side), row in self.source.items():
            self.assertEqual(row["ruler"], labels[sid])
            self.assertIn(side, SIDES)
            self.assertEqual(row["observed_local_rgb_sha256"], row["portable_rgb_sha256"])

    def test_fold_membership_and_group_boundaries(self):
        ids = self.split["development_ids"]
        groups, by_id, _ = v17.regions_from_frozen_split(self.split, ids)
        labels_by_id = {sid: self.split["specimens"][sid]["ruler"] for sid in ids}
        labels = sorted(set(labels_by_id.values()))
        y = np.array([labels.index(labels_by_id[sid]) for sid in ids])
        self.assertEqual(len(groups), 405)
        for seed in SEEDS:
            historical = v17.grouped_two_fold_split(y, ids, groups, seed)
            for fold, ((train, val), (expected_train, expected_val)) in enumerate(zip(development_folds(ids, seed), historical), 1):
                np.testing.assert_array_equal(train, expected_train)
                np.testing.assert_array_equal(val, expected_val)
                train_ids, val_ids = [{ids[i] for i in idx} for idx in (train, val)]
                self.assertEqual(len(train_ids), 205)
                self.assertEqual(len(val_ids), 205)
                self.assertFalse(train_ids & val_ids)
                self.assertFalse({by_id[s] for s in train_ids} & {by_id[s] for s in val_ids})
                self.assertFalse((train_ids | val_ids) & set(self.split["reserved_ids"]))
                self.assertEqual(train_ids, set(self.folds[seed, fold]["training"]))

    def test_training_only_vocabulary_fitting(self):
        train = np.full((64, 128), 1., dtype=np.float32)
        validation = np.full((64, 128), 19., dtype=np.float32)
        both = {side: [(train, None), (validation, None)] for side in SIDES}
        with patch.object(p0, "MiniBatchKMeans") as constructor:
            _, count = p0.fit_vocabulary(both, [0], 1101)
            fit_data = constructor.return_value.fit.call_args.args[0]
        self.assertEqual(count, 128)
        self.assertTrue(np.all(fit_data == 1))
        self.assertEqual(constructor.call_args.kwargs["random_state"], 1101)

    def test_training_only_anatomical_geometry(self):
        ids = [str(n) for n in range(22)]
        boxes = {sid: np.array([17, 23, 53, 67]) for sid in ids}
        train = np.arange(11)
        prior, count = v11.geometry_prior(boxes, train, ids)
        moved = {**boxes, **{sid: np.array([80, 80, 110, 110]) for sid in ids[11:]}}
        second, second_count = v11.geometry_prior(moved, train, ids)
        self.assertEqual(count, second_count)
        np.testing.assert_array_equal(prior, second)
        np.testing.assert_array_equal(v18.derive_underarm_legend_box(prior, prior),
                                      v18.derive_underarm_legend_box(second, second))

    def test_feature_dimensions_weights_and_svm(self):
        method = load_json(ROOT / "method.json")
        dims = method["representation_dimensions"]
        self.assertEqual(sum(dims.values()), 36966)
        self.assertEqual(len(dims), 10)
        rgb = np.arange(128*128*3, dtype=np.uint8).reshape(128, 128, 3)
        self.assertEqual(p0.fan_lbp(rgb).size*2, dims["fan_lbp"])
        self.assertEqual(v18._single_micro_metallic(rgb).size*2, dims["surface_texture_chromaticity"])
        self.assertEqual(method["fusion"]["transformer"], dict(dinov2_vits14=.25, dinov2_vitb14_reg=.40, dinov2_vitl14_reg=.35))
        self.assertEqual(tuple(method["fusion"]["domain"].values()), (.20, .20, .22, .18, .20))
        self.assertEqual(tuple(method["fusion"]["anatomical"].values()), (.55, .45))
        self.assertEqual(tuple(method["fusion"]["final"].values()), (.50, .35, .15))
        self.assertEqual(tuple(method["dense_transformer"]["rotations_degrees"]), v18.ROTATION_ANGLES)
        with patch.object(p0, "LinearSVC") as constructor:
            p0.fit_svm(np.arange(8).reshape(4, 2), np.array([0, 1, 0, 1]), np.array([0, 1]), 1101)
            self.assertEqual(constructor.call_args.kwargs,
                             dict(C=1., class_weight="balanced", dual=True, max_iter=50000, random_state=1101))
            self.assertEqual(len(constructor.return_value.fit.call_args.args[0]), 2)

    def test_score_standardisation(self):
        scores = np.array([list(range(18)), [4] * 18])
        model = SimpleNamespace(decision_function=lambda matrix: scores)
        values = p0.normalized_scores(model, np.zeros((2, 3)), [0, 1])
        np.testing.assert_allclose(values.mean(axis=1), [0., 0.], atol=1e-15)
        np.testing.assert_allclose(values.std(axis=1), [1., 0.], atol=1e-15)

    def test_cache_disabling_and_invalidation(self):
        ids = ["a", "b"]
        views = {(sid, side): np.zeros((2, 2, 3), dtype=np.uint8) for sid in ids for side in SIDES}
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder) / "feature_cache"
            mock_run = SimpleNamespace(cache=cache, sources={"dinov2_revision": "v1"},
                                       checkpoints={"weights": "w1"}, code="code1",
                                       scientific_config={"rotations": [0, 6]}, device=torch.device("cpu"))
            arrays = {"features": np.zeros((2, 4), dtype=np.float32)}
            with patch.object(runtime, "ACTIVE", mock_run):
                path, token = runtime.feature_path(False, "fold", ids, views, {}, {})
                runtime.write_features(path, token, ids, arrays)
                self.assertIsNone(runtime.read_features(path, token, ids))
                self.assertFalse(cache.exists())
                params = {"training_ids": ["a"], "box": [0.1, 0.2]}
                model = {"weight": "state1"}
                path, token = runtime.feature_path(True, "fold", ids, views, model, params)
                runtime.write_features(path, token, ids, arrays)
                np.testing.assert_array_equal(runtime.read_features(path, token, ids)["features"], arrays["features"])
                _, disabled = runtime.feature_path(False, "fold", ids, views, model, params)
                self.assertIsNone(disabled)
                changed_views = {**views, ("b", "Right"): np.ones((2, 2, 3), dtype=np.uint8)}
                for changed in [(ids[::-1], views, model, params), (ids, changed_views, model, params),
                                (ids, views, {"weight": "state2"}, params),
                                (ids, views, model, {**params, "training_ids": ["b"]}),
                                (ids, views, model, {**params, "box": [0.1, 0.3]})]:
                    self.assertNotEqual(token, runtime.cache_token(*changed))
                mock_run.code = "code2"
                self.assertNotEqual(token, runtime.cache_token(ids, views, model, params))

    def test_metric_conventions_and_reference_aggregation(self):
        labels = ["a", "b", "c"]
        rows = [{"ruler": "a", "predicted_ruler": "a"}, {"ruler": "b", "predicted_ruler": "a"}]
        metrics, categories, matrix = aggregate(rows, labels)
        self.assertAlmostEqual(metrics["macro_f1"], 2/9)
        self.assertAlmostEqual(metrics["macro_f1_present_classes"], 1/3)
        self.assertEqual(categories[2]["support"], 0)
        self.assertEqual(int(matrix.sum()), 2)
        with tempfile.TemporaryDirectory() as directory:
            report = verify_reference(Path(directory))
        self.assertAlmostEqual(report["v18j_development"]["macro_f1_mean"], .5051828907199022)
        self.assertEqual(report["v18j_reserve"]["correct_top1"], 74)
        self.assertEqual(report["v18j_reserve"]["correct_top3"], 91)
        rows = read_csv(REFERENCE / "evaluation_v2" / "test_predictions.csv")
        selected = [r for r in rows if r["profile"] == V18J]
        self.assertEqual(len(selected), 2050)
        self.assertEqual(len({r["specimen_id"] for r in selected}), 410)

    def test_output_isolation_and_paths(self):
        for path in (ROOT, ROOT.parent, FEATURES, REFERENCE / "evaluation_v2"):
            with self.assertRaises(ValueError):
                writable(path)
        for path in ("../../frozen.json", "/outside.csv", "C:/other.csv", "bad\\path.csv"):
            with self.assertRaises(ValueError):
                within(ROOT, path)
        self.assertEqual(within(ROOT, "Image Processing/pipeline_v2.py").name, "pipeline_v2.py")
        self.assertEqual(writable(ROOT / "generated" / "run"), ROOT / "generated" / "run")

    @unittest.skipUnless(os.environ.get("GUPTA_TEST_RAW") and os.environ.get("GUPTA_TEST_PREPARED"),
                         "Provide independent TIFF and prepared-image directories")
    def test_real_data_verification(self):
        raw, prepared = [Path(os.environ[key]) for key in ("GUPTA_TEST_RAW", "GUPTA_TEST_PREPARED")]
        report = data.verify(raw, prepared)
        status = report["decoded_views_by_status"]
        self.assertEqual(report["tiffs_verified"], 507)
        self.assertEqual(status.get("exact_file_bytes", 0) + status.get("decoded_pixels_match", 0), 1014)


if __name__ == "__main__":
    unittest.main()

