"""Regression checks for complete comparisons and prepared variant integrity."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from reprolib import data, results
from reprolib.files import REFERENCE, SPLIT_SHA, read_csv, sha_file, write_csv, write_json

ABLATION = "evaluate-image-ablation"
REFERENCE_ABLATION = REFERENCE / "image_classification_ablation"


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.stage = self.root / "runs" / ABLATION
        self.tables = self.stage / "results"
        self.tables.mkdir(parents=True)
        for name in ("fold_metrics.csv", "summary_metrics.csv"):
            shutil.copyfile(REFERENCE_ABLATION / name, self.tables / name)
        write_json(self.stage / "execution_provenance.json", {})

    def compare(self):
        return results.compare_results(self.root / "runs", self.root / "comparison", stages=(ABLATION,))

    def test_complete_metric_only_comparison(self):
        report = self.compare()
        self.assertEqual(report["exit_code"], 0)
        self.assertEqual(report["experiments"][ABLATION]["status"], "METRICS_MATCH_PREDICTIONS_UNAVAILABLE")

    def test_modified_metric_only_experiment_fails(self):
        table = self.tables / "summary_metrics.csv"
        rows = read_csv(table)
        rows[0]["macro_f1_mean"] = str(float(rows[0]["macro_f1_mean"]) + .01)
        write_csv(table, rows)
        report = self.compare()
        self.assertEqual(report["exit_code"], 3)
        self.assertEqual(report["prediction_disagreements"], 0)
        self.assertEqual(report["metric_disagreements"], 1)

    def test_missing_and_additional_metric_rows_fail(self):
        table = self.tables / "fold_metrics.csv"
        first, *rows = read_csv(table)
        write_csv(table, [*rows, dict(first, seed="999")])
        report = self.compare()
        self.assertEqual(report["exit_code"], 4)
        details = report["experiments"][ABLATION]["metric_tables"]["fold_metrics.csv"]
        self.assertEqual(len(details["missing_rows"]), 1)
        self.assertEqual(len(details["additional_rows"]), 1)

    def test_missing_and_unexpected_variants_fail(self):
        for table in self.tables.glob("*.csv"):
            rows = [dict(r, variant="UNEXPECTED") if r["variant"] == "RAW_RGB" else r for r in read_csv(table)]
            write_csv(table, rows)
        report = self.compare()
        self.assertEqual(report["exit_code"], 4)
        experiment = report["experiments"][ABLATION]
        self.assertEqual(experiment["missing_variants"], ["RAW_RGB"])
        self.assertEqual(experiment["unexpected_variants"], ["UNEXPECTED"])

    def test_missing_metric_table_is_reported(self):
        (self.tables / "fold_metrics.csv").unlink()
        report = self.compare()
        self.assertEqual(report["exit_code"], 4)
        self.assertIn({"side": "generated", "record": "fold_metrics.csv", "issue": "missing_required_output"},
                      report["experiments"][ABLATION]["output_issues"])

    def test_missing_prediction_file_and_missing_fields_are_reported(self):
        stage = "evaluate-stage2"
        directory = self.root / "runs" / stage
        (directory / "results").mkdir(parents=True)
        ref = REFERENCE / "evaluation_v2"
        for name in ("fold_metrics.csv", "summary_metrics.csv", "per_ruler_metrics.csv"):
            shutil.copyfile(ref / name, directory / "results" / name)
        write_json(directory / "execution_provenance.json", {})
        report = results.compare_results(self.root / "runs", self.root / "comparison", stages=(stage,))
        self.assertEqual(report["exit_code"], 4)
        self.assertEqual(report["experiments"][stage]["missing_prediction_evidence"][0]["record"], "test_predictions.csv")
        old = {("P", "1", "1", "S"): dict(ruler="A", predicted_ruler="A", top3_rulers="A | B | C")}
        new = {("P", "1", "1", "S"): dict(ruler="A", predicted_ruler="A")}
        details, _ = results.compare_predictions(stage, old, new, "ruler", ordered_top3=True)
        self.assertEqual(details["missing_prediction_fields"][0]["missing_fields"]["generated"], ["top3_rulers"])


class PreparedVariantTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = {}
        rows = []
        for side in ("Left", "Right"):
            relative = f"variants/GRAY/{side}/sample.png"
            path = self.root / relative
            path.parent.mkdir(parents=True)
            Image.new("RGB", (2, 2), "white").save(path)
            self.manifest["sample", side, "GRAY"] = {"width": "2", "height": "2", "output_relative_path": relative}
            rgb, png = data.image_fingerprints(path, 2, 2)
            rows.append(dict(specimen_id="sample", side=side, variant="GRAY", width=2, height=2,
                             rgb_sha256=rgb, png_sha256=png, status="regenerated_from_verified_tiff"))
        (self.root / "variant_manifest.csv").write_text("fixture", encoding="utf-8")
        write_csv(self.root / data.PREPARED_FINGERPRINTS, rows)
        variant_digest = sha_file(self.root / "variant_manifest.csv")
        write_json(self.root / data.PREPARATION_PROVENANCE, {
            "frozen_split_sha256": SPLIT_SHA, "variant_manifest_sha256": variant_digest,
            "prepared_fingerprints_sha256": sha_file(self.root / data.PREPARED_FINGERPRINTS),
            "prepared_variants": ["GRAY"],
        })
        for replacement in (patch.object(data, "VARIANT_MANIFEST_SHA", variant_digest),
                            patch.object(data, "variant_manifest", return_value=self.manifest),
                            patch.object(data, "source_evidence", return_value=({"specimens": {"sample": {}}}, {}))):
            replacement.start()
            self.addCleanup(replacement.stop)

    def test_additional_variant_verification_rejects_tampered_pixels(self):
        report = data.verify_prepared_variants(self.root, ["GRAY"])
        self.assertEqual(report["variants_verified"], {"GRAY": 2})
        self.assertEqual(report["historical_pixel_references"], [])
        Image.new("RGB", (2, 2), "black").save(self.root / "variants/GRAY/Right/sample.png")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            data.verify_prepared_variants(self.root, ["GRAY"])

    def test_wrong_realesrgan_checkpoint_is_rejected(self):
        weight = self.root / "invalid.pth"
        weight.write_bytes(b"different checkpoint bytes")
        with self.assertRaisesRegex(ValueError, "Real-ESRGAN checkpoint SHA-256"):
            data.checked_esrgan_checkpoint(weight)

