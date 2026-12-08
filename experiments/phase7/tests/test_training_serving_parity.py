"""Regression checks for the extractor-only Phase 7 dataset."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from experiments.phase7.training.build_parity_dataset import SPLITS, build_dataset
from src.features import FEATURE_NAMES


class TrainingServingParityTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.inputs = self.root / "splits"
        self.inputs.mkdir()
        self.output = self.root / "rebuilt"

    def write_split(self, split, rows):
        with (self.inputs / f"{split}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["url", "label", "source_dataset", *reversed(FEATURE_NAMES)])
            for url, label in rows:
                writer.writerow([url, label, "fixture", *([-1] * len(FEATURE_NAMES))])

    def test_rebuilt_features_match_normal_inference(self):
        from src import predict

        valid = (
            ("https://example.com/a/b?x=one&y=2", 1),
            ("https://bücher.example/path#section", 0),
            ("http://[2001:db8::1]:8080/path", 1),
        )
        invalid = "https://example.invalid:99999/"
        self.write_split("train", [*valid, (invalid, 0), ("", 1), (valid[0][0], 3)])
        self.write_split("val", [("https://staff.example.org/", 1)])
        self.write_split("internal_test", [("https://site.example.net/", 0)])

        manifest = build_dataset(self.inputs, self.output)
        self.assertEqual(manifest, json.loads((self.output / "manifest.json").read_text()))
        self.assertEqual(manifest["feature_names"], FEATURE_NAMES)
        self.assertEqual(manifest["splits"]["train"]["class_counts"], {"0": 1, "1": 2})
        self.assertEqual(
            manifest["splits"]["train"]["rejected_rows_by_reason"],
            {"invalid_label": 1, "invalid_url": 2},
        )
        self.assertTrue(all(
            count == 0
            for pair in manifest["registered_domain_audit"]["pairwise_overlap_counts"].values()
            for count in pair.values()
        ))

        model = Mock()
        model.classes_ = np.array([0, 1])
        model.predict_proba.return_value = np.array([[0.2, 0.8]])
        with patch.object(predict, "load_model_and_explainer", return_value=(model, None)), \
                patch.object(predict, "compute_shap_explanation", side_effect=RuntimeError):
            for split in SPLITS:
                frame = pd.read_csv(self.output / f"{split}.csv", float_precision="round_trip")
                self.assertEqual(list(frame.columns[1:1 + len(FEATURE_NAMES)]), FEATURE_NAMES)
                for row, url in enumerate(frame["url"]):
                    with self.subTest(split=split, url=url):
                        served = predict.analyze_url(url)["features_df"]
                        pd.testing.assert_frame_equal(
                            served, frame[FEATURE_NAMES].iloc[[row]].reset_index(drop=True),
                            check_dtype=False, check_exact=True,
                        )
                        pd.testing.assert_frame_equal(
                            served, model.predict_proba.call_args.args[0]
                        )
                if split == "train":
                    self.assertEqual(list(zip(frame["url"], frame["label"])), list(valid))
            with self.assertRaisesRegex(ValueError, "Invalid URL port"):
                predict.analyze_url(invalid)
            with self.assertRaisesRegex(ValueError, "URL cannot be empty"):
                predict.analyze_url("")

    def test_domain_overlap_prevents_publication(self):
        self.write_split("train", [("https://login.example.co.uk/", 1)])
        self.write_split("val", [("https://shop.example.co.uk/path", 0)])
        self.write_split("internal_test", [("https://site.example.net/", 0)])

        with self.assertRaisesRegex(ValueError, "Registered-domain overlap between train/val"):
            build_dataset(self.inputs, self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
