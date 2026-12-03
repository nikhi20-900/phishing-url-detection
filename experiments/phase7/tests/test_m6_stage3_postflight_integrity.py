"""Regression tests for Phase 7 Stage 3 pre/postflight integrity parity."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.phase7.evaluation import evaluate_multi_benchmark_generalisation as evaluation


class TestStage3PostflightIntegrity(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        inputs = (
            ("E0_MODEL_PATH", "EXPECTED_E0_SHA"),
            ("E4_MODEL_PATH", "EXPECTED_E4_SHA"),
            ("TRAIN_SPLIT_PATH", "EXPECTED_TRAIN_SHA"),
            ("INTERNAL_TEST_PATH", "EXPECTED_INTERNAL_TEST_SHA"),
            ("HISTORICAL_EXT_PATH", "EXPECTED_HISTORICAL_EXT_SHA"),
            ("M5_1_BENCHMARK_PATH", "EXPECTED_M5_1_BENCHMARK_SHA"),
            ("FEATURES_SRC_PATH", "EXPECTED_FEATURES_SRC_SHA"),
        )
        replacements = {}
        for path_name, digest_name in inputs:
            fixture = Path(temporary.name) / path_name
            fixture.write_bytes(path_name.encode("ascii"))
            replacements[path_name] = fixture
            replacements[digest_name] = evaluation.compute_sha256(fixture)
        patches = patch.multiple(evaluation, **replacements)
        patches.start()
        self.addCleanup(patches.stop)
        self.preflight = evaluation.verify_preflight_integrity()

    def test_postflight_accepts_unchanged_feature_extractor(self):
        evaluation.verify_postflight_integrity(self.preflight)

    def test_postflight_rejects_feature_extractor_changed_after_preflight(self):
        evaluation.FEATURES_SRC_PATH.write_bytes(b"changed extractor source")
        with self.assertRaisesRegex(RuntimeError, r"features\.py modified during execution"):
            evaluation.verify_postflight_integrity(self.preflight)
