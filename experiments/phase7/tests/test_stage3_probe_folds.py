"""Issue #29 reproducibility and historical output protection."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import sklearn

from experiments.phase7.evaluation import audit_stage3_probe_folds as audit
from experiments.phase7.evaluation import evaluate_multi_benchmark_generalisation as evaluation
from experiments.phase7.evaluation.m6_diagnostics_utils import evaluate_lexical_probe_oof
from experiments.phase7.evaluation.stage3_probe_folds import build_probe_folds, digest_json
from src.psl_snapshot import extract_psl_registered_domain


class TestStage3ProbeFolds(unittest.TestCase):
    def setUp(self):
        self.labels = np.tile([0, 1], 10)
        self.groups = np.repeat([f"group{i}.example" for i in range(10)], 2)

    def test_deterministic_balanced_disjoint_folds(self):
        splits, folds = build_probe_folds(self.labels, self.groups)
        _, repeated = build_probe_folds(self.labels, self.groups)
        self.assertEqual(folds, repeated)
        self.assertEqual(sorted(np.concatenate([val for _, val in splits]).tolist()), list(range(20)))
        for (train, val), evidence in zip(splits, folds):
            self.assertFalse(set(self.groups[train]) & set(self.groups[val]))
            self.assertEqual(evidence["train_legitimate_count"], 8)
            self.assertEqual(evidence["train_phishing_count"], 8)
            self.assertEqual(evidence["val_legitimate_count"], 2)
            self.assertEqual(evidence["val_phishing_count"], 2)
            self.assertEqual(evidence["domain_leakage"], 0)
            self.assertEqual(evidence["val_row_indices_sha256"], digest_json(sorted(val.tolist())))

    def test_rejects_missing_groups_and_missing_class(self):
        groups = self.groups.copy()
        groups[0] = ""
        with self.assertRaisesRegex(ValueError, "Missing registered domain"):
            build_probe_folds(self.labels, groups)
        with self.assertRaisesRegex(ValueError, "Expected both labels"):
            build_probe_folds(np.zeros(20), self.groups)

    def test_rejects_leaking_split(self):
        # Rows 0 and 1 share a domain; put them on opposite sides.
        with patch.object(StratifiedGroupKFold, "split", return_value=iter([
            (np.arange(1, 20), np.array([0]))
        ])):
            with self.assertRaisesRegex(ValueError, "Domain leakage"):
                build_probe_folds(self.labels, self.groups)

    def test_rejects_repeated_validation_groups(self):
        with patch.object(StratifiedGroupKFold, "split", return_value=iter([
            (np.arange(4, 20), np.arange(4)),
            (np.arange(4, 20), np.arange(4)),
        ])):
            with self.assertRaisesRegex(ValueError, "Domain leakage"):
                build_probe_folds(self.labels, self.groups)

    def test_rejects_incomplete_oof_coverage(self):
        with patch.object(StratifiedGroupKFold, "split", return_value=iter([
            (np.arange(4, 20), np.arange(4))
        ])):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                build_probe_folds(self.labels, self.groups)

    def test_diagnostic_fit_uses_checked_folds(self):
        X = np.column_stack((self.labels, np.arange(len(self.labels))))
        result = evaluate_lexical_probe_oof(X, self.labels, self.groups)
        self.assertEqual(result["classification"], "DIAGNOSTIC_ONLY_STATISTICAL_FIT")
        self.assertEqual(result["fold_diagnostics"], build_probe_folds(self.labels, self.groups)[1])

    def test_real_benchmark_independent_recomputation(self):
        report = audit.build_report()
        frame = pd.read_csv(audit.ROOT / audit.BENCHMARK, usecols=["url", "label"])
        labels = frame.label.to_numpy()
        domains = frame.url.map(extract_psl_registered_domain).to_numpy()
        independent_splits = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
            np.zeros((len(labels), 1)), labels, domains
        )
        seen = []
        for (train, val), fold in zip(independent_splits, report["folds"]):
            seen.extend(val.tolist())
            self.assertTrue(set(domains[train]).isdisjoint(domains[val]))
            self.assertEqual(fold["val_phishing_count"], int(np.sum(labels[val] == 0)))
            self.assertEqual(fold["train_legitimate_count"], int(np.sum(labels[train] == 1)))
            self.assertEqual(fold["val_domains_sha256"], digest_json(sorted(set(domains[val]))))
        self.assertEqual(sorted(seen), list(range(len(labels))))
        self.assertEqual(report["row_count"], 1300)
        self.assertEqual(report["unique_domains"], 809)
        self.assertTrue(report["all_rows_validated_once"])
        self.assertTrue(report["all_domains_validated_once"])
        committed = json.loads((audit.ROOT / "experiments/phase7/reports/m6_stage3_fold_diagnostics_issue29.json").read_text())
        # Split implementation can change between sklearn versions. Compare
        # exact membership only under the recorded splitter/runtime versions.
        if (sklearn.__version__ == committed["runtime"]["scikit_learn"]
                and np.__version__ == committed["runtime"]["numpy"]):
            self.assertEqual(report["folds"], committed["folds"])
            self.assertTrue(report["historical_fold_counts_match"])

    def test_existing_output_rejected_before_model_loading(self):
        with TemporaryDirectory() as temp, patch.object(evaluation, "load_model") as load:
            with self.assertRaises(FileExistsError):
                evaluation.main(Path(temp))
            load.assert_not_called()

    def test_postflight_failure_prevents_writing_replay_outputs(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / "new"
            with patch.multiple(
                evaluation,
                verify_preflight_integrity=lambda: {"features_src": "test"},
                audit_domain_overlap=lambda: {},
                load_model=lambda _: None,
                load_or_build_features=lambda *a, **kw: pd.DataFrame(),
                run_m6_4_stratified_sector_evaluation=lambda *a: {},
                run_m6_5_attribution_disentanglement=lambda *a: {},
                run_m6_6_multi_benchmark_evaluation=lambda *a, **kw: {},
                run_m6_7_bayesian_reliability=lambda *a: {},
                verify_postflight_integrity=lambda _: (_ for _ in ()).throw(RuntimeError("modified")),
            ), patch.object(evaluation.pd, "read_csv", return_value=pd.DataFrame({"url": []})):
                with self.assertRaisesRegex(RuntimeError, "modified"):
                    evaluation.main(output)
                self.assertFalse(output.exists())

    def test_historical_assets_are_frozen(self):
        audit.check_locks()
        self.assertEqual(evaluation.compute_sha256(evaluation.E0_MODEL_PATH), evaluation.EXPECTED_E0_SHA)
        self.assertEqual(evaluation.compute_sha256(evaluation.E4_MODEL_PATH), evaluation.EXPECTED_E4_SHA)
        self.assertEqual(evaluation.compute_sha256(evaluation.FEATURES_SRC_PATH), evaluation.EXPECTED_FEATURES_SRC_SHA)
