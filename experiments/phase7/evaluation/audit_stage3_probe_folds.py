"""Issue #29: reproduce the M6.5 fold partition without models or predictions.

Run from the repository root:
  python -m experiments.phase7.evaluation.audit_stage3_probe_folds --output /path/to/new.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn

from experiments.phase7.evaluation.stage3_probe_folds import build_probe_folds, digest_json
from src.psl_snapshot import extract_psl_registered_domain, get_psl_snapshot_metadata

ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = "experiments/phase7/external/datasets/m5_1_qualified_benchmark.csv"
HISTORICAL = "experiments/phase7/reports/m6_stage3_attribution_disentanglement.json"
LOCKS = {
    BENCHMARK: "f6cdbf797b683d6c82d7b5c72c6ddf35aba7cbb448edafc2d68e67e26695fc88",
    HISTORICAL: "ab9f050227fb6c8db3a6eaaf5434ad929b56982046a79cf4ef25ddd6b65af909",
    "experiments/phase7/reports/m6_stage3_execution_report.md": "c3cd3b296cfa2a9ea25979bc142ed9d58fb752f8ed8d8fde333f3c5a39dbaaa1",
    "experiments/phase7/reports/m6_stage3_multi_benchmark_generalisation.json": "351c8578be9f77833a15305077079b426d3678c8bf029c11c1db5bd405892c2f",
    "experiments/phase7/reports/m6_stage3_stratified_sector_analysis.json": "894964be083ab3a102803fb5f59c23cafaae676c443dea9fea5af23eb3ff70ec",
    "src/psl_snapshot.py": "b0d5cb93643a1740416c591fcd0d7c0ba4dc2f044bd05378bfa990e4e5cbb555",
    "src/psl_snapshot_rules.txt": "45856706cbf240e0f4582c26b33df40c07da54717267815ef08477e974e11755",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_locks():
    for path, expected in LOCKS.items():
        if sha(ROOT / path) != expected:
            raise RuntimeError(f"Frozen fold audit input mismatch: {path}")


def build_report():
    check_locks()
    benchmark = pd.read_csv(ROOT / BENCHMARK, usecols=["url", "label"])
    y = benchmark["label"].to_numpy()
    groups = benchmark["url"].map(extract_psl_registered_domain).to_numpy()
    _, folds = build_probe_folds(y, groups, min_class_count=10)

    historical = json.loads((ROOT / HISTORICAL).read_text(encoding="utf-8"))
    old = historical["factor_b_domain_grouped_lexical_probe"]["fold_diagnostics"]
    matches = len(old) == len(folds) and all(
        all(new.get(key) == value for key, value in prior.items())
        for new, prior in zip(folds, old)
    )
    report = {
        "schema_version": 1,
        "issue": 29,
        "classification": "DIAGNOSTIC_FOLD_PARTITION_ONLY",
        "limitations": "No model fit, prediction, retrieval or causal inference. Historical aggregate counts are compared; identical historical row membership cannot be established because it was not recorded. Domain independence is conditional on the frozen curated PSL subset, not the full PSL.",
        "input_sha256": LOCKS,
        "implementation_sha256": {
            str(Path(__file__).relative_to(ROOT)): sha(Path(__file__)),
            "experiments/phase7/evaluation/stage3_probe_folds.py": sha(ROOT / "experiments/phase7/evaluation/stage3_probe_folds.py"),
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "splitter": {"name": "StratifiedGroupKFold", "n_splits": 5, "shuffle": True, "random_state": 42, "min_class_count": 10},
        "domain_resolver": get_psl_snapshot_metadata(),
        "row_count": len(y),
        "class_counts": {"phishing_0": int(np.sum(y == 0)), "legitimate_1": int(np.sum(y == 1))},
        "unique_domains": len(set(groups)),
        "ordered_labels_and_groups_sha256": digest_json([[int(label), domain] for label, domain in zip(y, groups)]),
        "digest_encoding": "SHA-256 compact ASCII JSON arrays, no trailing newline; row indices are sorted, zero-based CSV data positions; domain lists are sorted unique resolver results.",
        "all_rows_validated_once": True,
        "all_domains_validated_once": True,
        "historical_fold_counts_match": matches,
        "folds": folds,
    }
    check_locks()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_report()
    # Exclusive creation protects even an explicitly supplied historical path.
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(f"Checked {len(report['folds'])} folds, historical counts match: {report['historical_fold_counts_match']}")


if __name__ == "__main__":
    main()
