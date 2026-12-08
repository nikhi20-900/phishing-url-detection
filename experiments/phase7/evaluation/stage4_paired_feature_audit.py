"""Read-only comparison of frozen E4 on paired PhiUSIIL internal-test features.

Run with the repository root and a new output directory as arguments.
Only aggregate results are written, outside the repository.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning

GATE = 0.75
MODEL = "models/phase7_candidates/rf_augmented_e4.joblib"
CONTROL = "models/random_forest_model.joblib"
HOLDOUT = "experiments/phase7/datasets/splits/internal_test.csv"
EXTRACTOR = "src/features.py"
HISTORICAL = "experiments/phase7/reports/m6_stage3_multi_benchmark_generalisation.json"
HISTORICAL_MD = "experiments/phase7/reports/m6_stage3_execution_report.md"
LOCKS = {
    CONTROL: "95f09ddc7bda88bad29cf8329a5ee83f74079da24d4e916427e95524d02f39bb",
    MODEL: "0f872c0fa3d7f6bedfb5ed922355bb121f9c80d9bd2f991ad1cbb46be08c6f1b",
    HOLDOUT: "ce004e9d8e65ea8c09175d904d4a5fee0442acc4b127af6a98f58ae0aed0e2cf",
    EXTRACTOR: "f581fd8e38640623e0831767baf242424b5b18262ea7532a533d916d2faabe68",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root, output = args.repository.resolve(), args.output.resolve()
    if output.is_relative_to(root):
        parser.error("Choose an output directory outside the repository")
    if output.exists() and any(output.iterdir()):
        parser.error("Output directory must be new or empty")
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root))
    sys.dont_write_bytecode = True

    files = (*LOCKS, HISTORICAL, HISTORICAL_MD)
    before = {path: digest(root / path) for path in files}
    if any(before[path] != known for path, known in LOCKS.items()):
        raise ValueError("The frozen input hashes do not match this audit's expected artifacts")
    from src.features import FEATURE_NAMES as names, extract_url_features

    df = pd.read_csv(root / HOLDOUT, usecols=["url", "label", *names])
    labels = df["label"].to_numpy()
    if len(df) != 34092 or set(labels) != {0, 1} or not df["url"].is_unique:
        raise ValueError("Unexpected holdout identity or class labels")
    benign, phish = labels == 1, labels == 0
    p = df[names].to_numpy(dtype=np.float64)
    d = pd.DataFrame([extract_url_features(url) for url in df["url"]], columns=names).to_numpy(dtype=np.float64)
    if not (np.isfinite(p).all() and np.isfinite(d).all()):
        raise ValueError("Non-finite features in paired inputs")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InconsistentVersionWarning)
        artifact = joblib.load(root / MODEL)
    clf = artifact["model"] if isinstance(artifact, dict) else artifact
    training_versions = sorted({w.message.original_sklearn_version for w in caught if isinstance(w.message, InconsistentVersionWarning)})
    if clf.n_features_in_ != len(names) or list(clf.classes_) != [0, 1]:
        raise ValueError("Frozen artifact does not match the intended feature count or label mapping")
    if hasattr(clf, "feature_names_in_") and list(clf.feature_names_in_) != names:
        raise ValueError("Frozen artifact feature order mismatch")

    def predict(matrix):
        x = pd.DataFrame(matrix, columns=names) if hasattr(clf, "feature_names_in_") else matrix
        return clf.predict_proba(x)[:, 0]

    base_p, base_d = predict(p), predict(d)

    def metrics(prob, reference=None):
        hit = prob >= GATE
        result = {
            "fp": int(hit[benign].sum()),
            "tp": int(hit[phish].sum()),
            "fpr_pct": float(100 * hit[benign].mean()),
            "recall_pct": float(100 * hit[phish].mean()),
        }
        if reference is not None:
            ref_hit = reference >= GATE
            result.update({
                "benign_raised": int((hit & ~ref_hit & benign).sum()),
                "benign_lowered": int((~hit & ref_hit & benign).sum()),
                "benign_mean_score_delta": float((prob[benign] - reference[benign]).mean()),
            })
        return result

    def swaps(indices):
        from_p, from_d = p.copy(), d.copy()
        from_p[:, indices], from_d[:, indices] = d[:, indices], p[:, indices]
        pf, dr = predict(from_p), predict(from_d)
        forward, reverse = metrics(pf, base_p), metrics(dr, base_d)
        forward["benign_disagree_with_all_deployed"] = int(
            ((pf[benign] >= GATE) != (base_d[benign] >= GATE)).sum()
        )
        reverse["benign_disagree_with_all_precomputed"] = int(
            ((dr[benign] >= GATE) != (base_p[benign] >= GATE)).sum()
        )
        agreement = {}
        for direction, candidate, endpoint in (
            ("to_deployed", pf, base_d),
            ("to_precomputed", dr, base_p),
        ):
            different = (candidate >= GATE) != (endpoint >= GATE)
            agreement[direction] = {
                "benign_prediction_disagreements": int(different[benign].sum()),
                "phishing_prediction_disagreements": int(different[phish].sum()),
                "max_absolute_score_difference": float(np.abs(candidate - endpoint).max()),
            }
        return forward, reverse, agreement

    baseline_p, baseline_d = metrics(base_p), metrics(base_d)
    print("Replayed both endpoints:", baseline_p, baseline_d, flush=True)
    historical = json.loads((root / HISTORICAL).read_text())
    tracks = historical["m6_6_multi_benchmark_evaluation"]["holdouts"]["internal_test"]["dual_input_tracks"]
    for name, actual in (
        ("track1_deployed_pipeline_extracted", baseline_d),
        ("track2_upstream_phiusiil_precomputed", baseline_p),
    ):
        matrix = tracks[name]["threshold_0_75"]["e4"]["confusion_matrix"]
        if (actual["fp"], actual["tp"]) != (matrix["fp_legit"], matrix["tp_phish"]):
            raise RuntimeError(f"Reproduced endpoint does not match historical report for {name}")

    index = {name: names.index(name) for name in names}
    length, letters = [index[name] for name in ("URLLength", "NoOfLettersInURL")]
    measured_delta = d[benign] - p[benign]
    joint_plus_1 = (measured_delta[:, length] == 1) & (measured_delta[:, letters] == 1)
    ratio_formula_matches = {}
    for field, numerators in (
        ("LetterRatioInURL", ("NoOfLettersInURL",)),
        ("SpacialCharRatioInURL", (
            "NoOfOtherSpecialCharsInURL", "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL"
        )),
    ):
        stored = p[benign]
        inferred = np.round(stored[:, [index[name] for name in numerators]].sum(axis=1) / stored[:, length], 3)
        ratio_formula_matches[field] = int(np.isclose(
            inferred, stored[:, index[field]], rtol=0, atol=1e-10
        ).sum())

    n_b, n_ph = int(benign.sum()), int(phish.sum())
    records = []
    groups = []
    for i, name in enumerate(names):
        delta = d[:, i] - p[:, i]
        different = ~np.isclose(d[:, i], p[:, i], rtol=0, atol=1e-10)
        fw, rev, _ = swaps([i])
        records.append({
            "feature": name,
            "different_rows": int(different.sum()),
            "different_pct": float(100 * different.mean()),
            "benign_different": int(different[benign].sum()),
            "phishing_different": int(different[phish].sum()),
            "deployed_higher": int((delta > 1e-10).sum()),
            "deployed_lower": int((delta < -1e-10).sum()),
            "mean_abs_delta": float(np.abs(delta).mean()),
            "max_abs_delta": float(np.abs(delta).max()),
            **{f"pre_only_one_deployed_{k}": v for k, v in fw.items()},
            **{f"deployed_only_one_precomputed_{k}": v for k, v in rev.items()},
        })
    fp_gap = baseline_d["fp"] - baseline_p["fp"]
    # Choose top columns using reverse and forward FP change; this is descriptive,
    # not validation or threshold selection. Also test semantically related blocks.
    ranked = sorted(range(len(names)), key=lambda i: max(
        abs(records[i]["pre_only_one_deployed_fp"] - baseline_p["fp"]),
        abs(records[i]["deployed_only_one_precomputed_fp"] - baseline_d["fp"]),
    ), reverse=True)
    changed = [i for i in ranked if records[i]["different_rows"]]
    named_groups = {
        "length_and_letter_fields": ["URLLength", "DomainLength", "NoOfLettersInURL", "LetterRatioInURL"],
        "letter_and_special_fields": ["NoOfLettersInURL", "LetterRatioInURL", "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL"],
        "all_ratios": ["LetterRatioInURL", "DegitRatioInURL", "SpacialCharRatioInURL", "ObfuscationRatio"],
        "all_mismatched_features": [names[i] for i in changed],
    }
    cases = [(f"top_{k}", changed[:k]) for k in (2, 3, 4, 5, 6) if len(changed) >= k]
    cases.extend(("pair", list(pair)) for pair in itertools.combinations(changed[:6], 2))
    cases.extend((label, [names.index(x) for x in group]) for label, group in named_groups.items())
    for mode, indices in cases:
        if not indices:
            continue
        fw, rev, agreement = swaps(indices)
        groups.append({
            "scenario": mode, "features": [names[i] for i in indices],
            "pre_only_group_deployed": fw, "deployed_only_group_precomputed": rev,
            "endpoint_agreement": agreement,
        })
    paired = metrics(base_d, base_p)
    after = {path: digest(root / path) for path in files}
    if before != after:
        raise RuntimeError("A frozen input or historical report changed during this audit")
    # The all-feature intervention must exactly recover both endpoints.
    last = groups[-1]
    if last["scenario"] != "all_mismatched_features":
        raise RuntimeError("Missing endpoint-recovery check")
    for result in last["endpoint_agreement"].values():
        if (
            result["benign_prediction_disagreements"]
            or result["phishing_prediction_disagreements"]
            or result["max_absolute_score_difference"] > 1e-12
        ):
            raise RuntimeError(f"All-feature swap did not recover baseline predictions: {result}")
    summary = {
        "n": len(df), "n_legitimate": n_b, "n_phishing": n_ph,
        "threshold": GATE, "class_mapping": {"0": "phishing", "1": "legitimate"},
        "precomputed": baseline_p, "deployed": baseline_d,
        "paired_deployed_vs_precomputed": paired, "false_positive_gap": fp_gap,
        "historical_confusion_matrices_reproduced": True,
        "benign_semantics_observations": {
            "url_length_increased_by_one": int((measured_delta[:, length] == 1).sum()),
            "letter_count_increased_by_one": int((measured_delta[:, letters] == 1).sum()),
            "both_increased_by_one": int(joint_plus_1.sum()),
            "both_increased_by_one_and_ends_in_ascii_letter": int((
                joint_plus_1 & df.loc[benign, "url"].str.contains(r"[A-Za-z]$").to_numpy()
            ).sum()),
            "precomputed_ratio_formula_matches": ratio_formula_matches,
        },
        "sklearn_runtime": sklearn.__version__, "sklearn_artifact_versions_from_warnings": training_versions,
        "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__,
        "source_sha256_before_and_after": before,
        "ranked_feature_names": [names[i] for i in ranked],
        "group_swaps": groups,
    }
    pd.DataFrame(records).to_csv(output / "e4-feature-parity-columns.csv", index=False)
    (output / "e4-feature-parity-results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Completed checks and wrote aggregate results.", flush=True)


if __name__ == "__main__":
    main()
