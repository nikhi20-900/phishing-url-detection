"""Sample and compare archived legitimate URLs from the locked issue #37 run."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib
import numpy as np
import pandas as pd

from experiments.phase7.external.evaluation.evaluate_fresh_external import (
    LOCK, REPORTS, THRESHOLD, pinned_models, profile_stratum, runtime,
)
from experiments.phase7.training.build_dataset import compute_file_sha256
from experiments.phase7.training.train_extractor_random_forest import MODEL_ID, load_model
from src import features, predict
from src.features import FEATURE_NAMES, extract_features_dataframe, extract_url_features, parse_url

SALT = "phase7-issue39-false-positive-audit-v1"
GROUP_SIZE = 25
STRATA = ("homepage", "deep_path")
ALL_STRATA = ("homepage", "single_path", "deep_path", "query_bearing")
SCORE_ATOL = 1e-12
# Preserve the exact historical records; the v2 outputs are separate.
HISTORICAL_FILES = {
    LOCK: "a8a6cb8bd9d6b3ac7bb4369561f489da7ff9d9b240ebbbd83973459632863f7b",
    "m6_fresh_external_results.json": "84c7d386a9cedf8fe8d058df085719727173943c19c113c6726781bbe9702f32",
    "m6_extractor_random_forest_manifest.json": "c2a0a4b44b3048a083f918a2d9019dd1068dd207493e0c86069220a9af373112",
    "m6_operational_readiness_manifest.json": "abd2d637c6adc3b16dccacdc01af05fab3a4e23c478b616c8fe6ffa5e7bc2256",
    "m6_external_false_positive_audit.json": "c883449cdfa00a9a99a1c6316ea60eabe9e59f6a322802ec542e54c4ddb8e394",
}


def rank(value):
    return hashlib.sha256(f"{SALT}/{value}".encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def matrix(urls):
    return pd.DataFrame(
        [extract_url_features(url) for url in urls], columns=FEATURE_NAMES,
    )


def verify_hashes(tracked, phase):
    for path, expected in tracked.items():
        if compute_file_sha256(path) != expected:
            raise ValueError(f"Audit provenance mismatch ({phase}): {path.name}")


def verify_contract(lock, result, train):
    if (
        lock["issue"] != 37
        or lock["threshold"] != THRESHOLD
        or result["threshold"] != THRESHOLD
        or result["lock_sha256"] != HISTORICAL_FILES[LOCK]
        or train["extractor_sha256"] != lock["extractor_sha256"]
        or train["feature_names"] != FEATURE_NAMES
    ):
        raise ValueError("Locked threshold, extractor or schema contract differs")
    if lock["runtime"] != runtime():
        raise ValueError("Runtime differs from the issue #37 lock")
    if result["extraction_failures"] or result["coverage"] != result["total"]:
        raise ValueError("Historical result does not have complete coverage")
    if result["total"] != sum(lock["sampling"]["counts"].values()):
        raise ValueError("Historical total differs from the locked sample")


def validate_matrix(model, values):
    if (
        list(values.columns) != FEATURE_NAMES
        or list(model.feature_names_in_) != FEATURE_NAMES
        or model.n_features_in_ != len(FEATURE_NAMES)
        or list(model.classes_) != [0, 1]
        or not np.isfinite(values.to_numpy(dtype=float)).all()
    ):
        raise ValueError("Invalid audit feature/model schema or non-finite features")


def scores(model, values):
    validate_matrix(model, values)
    output = np.asarray(model.predict_proba(values), dtype=float)
    if (
        output.shape != (len(values), 2)
        or not np.isfinite(output).all()
        or not ((output >= 0) & (output <= 1)).all()
        or not np.allclose(output.sum(axis=1), 1.0, rtol=0, atol=SCORE_ATOL)
    ):
        raise ValueError("Invalid model probability coverage, range or normalization")
    return output[:, 0]


def legitimate_split(path, spec):
    frame = pd.read_csv(path, float_precision="round_trip")
    if (
        len(frame) != spec["output_rows"]
        or dict(Counter(str(label) for label in frame["label"])) != spec["class_counts"]
        or frame["url"].isna().any()
        or frame["registered_domain"].isna().any()
    ):
        raise ValueError("Split row counts, classes or identifiers differ from manifest")
    return frame.loc[frame["label"] == 1]


def stratum_counts(frame):
    counts = Counter(profile_stratum(parse_url(url)) for url in frame["url"])
    return {stratum: counts[stratum] for stratum in ALL_STRATA}


def verify_historical_replay(external, probabilities, lock, result):
    actual = int(np.count_nonzero(probabilities >= THRESHOLD))
    expected = result["models"][MODEL_ID]
    if (
        len(external) != lock["sampling"]["counts"]["legitimate"]
        or len(probabilities) != len(external)
        or actual != expected["fp"]
        or len(external) - actual != expected["tn"]
    ):
        raise ValueError("Historical benign false-positive replay differs")
    strata = np.array([row["stratum"] for row in external])
    for stratum in ALL_STRATA:
        mask = strata == stratum
        expected_stratum = expected["by_stratum"][stratum]
        flagged = int(np.count_nonzero(probabilities[mask] >= THRESHOLD))
        if flagged != expected_stratum["fp"] or int(mask.sum()) - flagged != expected_stratum["tn"]:
            raise ValueError("Historical benign stratum replay differs")
    return {"rows": len(external), "flagged": actual, "cleared": len(external) - actual}


def verify_normal_inference(url, candidate_path, serving, expected_score):
    # Exercise the real loader, feature extraction, class alignment and decision.
    # SHAP explanation generation is deliberately outside this scoring audit.
    with patch.object(predict, "compute_shap_explanation", side_effect=RuntimeError("Audit: explanation bypassed")):
        result = predict.analyze_url(url, model_path=str(candidate_path), threshold=THRESHOLD)
    np.testing.assert_array_equal(result["features_df"].to_numpy(dtype=float), serving.to_numpy(dtype=float))
    if list(result["features_df"].columns) != FEATURE_NAMES:
        raise ValueError("Normal inference feature schema differs")
    score = result["prob_phishing"]
    delta = abs(score - expected_score)
    if (
        not np.isfinite(score) or not 0 <= score <= 1 or delta > SCORE_ATOL
        or result["threshold"] != THRESHOLD
        or result["is_phishing"] != bool(expected_score >= THRESHOLD)
        or result["prediction"] != ("Phishing" if expected_score >= THRESHOLD else "Legitimate")
    ):
        raise ValueError("Normal inference scoring or threshold decision differs")
    return float(delta)


def primary_evidence_status(blinded, historical):
    # Aggregate historical review only: do not infer which lookups were attempted.
    # No per-record capture/reviewer ledger was retained. Null means unavailable.
    counts = historical["archived_page_review"]["page_level_corroboration"]
    if counts != {"corroborated": 0, "conflicting": 0, "insufficient": len(blinded)}:
        raise ValueError("Historical primary page-evidence accounting differs")
    return {
        "schema_version": 2,
        "source": "Historical aggregate review; no new page review performed",
        "historical_report_sha256": HISTORICAL_FILES["m6_external_false_positive_audit.json"],
        "blinded_sample_sha256": historical["blinded_archive_sample_sha256"],
        "page_level_corroboration": counts,
        "historical_attempts_aggregate": historical["archived_page_review"],
        "records": [
            {
                "audit_id": row["audit_id"],
                "status": "insufficient", "capture_id": None, "capture_sha256": None,
                "reviewer_decision_record": None, "reason": "No retained page-level evidence in original audit",
            }
            for row in blinded
        ],
        "limitation": "Individual lookup attempts and reviewer decisions cannot be reconstructed. "
                      "Insufficient does not mean mislabeled or corroborated. Supplementary shard excluded.",
    }


def sample_groups(external, controls, probabilities):
    groups = defaultdict(list)
    controls_by_match = defaultdict(list)
    for index, row in controls.iterrows():
        parsed = parse_url(row["url"])
        stratum = profile_stratum(parsed)
        if stratum in STRATA:
            controls_by_match[(stratum, parsed.scheme)].append(index)
    for matches in controls_by_match.values():
        matches.sort(key=lambda index: rank(controls.loc[index, "url"]), reverse=True)
    for position, row in enumerate(external):
        if row["stratum"] in STRATA:
            outcome = "flagged" if probabilities[position] >= THRESHOLD else "cleared"
            groups[(row["stratum"], outcome)].append(position)

    used_domains = set()
    pairs = []
    # Alternate outcomes so sparse internal controls are not consumed by one group.
    for stratum in STRATA:
        flagged = sorted(groups[stratum, "flagged"], key=lambda i: rank(external[i]["url"]))
        cleared = sorted(groups[stratum, "cleared"], key=lambda i: rank(external[i]["url"]))
        if min(len(flagged), len(cleared)) < GROUP_SIZE:
            raise ValueError(f"Insufficient external rows for {stratum}")
        for outcomes in zip(flagged[:GROUP_SIZE], cleared[:GROUP_SIZE]):
            for outcome, position in zip(("flagged", "cleared"), outcomes):
                parsed = parse_url(external[position]["url"])
                pool = controls_by_match[(stratum, parsed.scheme)]
                while pool and controls.loc[pool[-1], "registered_domain"] in used_domains:
                    pool.pop()
                index = pool.pop() if pool else None
                if index is not None:
                    used_domains.add(controls.loc[index, "registered_domain"])
                pairs.append((position, index, stratum, outcome))
    return pairs


def archive_index(path, chosen):
    found = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for offset, row in enumerate(csv.DictReader(stream)):
            if row["source_id"] not in chosen:
                continue
            expected = chosen[row["source_id"]]
            if (
                row["url"] != expected["url"] or row["source_label"] != "benign"
                or row["collection_date"] != expected["observed_date"]
                or hashlib.sha256(row["url"].encode()).hexdigest() != row["url_sha256"]
            ):
                raise ValueError("Archive record disagrees with the locked benchmark")
            if row["source_id"] in found:
                raise ValueError("Duplicate archive record ID")
            found[row["source_id"]] = {
                "archive_offset": offset, "archive_record": row["source_id"],
                "url_sha256": row["url_sha256"], "collection_date": row["collection_date"],
            }
    if len(found) != len(chosen):
        raise ValueError("An external row is missing from the archive metadata")
    return found


def summaries(model, external, matched_external, control):
    external_scores = scores(model, external)
    result = {
        "external_rows": len(external),
        "external_median_score": float(np.median(external_scores)),
        "external_flagged": int((external_scores >= THRESHOLD).sum()),
        "matched_pairs": len(control),
    }
    if control.empty:
        return result
    internal_scores = scores(model, control)
    result.update({
        "matched_external_median_score": float(np.median(scores(model, matched_external))),
        "internal_median_score": float(np.median(internal_scores)),
        "internal_flagged": int((internal_scores >= THRESHOLD).sum()),
        "feature_medians": {
            name: {
                "external": float(matched_external[name].median()),
                "internal": float(control[name].median()),
            }
            for name in FEATURE_NAMES
        },
    })
    return result


def run_audit(args):
    if args.output.exists():
        raise ValueError("Choose a new audit output directory")
    tracked = {REPORTS / name: digest for name, digest in HISTORICAL_FILES.items()}
    verify_hashes(tracked, "preflight historical records")
    lock = read_json(REPORTS / LOCK)
    result = read_json(REPORTS / "m6_fresh_external_results.json")
    historical = read_json(REPORTS / "m6_external_false_positive_audit.json")
    train = read_json(REPORTS / "m6_extractor_random_forest_manifest.json")
    verify_contract(lock, result, train)
    models, baseline_hashes = pinned_models(args.candidate)
    if baseline_hashes != lock["model_sha256"]:
        raise ValueError("Models differ from the issue #37 lock")
    tracked.update({
        args.benchmark: lock["benchmark_sha256"],
        args.metadata: lock["source_sha256"]["phreshphish_test_url_metadata.csv.gz"],
        args.validation: train["splits_used"]["val"]["output_sha256"],
        args.training: train["splits_used"]["train"]["output_sha256"],
        Path(features.__file__): lock["extractor_sha256"],
        Path(__file__).with_name("evaluate_fresh_external.py"): lock["evaluation_code_sha256"],
        **{p: baseline_hashes[key] for key, p in models.items()},
    })
    # Predictor was not part of the #37 lock; record its actual version and
    # detect changes during this replay, without claiming it was locked by #37.
    code_hashes = {
        "audit": compute_file_sha256(Path(__file__)),
        "predict": compute_file_sha256(Path(predict.__file__)),
    }
    tracked.update({Path(__file__): code_hashes["audit"], Path(predict.__file__): code_hashes["predict"]})
    verify_hashes(tracked, "preflight")
    with args.benchmark.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if Counter(row["label"] for row in rows) != lock["sampling"]["counts"]:
        raise ValueError("Benchmark class counts differ from the lock")
    external = [row for row in rows if row["label"] == "legitimate"]
    controls = legitimate_split(args.validation, train["splits_used"]["val"])
    training = legitimate_split(args.training, train["splits_used"]["train"])
    candidate, compatibility_warnings = load_model(args.candidate)
    external_matrix = matrix(row["url"] for row in external)
    probabilities = scores(candidate, external_matrix)
    replay = verify_historical_replay(external, probabilities, lock, result)
    pairs = sample_groups(external, controls, probabilities)
    chosen = {external[position]["record"]: external[position] for position, _, _, _ in pairs}
    if len(chosen) != len(pairs):
        raise ValueError("Duplicate sampled archive records")
    archive = archive_index(args.metadata, chosen)
    blind = []
    samples = defaultdict(list)
    probability_diffs, normal_diffs = [], []
    predict.clear_model_cache()
    try:
        for position, index, stratum, outcome in pairs:
            row = external[position]
            serving = extract_features_dataframe(row["url"])
            np.testing.assert_array_equal(
                serving.to_numpy(dtype=float), external_matrix.iloc[[position]].to_numpy(dtype=float)
            )
            one_score = float(scores(candidate, serving)[0])
            batch_score = probabilities[position]
            probability_diffs.append(abs(one_score - batch_score))
            if (one_score >= THRESHOLD) != (batch_score >= THRESHOLD):
                raise ValueError("One-row serving decision differed from batch")
            normal_diffs.append(verify_normal_inference(row["url"], args.candidate, serving, batch_score))
            if index is not None:
                control = controls.loc[index, "url"]
                np.testing.assert_array_equal(
                    extract_features_dataframe(control).to_numpy(dtype=float),
                    controls.loc[[index], FEATURE_NAMES].to_numpy(dtype=float),
                )
            samples[f"{stratum}/{outcome}"].append((position, index))
            blind.append({"audit_id": rank(row["url"])[:16], **archive[row["record"]]})
    finally:
        predict.clear_model_cache()
    max_delta = float(max(probability_diffs))
    if max_delta > SCORE_ATOL:
        raise ValueError("One-row serving scores differed from the audit batch")
    summaries_by_group = {}
    for group, members in sorted(samples.items()):
        positions = [position for position, _ in members]
        matched = [(position, index) for position, index in members if index is not None]
        summaries_by_group[group] = summaries(
            candidate, external_matrix.iloc[positions],
            external_matrix.iloc[[position for position, _ in matched]],
            controls.loc[[index for _, index in matched], FEATURE_NAMES],
        )

    # Stage new outputs privately, verify original sample and every input again
    # immediately before publication. Never overwrite an existing audit output.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "audit"
        staged.mkdir()
        blind_path = staged / "blinded-archive-sample.json"
        blinded = sorted(blind, key=lambda row: row["audit_id"])
        dump_json(blind_path, blinded)
        sample_sha = compute_file_sha256(blind_path)
        if sample_sha != historical["blinded_archive_sample_sha256"]:
            raise ValueError("Blinded audit sample differs from historical sample")
        dump_json(staged / "audit.json", {
            "schema_version": 2,
            "threshold": THRESHOLD, "salt": SALT, "external_rows": len(pairs),
            "matched_pairs": sum(index is not None for _, index, _, _ in pairs),
            "internal_strata": stratum_counts(controls),
            "training_legitimate_strata": stratum_counts(training),
            "blinded_archive_sample_sha256": sample_sha,
            "source_label_and_url_hash_matches": len(archive),
            "frozen_model_sha256": baseline_hashes,
            "extractor_sha256": lock["extractor_sha256"],
            "lock_sha256": HISTORICAL_FILES[LOCK],
            "historical_result_sha256": HISTORICAL_FILES["m6_fresh_external_results.json"],
            "training_manifest_sha256": HISTORICAL_FILES["m6_extractor_random_forest_manifest.json"],
            "benchmark_sha256": lock["benchmark_sha256"],
            "metadata_sha256": tracked[args.metadata],
            "training_sha256": tracked[args.training], "validation_sha256": tracked[args.validation],
            "runtime": runtime(), "scoring_code_sha256": code_hashes,
            "feature_names": FEATURE_NAMES,
            "candidate_original_sklearn_versions_from_warnings": compatibility_warnings,
            "historical_benign_replay": replay,
            "max_single_vs_batch_score_difference": max_delta,
            "normal_inference_scoring_matches": len(normal_diffs),
            "normal_inference_max_score_difference": max(normal_diffs),
            "normal_inference_explanation": "bypassed; scoring only",
            "normal_inference_dependencies": {
                "shap": predict.shap.__version__, "matplotlib": matplotlib.__version__,
            },
            "groups": summaries_by_group,
        })
        dump_json(staged / "primary-page-evidence-status.json", primary_evidence_status(blinded, historical))
        verify_contract(lock, result, train)
        verify_hashes(tracked, "postflight")
        if args.output.exists():
            raise ValueError("Choose a new audit output directory")
        staged.rename(args.output)
    print(f"Audited {len(pairs)} external rows with {sum(i is not None for _, i, _, _ in pairs)} matched controls.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--training", required=True, type=Path, help="Exact frozen #33 train.csv")
    run_audit(parser.parse_args())


if __name__ == "__main__":
    main()
