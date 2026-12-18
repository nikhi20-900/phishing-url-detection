"""Issue #39 fail-closed replay tests; use synthetic URLs, never live traffic."""

import csv
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.phase7.external.evaluation import audit_external_false_positives as audit


class SyntheticModel:
    classes_ = np.array([0, 1])
    feature_names_in_ = np.array(audit.FEATURE_NAMES)
    n_features_in_ = len(audit.FEATURE_NAMES)

    def predict_proba(self, values):
        # Include equality at the decision threshold.
        phishing = np.where(values["URLLength"] >= 25, audit.THRESHOLD, 0.1)
        return np.column_stack((phishing, 1 - phishing))


def save_json(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


@pytest.fixture
def replay(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    reports.mkdir()
    monkeypatch.setattr(audit, "REPORTS", reports)
    monkeypatch.setattr(audit, "GROUP_SIZE", 1)
    # Mutations target a disposable copy, not src/features.py.
    extractor = tmp_path / "features.py"
    extractor.write_bytes(Path(audit.features.__file__).read_bytes())
    monkeypatch.setattr(audit.features, "__file__", str(extractor))
    urls = [
        "https://a.example/", "https://longlonglong.example/",
        "https://b.example/a/b", "https://longlonglong2.example/a/b",
    ]
    rows = []
    for i, url in enumerate(urls):
        rows.append({
            "url": url, "label": "legitimate", "stratum": audit.profile_stratum(audit.parse_url(url)),
            "record": str(i), "observed_date": "2026-01-01",
        })
    benchmark = tmp_path / "benchmark.csv"
    pd.DataFrame(rows).to_csv(benchmark, index=False)

    metadata = tmp_path / "metadata.csv.gz"
    records = []
    with gzip.open(metadata, "wt", encoding="utf-8", newline="") as stream:
        fields = ["source_id", "url", "source_label", "collection_date", "url_sha256"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(rows):
            url_hash = hashlib.sha256(row["url"].encode()).hexdigest()
            writer.writerow(dict(zip(fields, (row["record"], row["url"], "benign", row["observed_date"], url_hash))))
            records.append({
                "audit_id": audit.rank(row["url"])[:16], "archive_offset": i,
                "archive_record": row["record"], "url_sha256": url_hash,
                "collection_date": row["observed_date"],
            })
    records.sort(key=lambda row: row["audit_id"])
    blind = tmp_path / "expected-blind.json"
    audit.dump_json(blind, records)

    controls = ["https://c.example/", "https://d.example/", "https://e.example/a/b", "https://f.example/a/b"]
    train, val = tmp_path / "train.csv", tmp_path / "val.csv"
    for path in (train, val):
        frame = audit.matrix(controls)
        frame.insert(0, "url", controls)
        frame["label"] = 1
        frame["registered_domain"] = [audit.parse_url(url).hostname for url in controls]
        frame.to_csv(path, index=False)
    candidate = tmp_path / "candidate.joblib"
    candidate.write_bytes(b"synthetic test artifact; no model serialization or training")
    digest = audit.compute_file_sha256
    hashes = {audit.MODEL_ID: digest(candidate)}
    model = SyntheticModel()
    monkeypatch.setattr(audit, "pinned_models", lambda _: ({audit.MODEL_ID: candidate}, hashes))
    monkeypatch.setattr(audit, "load_model", lambda _: (model, []))
    # Exercise real analyze_url scoring with a synthetic estimator in tests only.
    monkeypatch.setattr(audit.predict, "load_model_and_explainer", lambda _: (model, None))
    manifest = {
        "extractor_sha256": digest(extractor), "feature_names": audit.FEATURE_NAMES,
        "splits_used": {name: {
            "output_sha256": digest(path), "output_rows": 4, "class_counts": {"1": 4},
        } for name, path in (("train", train), ("val", val))},
    }
    lock = {
        "issue": 37, "threshold": audit.THRESHOLD, "runtime": audit.runtime(),
        "extractor_sha256": digest(extractor), "benchmark_sha256": digest(benchmark),
        "source_sha256": {"phreshphish_test_url_metadata.csv.gz": digest(metadata)},
        "model_sha256": hashes, "sampling": {"counts": {"legitimate": 4}},
        "evaluation_code_sha256": digest(Path(audit.__file__).with_name("evaluate_fresh_external.py")),
    }
    save_json(reports / audit.LOCK, lock)
    result = {
        "threshold": audit.THRESHOLD, "lock_sha256": digest(reports / audit.LOCK),
        "extraction_failures": {}, "coverage": 4, "total": 4,
        "models": {audit.MODEL_ID: {
            "fp": 2, "tn": 2, "by_stratum": {
                k: {"fp": int(k in audit.STRATA), "tn": int(k in audit.STRATA)}
                for k in audit.ALL_STRATA
            },
        }},
    }
    historical = {
        "blinded_archive_sample_sha256": digest(blind),
        "archived_page_review": {"page_level_corroboration": {"corroborated": 0, "conflicting": 0, "insufficient": 4}},
    }
    for name, data in (
        ("m6_fresh_external_results.json", result),
        ("m6_extractor_random_forest_manifest.json", manifest),
        ("m6_operational_readiness_manifest.json", {}),
        ("m6_external_false_positive_audit.json", historical),
    ):
        save_json(reports / name, data)
    monkeypatch.setattr(audit, "HISTORICAL_FILES", {p.name: digest(p) for p in reports.iterdir()})
    args = SimpleNamespace(benchmark=benchmark, metadata=metadata, validation=val, training=train,
                           candidate=candidate, output=tmp_path / "output")
    return SimpleNamespace(args=args, extractor=extractor, lock=lock, result=result, manifest=manifest,
                           model=model, reports=reports)


def test_successful_replay_and_evidence_boundary(replay):
    audit.run_audit(replay.args)
    output = replay.args.output
    result = audit.read_json(output / "audit.json")
    evidence = audit.read_json(output / "primary-page-evidence-status.json")
    assert result["historical_benign_replay"] == {"rows": 4, "flagged": 2, "cleared": 2}
    assert result["normal_inference_scoring_matches"] == 4
    assert result["training_legitimate_strata"] == {"homepage": 2, "single_path": 0, "deep_path": 2, "query_bearing": 0}
    assert result["matched_pairs"] == 4
    assert result["blinded_archive_sample_sha256"] == evidence["blinded_sample_sha256"]
    assert "archived_page_review" not in result
    assert all(row["status"] == "insufficient" and row["capture_id"] is None
               and row["capture_sha256"] is None for row in evidence["records"])
    assert all("url" not in row and "outcome" not in row for row in evidence["records"])
    with pytest.raises(ValueError, match="new audit output"):
        audit.run_audit(replay.args)


@pytest.mark.parametrize("asset", ["benchmark", "metadata", "training", "validation", "candidate", "extractor", "lock", "result"])
def test_changed_input_rejected_before_scoring(replay, monkeypatch, asset):
    path = {
        "extractor": replay.extractor,
        "lock": replay.reports / audit.LOCK,
        "result": replay.reports / "m6_fresh_external_results.json",
    }.get(asset) or getattr(replay.args, asset)
    path.write_bytes(path.read_bytes() + b"\n")
    monkeypatch.setattr(audit, "load_model", lambda _: pytest.fail("Must reject before model load"))
    with pytest.raises(ValueError, match="provenance"):
        audit.run_audit(replay.args)
    assert not replay.args.output.exists()


@pytest.mark.parametrize("drift", ["runtime", "threshold", "schema", "historical_result"])
def test_lock_contract_drift_rejected(replay, monkeypatch, drift):
    if drift == "runtime":
        monkeypatch.setattr(audit, "runtime", lambda: {"python": "different"})
    elif drift == "threshold":
        monkeypatch.setattr(audit, "THRESHOLD", 0.5)
    elif drift == "schema":
        replay.manifest["feature_names"] = list(reversed(audit.FEATURE_NAMES))
    else:
        replay.result["coverage"] = 3
    with pytest.raises(ValueError):
        audit.verify_contract(replay.lock, replay.result, replay.manifest)


@pytest.mark.parametrize("kind", ["short", "extra", "nan", "negative", "above_one", "unnormalized", "column_order"])
def test_invalid_probabilities_or_schema_fail(replay, monkeypatch, kind):
    frame = audit.matrix(["https://example.test/"])
    outputs = {
        "short": [], "extra": [[0.5, 0.5], [0.5, 0.5]],
        "nan": [[np.nan, np.nan]], "negative": [[-0.1, 1.1]],
        "above_one": [[1.1, 0]], "unnormalized": [[0.5, 0.6]],
    }
    if kind == "column_order":
        frame = frame[list(reversed(audit.FEATURE_NAMES))]
    else:
        monkeypatch.setattr(replay.model, "predict_proba", lambda _: np.asarray(outputs[kind]))
    with pytest.raises(ValueError):
        audit.scores(replay.model, frame)


def test_historical_aggregate_mismatch_rejected(replay, monkeypatch):
    monkeypatch.setattr(replay.model, "predict_proba", lambda x: np.tile([0.5, 0.5], (len(x), 1)))
    monkeypatch.setattr(audit, "sample_groups", lambda *_: pytest.fail("Must reject before selecting sample"))
    with pytest.raises(ValueError, match="Historical benign false-positive"):
        audit.run_audit(replay.args)
    assert not replay.args.output.exists()


def test_equal_aggregate_but_stratum_mismatch_rejected(replay):
    rows = pd.read_csv(replay.args.benchmark).to_dict("records")
    with pytest.raises(ValueError, match="stratum replay"):
        audit.verify_historical_replay(rows, np.array([0.8, 0.8, 0.1, 0.1]), replay.lock, replay.result)


def test_threshold_equality_and_normal_inference_decision(replay, monkeypatch):
    url = "https://longlonglong.example/"
    serving = audit.extract_features_dataframe(url)
    assert audit.verify_normal_inference(url, replay.args.candidate, serving, audit.THRESHOLD) == 0
    original = audit.predict.analyze_url

    def wrong_decision(*args, **kwargs):
        result = original(*args, **kwargs)
        result["is_phishing"] = False
        return result

    monkeypatch.setattr(audit.predict, "analyze_url", wrong_decision)
    with pytest.raises(ValueError, match="threshold decision"):
        audit.verify_normal_inference(url, replay.args.candidate, serving, audit.THRESHOLD)


@pytest.mark.parametrize("asset", ["extractor", "training", "candidate"])
def test_postflight_mutation_rejected_without_publishing(replay, monkeypatch, asset):
    path = replay.extractor if asset == "extractor" else getattr(replay.args, asset)
    original = audit.verify_normal_inference

    def mutate(*args):
        value = original(*args)
        path.write_bytes(path.read_bytes() + b"changed")
        return value

    monkeypatch.setattr(audit, "verify_normal_inference", mutate)
    with pytest.raises(ValueError, match="postflight"):
        audit.run_audit(replay.args)
    assert not replay.args.output.exists()


def test_committed_historical_artifacts_are_unchanged():
    audit.verify_hashes({audit.REPORTS / name: sha for name, sha in audit.HISTORICAL_FILES.items()}, "test")
