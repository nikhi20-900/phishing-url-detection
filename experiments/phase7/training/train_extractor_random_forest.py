"""Train one extractor-only research Random Forest and compare on validation."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shlex
import sys
from tempfile import TemporaryDirectory
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import InconsistentVersionWarning

from experiments.phase7.training.build_dataset import compute_file_sha256
from experiments.phase7.training.build_parity_dataset import OUTPUT_COLUMNS, REPO_ROOT
from src import features

MODULE = "experiments.phase7.training.train_extractor_random_forest"
REPORTS = REPO_ROOT / "experiments/phase7/reports"
BASELINES = {"E0": "frozen_production_control_e0", "E4": "candidate_model_e4"}
MODEL_ID = "extractor_random_forest"
MODEL_FILE = "rf_extractor_phase7.joblib"
THRESHOLD = 0.75  # Fixed Stage 4 comparison threshold


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_split(path, expected):
    """Accept the approved rebuilt bytes and the canonical ordered columns."""
    if compute_file_sha256(path) != expected["output_sha256"]:
        raise ValueError(f"Dataset hash mismatch for {path.name}")
    frame = pd.read_csv(path, float_precision="round_trip")
    if tuple(frame.columns) != OUTPUT_COLUMNS:
        raise ValueError(f"Unexpected column order in {path.name}")
    label_counts = {str(k): int(v) for k, v in frame["label"].value_counts().items()}
    if (
        len(frame) != expected["output_rows"]
        or set(label_counts) != {"0", "1"}
        or label_counts != expected["class_counts"]
    ):
        raise ValueError(f"Unexpected labels or row counts in {path.name}")
    matrix = frame[features.FEATURE_NAMES]
    if not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite feature value in {path.name}")
    return matrix, frame["label"]


def load_model(path):
    """Load the verified research artifact and enforce the inference schema."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InconsistentVersionWarning)
        artifact = joblib.load(path)
    model = artifact["model"]
    if (
        not isinstance(model, RandomForestClassifier)
        or list(artifact["feature_names"]) != features.FEATURE_NAMES
        or list(model.feature_names_in_) != features.FEATURE_NAMES
        or list(model.classes_) != [0, 1]
    ):
        raise ValueError(f"Inference schema mismatch for {path.name}")
    versions = sorted({
        record.message.original_sklearn_version
        for record in caught
        if isinstance(record.message, InconsistentVersionWarning)
    })
    return model, versions


def validation_scores(model, matrix, labels):
    scores = model.predict_proba(matrix)[:, list(model.classes_).index(0)]
    predicted_phishing = scores >= THRESHOLD
    phishing = labels.to_numpy() == 0
    tp = int(np.count_nonzero(predicted_phishing & phishing))
    fp = int(np.count_nonzero(predicted_phishing & ~phishing))
    fn = int(np.count_nonzero(~predicted_phishing & phishing))
    tn = int(np.count_nonzero(~predicted_phishing & ~phishing))
    return {
        "true_positives": tp, "false_positives": fp,
        "false_negatives": fn, "true_negatives": tn,
        "phishing_recall": tp / (tp + fn),
        "legitimate_false_positive_rate": fp / (fp + tn),
    }


def train_and_compare(dataset, output, command):
    output = output.resolve()
    if output.is_relative_to(REPO_ROOT) or output.exists():
        raise ValueError("Choose a new output directory outside the checkout")

    input_manifest_path = dataset / "manifest.json"
    input_manifest_sha = compute_file_sha256(input_manifest_path)
    source_manifest = read_json(input_manifest_path)
    approved_manifest = read_json(REPORTS / "m6_stage4_parity_dataset_manifest.json")
    if source_manifest != approved_manifest:
        raise ValueError("Rebuilt dataset manifest does not match the approved Phase 7 build")
    if (
        source_manifest["feature_names"] != features.FEATURE_NAMES
        or source_manifest["class_mapping"] != {"0": "phishing", "1": "legitimate"}
        or source_manifest["extractor_sha256"] != compute_file_sha256(Path(features.__file__))
    ):
        raise ValueError("Rebuilt dataset provenance does not match the inference extractor")

    frozen_manifest = read_json(REPORTS / "m6_operational_readiness_manifest.json")
    frozen = {key: frozen_manifest["models"][name] for key, name in BASELINES.items()}
    tracked = {input_manifest_path: input_manifest_sha,
               Path(features.__file__): source_manifest["extractor_sha256"]}
    baseline_models, baseline_versions = {}, {}
    for key, entry in frozen.items():
        path = REPO_ROOT / entry["path"]
        if compute_file_sha256(path) != entry["sha256"]:
            raise ValueError(f"Frozen model hash mismatch for {key}")
        tracked[path] = entry["sha256"]
        baseline_models[key], baseline_versions[key] = load_model(path)

    splits = {name: source_manifest["splits"][name] for name in ("train", "val")}
    train_path, val_path = (dataset / entry["output_file"] for entry in splits.values())
    tracked.update({train_path: splits["train"]["output_sha256"],
                    val_path: splits["val"]["output_sha256"]})
    train, train_labels = load_split(train_path, splits["train"])
    validation, validation_labels = load_split(val_path, splits["val"])

    parameters = baseline_models["E4"].get_params(deep=False)
    print(
        f"Fitting one forest on {len(train):,} rows with "
        f"{parameters['n_estimators']} trees and seed {parameters['random_state']}.",
        flush=True,
    )
    candidate = RandomForestClassifier(**parameters)
    candidate.fit(train, train_labels)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "run"
        staging.mkdir()
        model_path = staging / MODEL_FILE
        joblib.dump({
            "model": candidate,
            "model_id": MODEL_ID,
            "model_family": "RandomForestClassifier",
            "feature_names": features.FEATURE_NAMES,
            "classes": candidate.classes_,
            "phishing_index": 0,
            "legitimate_index": 1,
            "hyperparameters": parameters,
            "training_data_sha256": tracked[train_path],
        }, model_path, compress=3)

        reloaded, compatibility_warnings = load_model(model_path)
        if compatibility_warnings:
            raise ValueError("New artifact failed a same-runtime compatibility check")
        candidate_scores = reloaded.predict_proba(validation.iloc[:1])
        if candidate_scores.shape != (1, 2) or not np.isfinite(candidate_scores).all():
            raise ValueError("New artifact did not accept the canonical feature frame")

        metrics = {
            key: validation_scores(model, validation, validation_labels)
            for key, model in {**baseline_models, MODEL_ID: reloaded}.items()
        }
        if any(compute_file_sha256(path) != sha for path, sha in tracked.items()):
            raise ValueError("An input, extractor, or frozen model changed during training")

        manifest = {
            "command": command,
            "runtime": {
                "python": platform.python_version(),
                **{dep: version(dep) for dep in ("scikit-learn", "numpy", "pandas", "joblib", "scipy")},
            },
            "candidate": {
                "id": MODEL_ID, "artifact": MODEL_FILE, "sha256": compute_file_sha256(model_path),
                "model_class": "RandomForestClassifier", "hyperparameters": parameters,
            },
            "dataset_manifest_sha256": input_manifest_sha,
            "extractor_sha256": source_manifest["extractor_sha256"],
            "feature_names": source_manifest["feature_names"],
            "class_mapping": source_manifest["class_mapping"],
            "splits_used": {
                key: {field: value[field] for field in ("output_file", "output_sha256", "output_rows", "class_counts")}
                for key, value in splits.items()
            },
            "baselines": {
                key: {
                    "path": entry["path"], "sha256_before_and_after": entry["sha256"],
                    "original_sklearn_versions_from_warnings": baseline_versions[key],
                }
                for key, entry in frozen.items()
            },
            "validation": {"threshold": THRESHOLD, "metrics": metrics},
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if output.exists():
            raise ValueError("Output directory already exists")
        staging.rename(output)

    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Directory produced by build_parity_dataset")
    parser.add_argument("output", type=Path, help="A new directory outside the checkout")
    args = parser.parse_args()
    command = shlex.join(["python", "-m", MODULE, *sys.argv[1:]])
    manifest = train_and_compare(args.dataset, args.output, command)
    for model, metrics in manifest["validation"]["metrics"].items():
        print(f"{model}: {metrics}")
    print(f"Artifact and manifest written to {args.output}")


if __name__ == "__main__":
    main()
