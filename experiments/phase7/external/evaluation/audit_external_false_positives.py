"""Sample and compare archived legitimate URLs from the locked issue #37 run."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.phase7.external.evaluation.evaluate_fresh_external import (
    LOCK, REPORTS, THRESHOLD, pinned_models, profile_stratum,
)
from experiments.phase7.training.build_dataset import compute_file_sha256
from experiments.phase7.training.train_extractor_random_forest import MODEL_ID, load_model
from src.features import FEATURE_NAMES, extract_features_dataframe, extract_url_features, parse_url

SALT = "phase7-issue39-false-positive-audit-v1"
GROUP_SIZE = 25
STRATA = ("homepage", "deep_path")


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


def scores(model, values):
    output = model.predict_proba(values)[:, list(model.classes_).index(0)]
    if not np.isfinite(output).all():
        raise ValueError("Non-finite model scores")
    return output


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    lock = read_json(REPORTS / LOCK)
    models, baseline_hashes = pinned_models(args.candidate)
    train = read_json(REPORTS / "m6_extractor_random_forest_manifest.json")
    tracked = {
        args.benchmark: lock["benchmark_sha256"],
        args.metadata: lock["source_sha256"]["phreshphish_test_url_metadata.csv.gz"],
        args.validation: train["splits_used"]["val"]["output_sha256"],
        **{p: baseline_hashes[key] for key, p in models.items()},
    }
    if any(compute_file_sha256(path) != sha for path, sha in tracked.items()):
        raise ValueError("An audit input has an unexpected hash")
    with args.benchmark.open(encoding="utf-8", newline="") as stream:
        external = [row for row in csv.DictReader(stream) if row["label"] == "legitimate"]
    controls = pd.read_csv(args.validation, float_precision="round_trip")
    controls = controls.loc[controls["label"] == 1]
    candidate, compatibility_warnings = load_model(args.candidate)
    external_matrix = matrix(row["url"] for row in external)
    probabilities = scores(candidate, external_matrix)
    pairs = sample_groups(external, controls, probabilities)
    chosen = {external[position]["record"]: external[position] for position, _, _, _ in pairs}
    archive = archive_index(args.metadata, chosen)
    blind = []
    samples = defaultdict(list)
    probability_diffs = []
    for position, index, stratum, outcome in pairs:
        row = external[position]
        serving = extract_features_dataframe(row["url"])
        np.testing.assert_array_equal(
            serving.to_numpy(dtype=float), external_matrix.iloc[[position]].to_numpy(dtype=float)
        )
        probability_diffs.append(abs(float(scores(candidate, serving)[0]) - probabilities[position]))
        if index is not None:
            control = controls.loc[index, "url"]
            np.testing.assert_array_equal(
                extract_features_dataframe(control).to_numpy(dtype=float),
                controls.loc[[index], FEATURE_NAMES].to_numpy(dtype=float),
            )
        samples[f"{stratum}/{outcome}"].append((position, index))
        blind.append({"audit_id": rank(row["url"])[:16], **archive[row["record"]]})
    max_delta = float(max(probability_diffs))
    if max_delta > 1e-12:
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

    if any(compute_file_sha256(path) != sha for path, sha in tracked.items()):
        raise ValueError("An audit input changed during the run")
    args.output.mkdir()
    blind_path = args.output / "blinded-archive-sample.json"
    dump_json(blind_path, sorted(blind, key=lambda row: row["audit_id"]))
    dump_json(args.output / "audit.json", {
        "threshold": THRESHOLD, "salt": SALT, "external_rows": len(pairs),
        "matched_pairs": sum(index is not None for _, index, _, _ in pairs),
        "internal_strata": dict(Counter(profile_stratum(parse_url(url)) for url in controls["url"])),
        "blinded_archive_sample_sha256": compute_file_sha256(blind_path),
        "source_label_and_url_hash_matches": len(archive),
        "frozen_model_sha256": baseline_hashes,
        "candidate_original_sklearn_versions_from_warnings": compatibility_warnings,
        "max_single_vs_batch_score_difference": max_delta,
        "groups": summaries_by_group,
    })
    print(f"Audited {len(pairs)} external rows with {sum(i is not None for _, i, _, _ in pairs)} matched controls.")


if __name__ == "__main__":
    main()
