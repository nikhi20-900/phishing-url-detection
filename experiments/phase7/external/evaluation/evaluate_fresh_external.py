"""Freeze and score issue #37's independent archive benchmark, without visiting URLs."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
from ipaddress import ip_address
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import beta

from experiments.phase7.external.evaluation.audit_domain_independence import HISTORICAL_FILE_REGISTRY
from experiments.phase7.training.build_dataset import compute_file_sha256
from experiments.phase7.training.train_extractor_random_forest import (
    BASELINES, MODEL_ID, REPORTS, REPO_ROOT, load_model,
)
from src import features

BENCHMARK = "fresh_external_benchmark.csv"
LOCK = "m6_fresh_external_lock.json"
PHRESH = "phreshphish_test_url_metadata.csv.gz"
CERT_FILES = ("202606.csv", "202607.csv", "202608.csv", "202609.csv")
PSL_FILE = "public_suffix_list.dat"
PUBLIC_SOURCES = {
    "PhreshPhish": "https://huggingface.co/datasets/phreshphish/phreshphish/tree/eca603e0ecd4f698f8d4d226c088659e72681239",
    "PhreshPhish URL-only export": "https://github.com/aI-area/PhishDetecting/tree/aedc3dd65fd92a187f5c174cd8a93a89588a98f6/dataset/PhreshPhish",
    "JPCERT/CC": "https://github.com/JPCERTCC/phishurl-list/tree/e19b194b2d23f6c6ab532cf880c99b306992473e/2026",
    "Public Suffix List": "https://github.com/publicsuffix/list/blob/d5115742d9ef78a8a001a1b6f8b3daca82a58ed1/public_suffix_list.dat",
}
FIELDS = ("url", "label", "domain", "stratum", "source", "record", "observed_date")
URL_KEYS = {"url", "url_exact", "source_url", "final_url"}
QUOTAS = {"legitimate": 5000, "phishing": 1000}
QUERY_DOMAIN_QUOTA = 9
SALT = "phase7-m6-issue37-archive-v1"
THRESHOLD = 0.75
FPR_CEILING = 0.001
RECALL_MARGIN = -0.01


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class PublicSuffixList:
    """Resolve a normalized hostname using the pinned PSL, including private rules."""

    def __init__(self, path):
        self.exact, self.wildcards, self.exceptions = set(), set(), set()
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            rule = line.split()[0]
            if rule.startswith("!"):
                group, rule = self.exceptions, rule[1:]
            elif rule.startswith("*."):
                group, rule = self.wildcards, rule[2:]
            else:
                group = self.exact
            group.add(rule.encode("idna").decode("ascii").lower())

    def domain(self, parsed):
        if parsed.is_ip:
            return str(ip_address(parsed.hostname))
        parts = parsed.hostname.split(".")
        suffix_size = 1
        for i in range(len(parts)):
            tail = ".".join(parts[i:])
            count = len(parts) - i
            if tail in self.exceptions:
                suffix_size = count - 1
                break
            if tail in self.exact:
                suffix_size = max(suffix_size, count)
            if i and tail in self.wildcards:
                suffix_size = max(suffix_size, count + 1)
        if len(parts) <= suffix_size:
            return None
        return ".".join(parts[-suffix_size - 1:])


def nested_urls(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(value, str) and key.casefold() in URL_KEYS:
                if value:
                    yield value
            elif isinstance(value, (dict, list)):
                yield from nested_urls(value)
    elif isinstance(node, list):
        for item in node:
            yield from nested_urls(item)


def history_urls(path):
    if path.suffix == ".json":
        yield from nested_urls(read_json(path))
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if path.suffix == ".jsonl":
                for line in stream:
                    if line.strip():
                        yield from nested_urls(json.loads(line))
            else:
                for row in csv.DictReader(stream):
                    yield from nested_urls(row)


def historical_domains(resolver):
    paths = {REPO_ROOT / row["path"] for row in HISTORICAL_FILE_REGISTRY}
    for pattern in (
        "data/external/*.csv", "experiments/generalization/datasets/*.csv",
        "experiments/phase7/datasets/*.csv", "experiments/phase7/external/datasets/*.csv",
        "experiments/phase7/external/datasets/*.json", "experiments/phase7/external/evidence/*.csv",
        "experiments/phase7/external/evidence/raw_observations_*.jsonl",
    ):
        paths.update(REPO_ROOT.glob(pattern))
    all_domains, bare_suffixes, records = set(), set(), []
    for path in sorted(paths):
        domains, suffixes, unresolved = set(), set(), 0
        urls = set(history_urls(path))
        if not urls:
            raise ValueError(f"No URL fields in historical inventory {path.name}")
        for url in urls:
            try:
                parsed = features.parse_url(url)
                domain = resolver.domain(parsed)
                if domain is None:
                    suffixes.add(parsed.hostname)
                else:
                    domains.add(domain)
            except ValueError:
                unresolved += 1
        all_domains.update(domains)
        bare_suffixes.update(suffixes)
        records.append({
            "path": str(path.relative_to(REPO_ROOT)),
            "sha256": compute_file_sha256(path), "unique_urls": len(urls),
            "resolved_domains": len(domains), "bare_public_suffixes": len(suffixes),
            "unresolved_urls": unresolved,
        })
    return all_domains, bare_suffixes, records


def excluded_domain(domain, history, bare_suffixes):
    if domain in history:
        return True
    parts = domain.split(".")
    return any(".".join(parts[i:]) in bare_suffixes for i in range(len(parts)))


def source_rows(sources):
    with gzip.open(sources / PHRESH, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            url = row["url"]
            if hashlib.sha256(url.encode()).hexdigest() != row["url_sha256"]:
                raise ValueError("PhreshPhish source URL hash mismatch")
            if row["source_label"] not in {"benign", "phish"}:
                raise ValueError("Unexpected label in the PhreshPhish release")
            yield (
                url, "legitimate" if row["source_label"] == "benign" else "phishing",
                "PhreshPhish", row["source_id"], row["collection_date"],
            )
    for filename in CERT_FILES:
        with (sources / filename).open(encoding="utf-8-sig", newline="") as stream:
            for line, row in enumerate(csv.DictReader(stream), start=2):
                yield row["URL"], "phishing", "JPCERT/CC", f"{filename}:{line}", row["date"]


def profile_stratum(parsed):
    if parsed.query:
        return "query_bearing"
    segments = [part for part in parsed.path.split("/") if part]
    if not segments:
        return "homepage"
    return "deep_path" if len(segments) >= 2 else "single_path"


def sample_rank(kind, value):
    return hashlib.sha256(f"{SALT}/{kind}/{value}".encode()).digest()


def select_benchmark(sources, resolver, history, bare_suffixes):
    # Exclude possible label conflicts using both sources, even though only
    # JPCERT/CC phishing records are eligible for the primary sample.
    source_domains = {label: set() for label in QUOTAS}
    best = {label: {} for label in QUOTAS}
    legitimate_queries = {}
    rejections, source_counts = Counter(), Counter()
    for url, label, source, record, observed in source_rows(sources):
        source_counts[f"{source}/{label}"] += 1
        try:
            parsed = features.parse_url(url)
            domain = resolver.domain(parsed)
            observed = datetime.fromisoformat(observed.replace("/", "-")).date().isoformat()
            if domain is None:
                raise ValueError("Host has no registrable domain")
        except ValueError:
            rejections[f"{source}/{label}/unresolved_url_or_date"] += 1
            continue
        source_domains[label].add(domain)
        if label == "phishing" and source != "JPCERT/CC":
            continue
        if excluded_domain(domain, history, bare_suffixes):
            rejections[f"{source}/{label}/historical_domain"] += 1
            continue
        rank = sample_rank("url", url)
        item = (rank, (url, label, domain, profile_stratum(parsed), source, record, observed))
        previous = best[label].get(domain)
        if previous is None or rank < previous[0]:
            best[label][domain] = item
        if label == "legitimate" and parsed.query:
            previous_query = legitimate_queries.get(domain)
            if previous_query is None or rank < previous_query[0]:
                legitimate_queries[domain] = item

    conflicting = source_domains["legitimate"] & source_domains["phishing"]
    rows, eligible_counts = [], {}
    for label, quota in QUOTAS.items():
        eligible = set(best[label]) - conflicting
        eligible_counts[label] = len(eligible)
        if len(eligible) < quota:
            raise ValueError(f"{label}: only {len(eligible)} eligible domains for the fixed {quota}-domain sample")
        if label == "legitimate":
            query_domains = eligible & legitimate_queries.keys()
            eligible_counts["legitimate_query_bearing"] = len(query_domains)
            if len(query_domains) < QUERY_DOMAIN_QUOTA:
                raise ValueError(
                    f"Only {len(query_domains)} eligible legitimate query domains "
                    f"for the fixed {QUERY_DOMAIN_QUOTA}-domain reservation"
                )
            reserved = sorted(query_domains, key=lambda d: (sample_rank("query", d), d))[:QUERY_DOMAIN_QUOTA]
            rows.extend(legitimate_queries[domain][1] for domain in reserved)
            eligible.difference_update(reserved)
            quota -= len(reserved)
        chosen = sorted(eligible, key=lambda d: (sample_rank(label, d), d))[:quota]
        rows.extend(best[label][domain][1] for domain in chosen)
    domains = {row[2] for row in rows}
    if (
        any(excluded_domain(domain, history, bare_suffixes) for domain in domains)
        or len(domains) != len(rows) or len({row[0] for row in rows}) != len(rows)
    ):
        raise ValueError("Locked sample contains domain overlap or duplicate URLs")
    return rows, source_counts, rejections, eligible_counts, len(conflicting)


def pinned_models(candidate):
    frozen = read_json(REPORTS / "m6_operational_readiness_manifest.json")["models"]
    new = read_json(REPORTS / "m6_extractor_random_forest_manifest.json")["candidate"]
    paths = {key: REPO_ROOT / frozen[name]["path"] for key, name in BASELINES.items()}
    paths[MODEL_ID] = candidate
    expected = {key: frozen[name]["sha256"] for key, name in BASELINES.items()}
    expected[MODEL_ID] = new["sha256"]
    if any(compute_file_sha256(path) != expected[key] for key, path in paths.items()):
        raise ValueError("Model SHA-256 does not match the recorded research artifact")
    return paths, expected


def runtime():
    return {
        "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }


def freeze(sources, candidate, output):
    if output.exists():
        raise ValueError("Choose a new benchmark output directory")
    source_files = [sources / name for name in (PSL_FILE, PHRESH, *CERT_FILES)]
    source_hashes = {path.name: compute_file_sha256(path) for path in source_files}
    resolver = PublicSuffixList(sources / PSL_FILE)
    history, bare_suffixes, inventory = historical_domains(resolver)
    rows, source_counts, rejected, eligible, conflicts = select_benchmark(
        sources, resolver, history, bare_suffixes
    )
    _, model_hashes = pinned_models(candidate)
    strata = Counter(f"{row[1]}/{row[3]}" for row in rows)
    if any(not strata[f"legitimate/{name}"] for name in ("homepage", "deep_path", "query_bearing")):
        raise ValueError("Locked sample lacks a required legitimate URL stratum")
    if any(compute_file_sha256(path) != source_hashes[path.name] for path in source_files):
        raise ValueError("A public source snapshot changed during sampling")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "benchmark"
        staged.mkdir()
        path = staged / BENCHMARK
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(FIELDS)
            writer.writerows(rows)
        sample_dates = {
            label: {
                "first": min(row[6] for row in rows if row[1] == label),
                "last": max(row[6] for row in rows if row[1] == label),
            }
            for label in QUOTAS
        }
        lock = {
            "issue": 37, "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "sampling": {
                "method": "Reserve nine legitimate query domains, then select lowest SHA-256 ranks by domain and URL using fixed salt",
                "salt": SALT, "counts": QUOTAS, "stratum_denominators": dict(sorted(strata.items())),
                "observation_dates": sample_dates, "eligible_domains": eligible,
                "cross_label_source_domains": conflicts, "source_counts": dict(source_counts),
                "rejections": dict(rejected),
            },
            "threshold": THRESHOLD, "fpr_ceiling": FPR_CEILING, "recall_margin": RECALL_MARGIN,
            "public_sources": PUBLIC_SOURCES, "source_sha256": source_hashes,
            "historical_dataset_inventory": inventory, "known_historical_domains": len(history),
            "known_historical_bare_suffixes_excluded": len(bare_suffixes),
            "sample_domain_overlap": 0, "duplicate_urls": 0,
            "model_sha256": model_hashes, "benchmark_sha256": compute_file_sha256(path),
            "extractor_sha256": compute_file_sha256(Path(features.__file__)),
            "evaluation_code_sha256": compute_file_sha256(Path(__file__)), "runtime": runtime(),
        }
        write_json(staged / LOCK, lock)
        if output.exists():
            raise ValueError("Benchmark output already exists")
        staged.rename(output)
    print(json.dumps({
        "benchmark_sha256": lock["benchmark_sha256"], "counts": QUOTAS,
        "strata": dict(sorted(strata.items())), "dates": sample_dates, "eligible": eligible,
        "historical_domains": len(history),
        "unresolved_history": sum(item["unresolved_urls"] for item in inventory),
    }, indent=2))


def exact_bounds(count, total, alpha):
    lower = 0.0 if count == 0 else float(beta.ppf(alpha, count, total - count + 1))
    upper = 1.0 if count == total else float(beta.ppf(1 - alpha, count + 1, total - count))
    return lower, upper


def confusion(predicted, phishing):
    tp = int(np.count_nonzero(predicted & phishing))
    fn = int(np.count_nonzero(~predicted & phishing))
    fp = int(np.count_nonzero(predicted & ~phishing))
    tn = int(np.count_nonzero(~predicted & ~phishing))
    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "recall": tp / (tp + fn) if tp + fn else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
    }


def evaluate(benchmark, candidate, output):
    if output.exists():
        raise ValueError("Choose a new report path")
    lock_path = benchmark / LOCK
    lock = read_json(lock_path)
    committed_lock = REPORTS / LOCK
    if not committed_lock.is_file() or compute_file_sha256(lock_path) != compute_file_sha256(committed_lock):
        raise ValueError("Commit the matching preregistration lock before scoring")
    if (
        (lock["threshold"], lock["fpr_ceiling"], lock["recall_margin"])
        != (THRESHOLD, FPR_CEILING, RECALL_MARGIN)
        or lock["runtime"] != runtime()
    ):
        raise ValueError("Preregistered settings or runtime changed")
    tracked = {
        benchmark / BENCHMARK: lock["benchmark_sha256"],
        Path(features.__file__): lock["extractor_sha256"],
        Path(__file__): lock["evaluation_code_sha256"],
    }
    models, hashes = pinned_models(candidate)
    if hashes != lock["model_sha256"]:
        raise ValueError("Pinned models differ from the benchmark lock")
    tracked.update({path: hashes[key] for key, path in models.items()})
    if any(compute_file_sha256(path) != expected for path, expected in tracked.items()):
        raise ValueError("A preregistered input hash changed before scoring")

    with (benchmark / BENCHMARK).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if Counter(row["label"] for row in rows) != QUOTAS:
        raise ValueError("Benchmark label counts differ from the fixed sample")
    frames, failures = [], Counter()
    for row in rows:
        try:
            frames.append(features.extract_url_features(row["url"]))
        except ValueError:
            failures[f"{row['label']}/{row['stratum']}"] += 1
    report = {
        "lock_sha256": compute_file_sha256(lock_path), "threshold": THRESHOLD,
        "extraction_failures": dict(failures), "coverage": len(frames),
        "total": len(rows), "decision": "INCONCLUSIVE",
    }
    if not failures:
        matrix = pd.DataFrame(frames, columns=features.FEATURE_NAMES)
        if not np.isfinite(matrix.to_numpy()).all():
            raise ValueError("Non-finite features in the locked benchmark")
        mask = np.array([row["label"] == "phishing" for row in rows])
        strata = np.array([row["stratum"] for row in rows])
        predictions, versions, metrics = {}, {}, {}
        for name, path in models.items():
            model, versions[name] = load_model(path)
            scores = model.predict_proba(matrix)[:, list(model.classes_).index(0)]
            if len(scores) != len(rows) or not np.isfinite(scores).all():
                raise ValueError(f"Incomplete score coverage for {name}")
            predictions[name] = scores >= THRESHOLD
            counts = confusion(predictions[name], mask)
            metrics[name] = {
                **counts,
                "fpr_upper_95": exact_bounds(counts["fp"], QUOTAS["legitimate"], 0.05)[1],
                "recall_lower_95": exact_bounds(counts["tp"], QUOTAS["phishing"], 0.05)[0],
                "by_stratum": {
                    stratum: confusion(predictions[name][strata == stratum], mask[strata == stratum])
                    for stratum in sorted(set(strata))
                },
            }
        primary = metrics[MODEL_ID]
        paired = {}
        for name in BASELINES:
            new_only = int(np.count_nonzero(predictions[MODEL_ID] & ~predictions[name] & mask))
            old_only = int(np.count_nonzero(predictions[name] & ~predictions[MODEL_ID] & mask))
            n = QUOTAS["phishing"]
            paired[name] = {
                "candidate_only_phishing_detections": new_only,
                "baseline_only_phishing_detections": old_only,
                "recall_difference": (new_only - old_only) / n,
                "recall_difference_lower_95": (
                    exact_bounds(new_only, n, 0.025)[0] - exact_bounds(old_only, n, 0.025)[1]
                ),
                "fpr_difference": primary["fpr"] - metrics[name]["fpr"],
            }
        if primary["fpr"] > FPR_CEILING or any(x["recall_difference"] < RECALL_MARGIN for x in paired.values()):
            report["decision"] = "FAIL"
        elif primary["fpr_upper_95"] <= FPR_CEILING and all(
            x["recall_difference_lower_95"] >= RECALL_MARGIN for x in paired.values()
        ) and not any(
            entry["unresolved_urls"] for entry in lock["historical_dataset_inventory"]
        ):
            report["decision"] = "PASS"
        report.update({
            "models": metrics, "paired_candidate_minus_baseline": paired,
            "baseline_sklearn_versions_from_warnings": versions,
        })
    if any(compute_file_sha256(path) != expected for path, expected in tracked.items()):
        raise ValueError("A preregistered input hash changed after scoring")
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "decision": report["decision"],
        "metrics": {k: {m: v for m, v in x.items() if m != "by_stratum"} for k, x in report.get("models", {}).items()},
        "paired": report.get("paired_candidate_minus_baseline", {}),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("freeze", "score"):
        command = commands.add_parser(name)
        command.add_argument("inputs", type=Path)
        command.add_argument("candidate", type=Path)
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(REPO_ROOT):
        parser.error("Write raw benchmark data and evaluation output outside the checkout")
    action = freeze if args.command == "freeze" else evaluate
    action(args.inputs, args.candidate, args.output)


if __name__ == "__main__":
    main()
