"""Rebuild Phase 7 split features from raw URLs using the serving extractor."""

import argparse
from collections import Counter
import csv
from ipaddress import ip_address
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.phase7.training.build_dataset import compute_file_sha256
from src import features, psl_snapshot
from src.evaluate_domain_split import extract_registered_domain

REPO_ROOT = Path(__file__).resolve().parents[3]
SPLITS_DIR = REPO_ROOT / "experiments/phase7/datasets/splits"
SPLITS = ("train", "val", "internal_test")
INPUT_COLUMNS = ("url", "label", "source_dataset")
OUTPUT_COLUMNS = (
    "url", *features.FEATURE_NAMES, "label", "source_dataset", "registered_domain"
)


def rebuild_split(source, destination):
    """Preserve accepted rows in source order and count rejections by reason."""
    recorded_groups, snapshot_groups = set(), set()
    counts = {"0": 0, "1": 0}
    rejected = Counter()
    with source.open(encoding="utf-8", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if not set(INPUT_COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError(f"{source.name} is missing required columns")

        with destination.open("w", encoding="utf-8", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
            writer.writeheader()
            for row in reader:
                url, label, source_dataset = (row[column] for column in INPUT_COLUMNS)
                if label not in counts:
                    rejected["invalid_label"] += 1
                    continue
                try:
                    parsed = features.parse_url(url)
                except ValueError:
                    rejected["invalid_url"] += 1
                    continue

                values = features.extract_url_features(url)
                domain = extract_registered_domain(url)
                if parsed.is_ip:
                    snapshot_domain = str(ip_address(parsed.hostname))
                else:
                    snapshot_domain = psl_snapshot.extract_psl_registered_domain(
                        f"https://{parsed.hostname}"
                    )
                if not snapshot_domain:
                    raise ValueError(f"Could not resolve a registered domain in {source.name}")

                recorded_groups.add(domain)
                snapshot_groups.add(snapshot_domain)
                counts[label] += 1
                writer.writerow({
                    "url": url,
                    **values,
                    "label": label,
                    "source_dataset": source_dataset,
                    "registered_domain": domain,
                })

    rows_written = sum(counts.values())
    if not rows_written:
        raise ValueError(f"No valid rows in {source.name}")
    return {
        "input_rows": rows_written + sum(rejected.values()),
        "output_rows": rows_written,
        "class_counts": counts,
        "rejected_rows_by_reason": dict(rejected),
        "registered_domain_count": len(recorded_groups),
        "snapshot_registered_domain_count": len(snapshot_groups),
    }, recorded_groups, snapshot_groups


def build_dataset(splits_dir, output_dir):
    """Publish a complete build only after validating provenance and separation."""
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise ValueError("Output directory already exists")
    sources = {split: splits_dir / f"{split}.csv" for split in SPLITS}
    extractor = Path(features.__file__)
    snapshot = Path(psl_snapshot.__file__)
    domain_resolver = REPO_ROOT / "src/evaluate_domain_split.py"
    tracked = (*sources.values(), extractor, snapshot, domain_resolver, Path(__file__))
    hashes = {path: compute_file_sha256(path) for path in tracked}

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        split_stats, split_domains = {}, {}
        for split, source in sources.items():
            destination = staging / source.name
            stats, historical, independent = rebuild_split(source, destination)
            split_stats[split] = {
                **stats,
                "input_file": source.name,
                "input_sha256": hashes[source],
                "output_file": destination.name,
                "output_sha256": compute_file_sha256(destination),
            }
            split_domains[split] = {"phase7_m2": historical, "curated_psl": independent}

        overlaps = {}
        for left, right in combinations(SPLITS, 2):
            pair = f"{left}/{right}"
            overlaps[pair] = {
                method: len(domains & split_domains[right][method])
                for method, domains in split_domains[left].items()
            }
            if any(overlaps[pair].values()):
                raise ValueError(f"Registered-domain overlap between {pair}: {overlaps[pair]}")

        if any(compute_file_sha256(path) != sha for path, sha in hashes.items()):
            raise ValueError("An input or source file changed during the build")

        manifest = {
            "feature_names": features.FEATURE_NAMES,
            "class_mapping": {"0": "phishing", "1": "legitimate"},
            "extractor_sha256": hashes[extractor],
            "builder_sha256": hashes[Path(__file__)],
            "registered_domain_audit": {
                "phase7_m2_resolver_sha256": hashes[domain_resolver],
                "curated_psl_version": psl_snapshot.PSL_SNAPSHOT_VERSION,
                "curated_psl_sha256": hashes[snapshot],
                "pairwise_overlap_counts": overlaps,
            },
            "splits": split_stats,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        if output_dir.exists():
            raise ValueError("Output directory already exists")
        staging.rename(output_dir)

    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory outside this checkout")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(REPO_ROOT):
        parser.error("Choose an output directory outside the checkout")
    manifest = build_dataset(SPLITS_DIR, args.output)
    for split, stats in manifest["splits"].items():
        print(f"{split}: {stats['output_rows']:,} rows, {stats['rejected_rows_by_reason']}")
    print(f"Manifest written to {args.output / 'manifest.json'}")


if __name__ == "__main__":
    main()
