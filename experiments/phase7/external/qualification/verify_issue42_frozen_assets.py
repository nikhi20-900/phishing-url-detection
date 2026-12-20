"""Read-only local byte-integrity preflight; never authorizes real activation.

No URLs, records, model objects or archives are decoded. Only the pinned
historical JSON *metadata* anchors are parsed. Missing restricted artifacts
remain missing; there is no acquisition or fallback to synthetic substitutes.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import os
import stat
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .common import (AuditError, DOCUMENT_SHA256, POLICY_SHA256, ROOT,
                     canonical_json, decode_json, digest, fields, load_policy, sha_id)

REPORTS = "experiments/phase7/reports"
PREFIX = "m6_issue42_dataset_qualification_contract_v1"
LOCK = f"{REPORTS}/m6_fresh_external_lock.json"
PARITY = f"{REPORTS}/m6_stage4_parity_dataset_manifest.json"
TRAINING = f"{REPORTS}/m6_extractor_random_forest_manifest.json"
# Supplemental historical anchors, from commits 3594d507 / 4e55fefe.
# The parity digest is also recorded in the #35 training manifest.
PARITY_SHA = "824bf626f36499f91173aeb91f754fc7ab79535f5af897842727e7783e363f7e"
TRAINING_SHA = "c2a0a4b44b3048a083f918a2d9019dd1068dd207493e0c86069220a9af373112"
SOURCE_FILES = ("public_suffix_list.dat", "phreshphish_test_url_metadata.csv.gz",
                "202606.csv", "202607.csv", "202608.csv", "202609.csv")
SPLITS = ("train", "val", "internal_test")
MAX_ANCHOR_BYTES = 2 * 1024 * 1024
MAX_ASSET_BYTES = 512 * 1024 * 1024
CHUNK = 1024 * 1024
GATES = {"G0": "BLOCKED_ACTIVATION", "G1": "BLOCKED_SHORTFALL",
         "G2": "BLOCKED_EVIDENCE", "G3": "BLOCKED_INDEPENDENCE",
         "G4": "BLOCKED_REPRODUCIBILITY", "G5": "BLOCKED_REVIEW"}


@dataclass(frozen=True)
class Asset:
    scope: str
    path: str
    sha256: str


@dataclass(frozen=True)
class Observation:
    status: str
    observed_sha256: str | None = None
    identity: tuple | None = None


def _relative(path):
    """Only canonical POSIX relative paths from the trusted lock plan."""
    if not isinstance(path, str) or not path or "\\" in path or "\x00" in path:
        raise AuditError("invalid locked asset path")
    p = PurePosixPath(path)
    if p.is_absolute() or p.as_posix() != path or any(x in (".", "..") for x in p.parts) or not p.parts:
        raise AuditError("invalid locked asset path")
    return p.parts


def _anchors(root, path, expected):
    """Metadata anchors only; their digest is checked *before* JSON decoding."""
    parts = _relative(path)
    root_fd = _open_root(root)
    try:
        result, raw = _read_file(root_fd, parts, retain=True, limit=MAX_ANCHOR_BYTES)
    finally:
        os.close(root_fd)
    if result.status != "READ" or result.observed_sha256 != sha_id(expected):
        raise AuditError("missing, altered or inaccessible historical metadata anchor")
    return decode_json(raw)


def _validate_plan(assets):
    seen = set()
    for a in assets:
        if a.scope not in ("repository", "restricted"):
            raise AuditError("invalid locked asset scope")
        _relative(a.path)
        sha_id(a.sha256)
        key = (a.scope, a.path)
        if key in seen:
            raise AuditError("duplicate locked asset path")
        seen.add(key)
    return tuple(sorted(assets, key=lambda a: (a.scope, a.path)))


def plan_from_frozen_metadata():
    """Derive expectations from immutable policy and authenticated history."""
    policy = load_policy()
    frozen = policy["frozen_historical_sha256"]
    independence = policy["independence"]
    lock = _anchors(ROOT, LOCK, frozen["issue37_lock"])
    parity = _anchors(ROOT, PARITY, PARITY_SHA)
    training = _anchors(ROOT, TRAINING, TRAINING_SHA)
    models = {key: frozen[key] for key in ("E0", "E4", "extractor_random_forest")}
    if (lock["issue"] != 37 or lock["model_sha256"] != models
            or lock["benchmark_sha256"] != independence["issue37_benchmark_sha256"]
            or lock["extractor_sha256"] != frozen["src/features.py"]
            or lock["sampling"]["counts"] != independence["exact_issue37_benchmark_class_counts"]
            or lock["known_historical_bare_suffixes_excluded"] != independence["historical_bare_suffix_namespaces_excluded_at_issue37"]):
        raise AuditError("historical lock disagrees with frozen qualification policy")
    sources = fields(lock["source_sha256"], SOURCE_FILES)
    if sources["public_suffix_list.dat"] != independence["full_psl_sha256"]:
        raise AuditError("historical full PSL lock disagrees with policy")
    inventory = lock["historical_dataset_inventory"]
    if (not isinstance(inventory, list)
            or len(inventory) != independence["historical_inventory_files_in_issue37_lock"]):
        raise AuditError("incomplete frozen historical inventory")
    if sum(row["unresolved_urls"] for row in inventory) != independence["historical_raw_feed_unresolved_at_issue37"]:
        raise AuditError("historical residual lineage differs")
    assets = [
        Asset("repository", f"{REPORTS}/{PREFIX}.md", DOCUMENT_SHA256),
        Asset("repository", f"{REPORTS}/{PREFIX}.json", POLICY_SHA256),
        Asset("repository", LOCK, frozen["issue37_lock"]),
        Asset("repository", f"{REPORTS}/m6_fresh_external_results.json", frozen["issue37_results"]),
        Asset("repository", f"{REPORTS}/m6_external_false_positive_audit.json", frozen["issue39_original_audit"]),
        Asset("repository", "models/random_forest_model.joblib", models["E0"]),
        Asset("repository", "models/phase7_candidates/rf_augmented_e4.joblib", models["E4"]),
        Asset("repository", "src/features.py", frozen["src/features.py"]),
        Asset("repository", "experiments/phase7/external/evaluation/evaluate_fresh_external.py",
              lock["evaluation_code_sha256"]),
        Asset("repository", PARITY, PARITY_SHA),
        Asset("repository", TRAINING, TRAINING_SHA),
        Asset("restricted", "issue37/fresh_external_benchmark.csv", lock["benchmark_sha256"]),
        Asset("restricted", "issue35/rf_extractor_phase7.joblib", models["extractor_random_forest"]),
    ]
    history = {}
    for row in inventory:
        fields(row, ["path", "sha256", "unique_urls", "resolved_domains", "bare_public_suffixes", "unresolved_urls"])
        path = row["path"]
        _relative(path)
        if path in history:
            raise AuditError("duplicate historical inventory entry")
        history[path] = sha_id(row["sha256"])
        assets.append(Asset("repository", path, history[path]))
    assets.extend(Asset("restricted", f"issue37-sources/{name}", sources[name]) for name in SOURCE_FILES)
    # #33's derived partitions must be checked in addition to their exact
    # base splits. Verify the #35 manifest cross-reference, not an invented lock.
    if (parity["extractor_sha256"] != frozen["src/features.py"]
            or training["extractor_sha256"] != frozen["src/features.py"]
            or training["dataset_manifest_sha256"] != PARITY_SHA
            or training["candidate"]["sha256"] != models["extractor_random_forest"]
            or training["candidate"]["artifact"] != "rf_extractor_phase7.joblib"):
        raise AuditError("derived split or candidate provenance differs")
    for name in ("E0", "E4"):
        baseline = training["baselines"][name]
        if baseline["sha256_before_and_after"] != models[name]:
            raise AuditError("candidate training baseline differs from frozen model")
    splits = fields(parity["splits"], SPLITS)
    trained = fields(training["splits_used"], ["train", "val"])
    for name in SPLITS:
        row = splits[name]
        filename = f"{name}.csv"
        if (row["input_file"] != filename or row["output_file"] != filename
                or row["input_sha256"] != history[f"experiments/phase7/datasets/splits/{filename}"]):
            raise AuditError("derived split does not bind frozen historical input")
        if name in trained and (trained[name]["output_file"] != filename
                                or trained[name]["output_sha256"] != row["output_sha256"]
                                or trained[name]["output_rows"] != row["output_rows"]):
            raise AuditError("candidate training manifest disagrees with derived split")
        assets.append(Asset("restricted", f"issue33/{filename}", row["output_sha256"]))
    return _validate_plan(assets)


def _flags():
    if not all(hasattr(os, flag) for flag in ("O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK")):
        raise AuditError("safe local descriptor traversal is unavailable")
    return os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY


def _open_root(path):
    """Open all root path components without following symlinks (POSIX)."""
    p = Path(os.path.abspath(path))
    fd = os.open("/", _flags())
    try:
        for part in p.parts[1:]:
            nxt = os.open(part, _flags(), dir_fd=fd)
            os.close(fd)
            fd = nxt
        return fd
    except BaseException:
        os.close(fd)
        raise


def _identity(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _error_status(exc):
    if exc.errno == errno.ENOENT:
        return "MISSING"
    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
        return "UNSAFE_PATH"
    return "UNREADABLE"


def _read_file(root_fd, parts, *, retain=False, limit=MAX_ASSET_BYTES):
    """Stream only regular local files with bounded memory and no link traversal."""
    fd = os.dup(root_fd)
    file_fd = None
    try:
        for part in parts[:-1]:
            nxt = os.open(part, _flags(), dir_fd=fd)
            os.close(fd)
            fd = nxt
        # O_NONBLOCK keeps a named pipe from blocking before the regular-file check.
        entry = os.stat(parts[-1], dir_fd=fd, follow_symlinks=False)
        if not stat.S_ISREG(entry.st_mode):
            return Observation("UNSAFE_PATH"), None
        file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        before = os.fstat(file_fd)
        if not stat.S_ISREG(before.st_mode):
            return Observation("UNSAFE_PATH"), None
        if _identity(entry) != _identity(before):
            return Observation("CHANGED"), None
        if before.st_size > limit:
            return Observation("RESOURCE_LIMIT"), None
        h, total = hashlib.sha256(), 0
        chunks = [] if retain else None
        while True:
            content = os.read(file_fd, min(CHUNK, limit + 1 - total))
            if not content:
                break
            total += len(content)
            if total > limit:
                return Observation("RESOURCE_LIMIT"), None
            h.update(content)
            if retain:
                chunks.append(content)
        after = os.fstat(file_fd)
        named = os.stat(parts[-1], dir_fd=fd, follow_symlinks=False)
        if total != before.st_size or _identity(before) != _identity(after) or _identity(before) != _identity(named):
            return Observation("CHANGED"), None
        return Observation("READ", h.hexdigest(), _identity(before)), b"".join(chunks) if retain else None
    except OSError as exc:
        return Observation(_error_status(exc)), None
    finally:
        if file_fd is not None:
            os.close(file_fd)
        os.close(fd)


def _scan(scope_assets, root):
    if root is None:
        return None, {a.path: Observation("NOT_SUPPLIED") for a in scope_assets}
    try:
        fd = _open_root(root)
    except OSError as exc:
        return None, {a.path: Observation(_error_status(exc)) for a in scope_assets}
    try:
        d = os.fstat(fd)
        identity = (d.st_dev, d.st_ino)
        observed = {a.path: _read_file(fd, _relative(a.path))[0] for a in scope_assets}
    finally:
        os.close(fd)
    return identity, observed


def compare_assets(assets, repository, restricted=None):
    """Two complete byte scans; statuses never imply domain/label verification."""
    assets = _validate_plan(assets)
    by_scope = {scope: tuple(a for a in assets if a.scope == scope)
                for scope in ("repository", "restricted")}
    roots = {"repository": repository, "restricted": restricted}
    first = {scope: _scan(rows, roots[scope]) for scope, rows in by_scope.items()}
    second = {scope: _scan(rows, roots[scope]) for scope, rows in by_scope.items()}
    results = []
    for a in assets:
        identity, old = first[a.scope]
        new_identity, new = second[a.scope]
        observation = old[a.path]
        if identity != new_identity or observation != new[a.path]:
            status, actual = "CHANGED", None
        elif observation.status == "READ":
            actual = observation.observed_sha256
            status = "MATCH" if actual == a.sha256 else "MISMATCH"
        else:
            status, actual = observation.status, None
        results.append({"scope": a.scope, "path": a.path, "expected_sha256": a.sha256,
                        "observed_sha256": actual, "status": status})
    return results


def inspect(restricted=None):
    if restricted is not None:
        repo_path = Path(os.path.abspath(ROOT))
        private_path = Path(os.path.abspath(restricted))
        if (repo_path == private_path or repo_path.is_relative_to(private_path)
                or private_path.is_relative_to(repo_path)):
            raise AuditError("restricted asset root must be separate from the checkout")
    assets = plan_from_frozen_metadata()
    results = compare_assets(assets, ROOT, restricted)
    if assets != plan_from_frozen_metadata():
        raise AuditError("frozen metadata plan changed during verification")
    counts = dict(sorted(Counter(row["status"] for row in results).items()))
    return {"schema": "issue42-frozen-asset-integrity-v1", "mode": "READ_ONLY_FROZEN_ASSET_INTEGRITY",
            "contract_sha256": POLICY_SHA256, "document_sha256": DOCUMENT_SHA256,
            "plan_sha256": digest(canonical_json([a.__dict__ for a in assets])),
            "assets": results, "counts": counts, "required_assets": len(assets),
            "all_required_bytes_matched": counts == {"MATCH": len(assets)},
            "real_activation_authorized": False, "qualified_dataset": False, "real_admissions": 0,
            "qualification_status": "BLOCKED_ACTIVATION", "real_gates": GATES.copy(),
            "limitations": ["Byte equality only; no source rights, labels, scope, domain overlap, lineage or actual approval verified.",
                            "Restricted bytes are never acquired; missing assets remain blocking.",
                            "Two scans detect observed changes, not an active same-privilege writer or execution attestation.",
                            "No model deserialization, parsing of raw records, evaluation, training or threshold selection."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restricted-root", type=Path, help="optional authorized existing local assets; no acquisition")
    args = parser.parse_args()
    try:
        result = inspect(args.restricted_root)
        raw = canonical_json(result)
    except (AuditError, OSError, ValueError, TypeError, KeyError, RecursionError):
        parser.exit(2, "Frozen asset preflight blocked: invalid or inaccessible locked metadata\n")
    print(raw.decode(), end="")
    if not result["all_required_bytes_matched"]:
        parser.exit(3, "Frozen asset preflight incomplete; real activation remains blocked\n")


if __name__ == "__main__":
    main()
