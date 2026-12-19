"""Bounded exact integer feasibility reference for Issue #42 synthetic fixtures.

There is no real-data entry point, quota override, model access or release output.
This small reference solver is not the production-scale solver required by v1.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from .audit_issue42_synthetic import evaluate, publish_noreplace
from .common import (
    AuditError, FixtureInputs, MODE, POLICY_SHA256, _read_local, canonical_json,
    digest, load_policy,
)
from .domain_verification import split_role
from .evidence_ingestion import EvidenceInputs
from .verify_issue42_synthetic import verify_domain_logic

SOLVER = "issue42-binary-reference-v1"
MAX_CANDIDATES_PER_ROLE = 60
MAX_NODES_PER_ROLE = 100_000
ROLES = ("train", "validation")
UNKNOWN = "other_unknown"


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    component: str
    role: str
    stratum: str
    family: str
    category: str
    rank: tuple


@dataclass(frozen=True)
class Quota:
    strata: dict[str, int]
    source_floor_count: int
    source_floor: int
    source_cap: int
    known_category_floor_count: int
    category_floor: int
    category_cap: int
    unknown_cap: int

    @property
    def total(self):
        return sum(self.strata.values())


def quota_for(sampling, role):
    """Convert frozen fractional constraints to exact integer counts."""
    targets = sampling["exact_domain_targets"][role]
    total = targets["total"]
    strata = {k: v for k, v in targets.items() if k != "total"}
    if sum(strata.values()) != total:
        raise AuditError("frozen quota total mismatch")

    def amount(name, *, floor_requirement=False):
        n = total * Fraction(str(sampling[name]))
        return -(-n.numerator // n.denominator) if floor_requirement else n.numerator // n.denominator

    return Quota(
        strata, sampling["source_family_min_count_meeting_floor_per_split"],
        amount("source_family_qualifying_min_fraction_per_split", floor_requirement=True),
        amount("source_family_max_fraction_per_split"),
        sampling["known_category_min_count_meeting_floor_per_split"],
        amount("known_category_qualifying_min_fraction_per_split", floor_requirement=True),
        amount("category_max_fraction_per_split"),
        amount("other_unknown_max_fraction_per_split"),
    )


def _distinct_counts(rows, field):
    groups = defaultdict(set)
    for row in rows:
        groups[getattr(row, field)].add(row.component)
    return {key: len(value) for key, value in sorted(groups.items())}


def coverage(rows, quota):
    """Necessary (not sufficient) upper bounds; never count a group twice per bucket."""
    by_stratum = _distinct_counts(rows, "stratum")
    by_source = _distinct_counts(rows, "family")
    by_category = _distinct_counts(rows, "category")
    components = len({row.component for row in rows})
    deficits = {
        f"stratum:{key}": target - by_stratum.get(key, 0)
        for key, target in quota.strata.items() if by_stratum.get(key, 0) < target
    }
    if components < quota.total:
        deficits["total_distinct_components"] = quota.total - components
    sources = sum(n >= quota.source_floor for n in by_source.values())
    categories = sum(n >= quota.category_floor for k, n in by_category.items() if k != UNKNOWN)
    if sources < quota.source_floor_count:
        deficits["source_families_meeting_floor"] = quota.source_floor_count - sources
    if categories < quota.known_category_floor_count:
        deficits["known_categories_meeting_floor"] = quota.known_category_floor_count - categories
    return {
        "eligible_rows": len(rows), "eligible_components": components,
        "component_upper_bounds_by_stratum": {k: by_stratum.get(k, 0) for k in sorted(quota.strata)},
        "component_upper_bounds_by_family": by_source,
        "component_upper_bounds_by_category": by_category,
        "necessary_condition_shortfalls": deficits,
    }


class _SearchLimit(Exception):
    pass


def solve_role(rows, quota, *, max_candidates=MAX_CANDIDATES_PER_ROLE, max_nodes=MAX_NODES_PER_ROLE):
    """Exact 0/1 reference search, prefer inclusion of earlier canonical ranks.

    Inclusion-first depth-first search is sequential feasibility fixing: a
    candidate is omitted only after the entire inclusion branch is disproven.
    Exhaustion of the deterministic resource limit is UNKNOWN, not infeasible.
    The optional limits serve only reference/unit tests; CLI uses fixed constants.
    """
    rows = sorted(rows, key=lambda row: (row.rank, row.candidate_id))
    if (len({row.candidate_id for row in rows}) != len(rows)
            or len({row.role for row in rows}) > 1
            or any(row.stratum not in quota.strata for row in rows)):
        raise AuditError("invalid reference solver input")
    evidence = coverage(rows, quota)
    result = {"coverage": evidence, "nodes_visited": 0, "selected_ids": [],
              "selected_counts": None}
    if evidence["necessary_condition_shortfalls"]:
        return {**result, "status": "INFEASIBLE_PROVEN", "basis": "necessary_condition_shortfall"}
    if len(rows) > max_candidates:
        return {**result, "status": "UNKNOWN_RESOURCE_LIMIT", "basis": "candidate_limit"}

    strata, sources, categories = Counter(), Counter(), Counter()
    groups, selected = set(), []
    nodes = 0

    def visit(index):
        nonlocal nodes
        if nodes >= max_nodes:
            raise _SearchLimit
        nodes += 1
        if len(selected) == quota.total:
            return (all(strata[k] == n for k, n in quota.strata.items())
                    and sum(n >= quota.source_floor for n in sources.values()) >= quota.source_floor_count
                    and sum(n >= quota.category_floor for k, n in categories.items()
                            if k != UNKNOWN) >= quota.known_category_floor_count)
        if index == len(rows):
            return False
        # Optimistic suffix bounds ignore interactions across strata and
        # diversity; they can rule out branches but never certify feasibility.
        remaining = [r for r in rows[index:] if r.component not in groups]
        if len({r.component for r in remaining}) < quota.total - len(selected):
            return False
        suffix = _distinct_counts(remaining, "stratum")
        if any(strata[k] + suffix.get(k, 0) < n for k, n in quota.strata.items()):
            return False
        row = rows[index]
        category_cap = min(quota.unknown_cap, quota.category_cap) if row.category == UNKNOWN else quota.category_cap
        if (row.component not in groups and strata[row.stratum] < quota.strata[row.stratum]
                and sources[row.family] < quota.source_cap and categories[row.category] < category_cap):
            groups.add(row.component)
            selected.append(row)
            strata[row.stratum] += 1
            sources[row.family] += 1
            categories[row.category] += 1
            if visit(index + 1):
                return True
            categories[row.category] -= 1
            sources[row.family] -= 1
            strata[row.stratum] -= 1
            selected.pop()
            groups.remove(row.component)
        return visit(index + 1)

    try:
        feasible = visit(0)
    except _SearchLimit:
        return {**result, "nodes_visited": nodes, "status": "UNKNOWN_RESOURCE_LIMIT", "basis": "node_limit"}
    if not feasible:
        return {**result, "nodes_visited": nodes, "status": "INFEASIBLE_PROVEN", "basis": "exhaustive_search"}
    counts = {
        "strata": dict(sorted((k, n) for k, n in strata.items() if n)),
        "families": dict(sorted((k, n) for k, n in sources.items() if n)),
        "categories": dict(sorted((k, n) for k, n in categories.items() if n)),
        "components": len(groups),
    }
    chosen = [row.candidate_id for row in selected]
    return {**result, "nodes_visited": nodes, "status": "FEASIBLE_REFERENCE",
            "basis": "canonical_inclusion_first_search", "selected_ids": chosen, "selected_counts": counts}


def solve_selection(rows, quotas):
    """Never reassign roles, reuse a component, or publish a partial selection."""
    seen = {}
    ids = set()
    for row in rows:
        if (row.role not in ROLES or row.candidate_id in ids
                or seen.setdefault(row.component, row.role) != row.role):
            raise AuditError("invalid or cross-role component in selection input")
        ids.add(row.candidate_id)
    results = {role: solve_role([row for row in rows if row.role == role], quotas[role]) for role in ROLES}
    statuses = {r["status"] for r in results.values()}
    if statuses == {"FEASIBLE_REFERENCE"}:
        status = "SYNTHETIC_REFERENCE_FEASIBLE"
    elif "INFEASIBLE_PROVEN" in statuses:
        status = "SYNTHETIC_SHORTFALL_PROVEN"
    else:
        status = "SYNTHETIC_SEARCH_INDETERMINATE"
    if status != "SYNTHETIC_REFERENCE_FEASIBLE":
        for result in results.values():
            # Never export a one-sided or interrupted selection.
            result["selected_ids"] = []
            result["selected_counts"] = None
    return {"selection_status": status, "roles": results}


def build_report(bundle, policy):
    """Recompute validated eligibility (do not trust a hand-authored audit)."""
    audit, queue = evaluate(bundle, policy)
    domain_checks = verify_domain_logic(bundle, audit, queue, policy)
    evidence = EvidenceInputs(bundle, policy)
    sampling = policy["sampling"]
    seed = sampling["seed"]
    rows = []
    for rec in audit["records"]:
        if rec["status"] != "SYNTHETIC_EVIDENCE_AND_DOMAIN_ELIGIBLE":
            continue
        cand = evidence.candidates[rec["candidate_id"]]
        source = evidence.sources[cand["source_id"]]
        rank_fields = (seed, "candidate", rec["url_sha256"], source["snapshot_sha256"], cand["record_id"])
        rank = (digest("\n".join(rank_fields).encode("utf-8")), rank_fields, rec["candidate_id"])
        role = split_role(seed, rec["component_sha256"])
        if role != rec["synthetic_role"]:
            raise AuditError("synthetic role mismatch")
        rows.append(Candidate(rec["candidate_id"], rec["component_sha256"], role,
                              rec["stratum"], source["family"], cand["category"], rank))
    quotas = {role: quota_for(sampling, role) for role in ROLES}
    selection = solve_selection(rows, quotas)
    return {
        "schema": "issue42-synthetic-selection-v1", "mode": MODE,
        "contract_sha256": POLICY_SHA256, "input_manifest_sha256": digest(bundle.manifest_raw),
        "input_sha256": bundle.hashes, "synthetic_audit_sha256": digest(canonical_json(audit)),
        "synthetic_domain_checks": domain_checks,
        "solver": {"id": SOLVER, "implementation_sha256": digest(Path(__file__).read_bytes()),
                   "workers": 1, "max_candidates_per_role": MAX_CANDIDATES_PER_ROLE,
                   "max_nodes_per_role": MAX_NODES_PER_ROLE},
        "frozen_targets": sampling["exact_domain_targets"],
        "qualification_status": "BLOCKED_ACTIVATION", "qualified_dataset": False,
        "real_admissions": 0, "dataset_partitions_written": False,
        **selection,
        "limitations": [
            "Only simulated evidence, synthetic PSL and fictional exclusions were validated.",
            "The bounded reference search is not a production-scale feasibility solver or independent release verifier.",
            "A feasible reference selection is not a qualified dataset; no collection or model activity is authorized.",
        ],
    }


def run(fixture, output):
    solver_sha = digest(Path(__file__).read_bytes())
    policy = load_policy()
    bundle = FixtureInputs(fixture)
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise AuditError("choose a new output directory")
    output = output.parent.resolve() / output.name
    if output.is_relative_to(bundle.root):
        raise AuditError("output cannot be inside immutable fixture inputs")
    report = build_report(bundle, policy)
    if report["solver"]["implementation_sha256"] != solver_sha:
        raise AuditError("solver implementation changed during selection")
    raw = canonical_json(report)
    expected = {"selection.json": raw, "output-manifest.json": canonical_json({
        "mode": MODE, "qualified_dataset": False, "outputs": {"selection.json": digest(raw)}})}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "selection"
        staged.mkdir()
        for name, content in expected.items():
            (staged / name).write_bytes(content)
        bundle.recheck()
        if digest(Path(__file__).read_bytes()) != report["solver"]["implementation_sha256"]:
            raise AuditError("solver implementation changed before publication")
        if ({p.name for p in staged.iterdir()} != set(expected)
                or any(_read_local(staged.resolve(), name) != content for name, content in expected.items())):
            raise AuditError("staged selection output changed before publication")
        publish_noreplace(staged, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run(args.fixture, args.output)
    except (AuditError, OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"Selection blocked: {exc if isinstance(exc, AuditError) else 'invalid or inaccessible input'}\n")
    print(f"{report['selection_status']}; real activation remains BLOCKED. No dataset partitions written.")


if __name__ == "__main__":
    main()
