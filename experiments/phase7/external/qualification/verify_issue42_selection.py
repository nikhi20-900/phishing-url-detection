"""Independent, bounded synthetic selection-claim verification.

No producer solver import or invocation. Input eligibility replays the earlier
synthetic evidence primitives and independent domain checks. This is not a
real release verifier, a solver trace authentication, or activation approval.
"""
from __future__ import annotations

import argparse
import stat
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import comb, ceil, floor
from pathlib import Path

from .audit_issue42_synthetic import evaluate
from .common import (
    AuditError, FixtureInputs, MODE, POLICY_SHA256, _read_local,
    canonical_json, decode_json, digest, fields, identifier, load_policy, sha_id,
)
from .evidence_ingestion import EvidenceInputs
from .verify_issue42_synthetic import verify_domain_logic

ROLES = ("train", "validation")
UNKNOWN = "other_unknown"
SCHEMA = "issue42-synthetic-scalable-v1"
SOLVER_FILE = Path(__file__).with_name("select_issue42_scalable.py")
MAX_POOL = 25_000
MAX_CALLS = 512
MAX_SUFFIX_CHECKS = 64
MAX_COMBINATIONS = 100_000
MAX_WITNESS_ROW_CHECKS = 1_000_000
MAX_REPORT_JSON_DEPTH = 64
OUTPUT_NAMES = {"selection.json", "output-manifest.json"}
ROLE_FIELDS = {"status", "basis", "coverage", "solver_calls", "decision_trace_sha256", "selected_ids"}
ROLE_BASES = {
    "FEASIBLE_MILP_REFERENCE": {"canonical_sequential_feasibility"},
    "INFEASIBLE_PROVEN": {"necessary_condition_shortfall"},
    "INFEASIBLE_SOLVER": {"initial_milp"},
    "UNKNOWN_RESOURCE_OR_SOLVER": {"initial_milp", "forced_inclusion_indeterminate"},
    "UNKNOWN_INVALID_WITNESS": {"initial_milp", "forced_inclusion_indeterminate",
                                "prefix_conflict", "final_integer_recheck"},
}


@dataclass(frozen=True)
class Row:
    candidate_id: str
    component: str
    role: str
    stratum: str
    family: str
    category: str
    rank: tuple


@dataclass(frozen=True)
class Rules:
    strata: dict
    family_min_groups: int
    family_floor: int
    family_cap: int
    category_min_groups: int
    category_floor: int
    category_cap: int
    unknown_cap: int

    @property
    def total(self):
        return sum(self.strata.values())


def rules_for(policy, role):
    """Independent integer conversion of frozen policy; never relax quotas."""
    s = policy["sampling"]
    targets = s["exact_domain_targets"][role]
    n = targets["total"]
    strata = {k: v for k, v in targets.items() if k != "total"}
    if sum(strata.values()) != n:
        raise AuditError("invalid frozen target total")

    def fraction(key):
        return Fraction(str(s[key])) * n

    return Rules(strata, s["source_family_min_count_meeting_floor_per_split"],
                 ceil(fraction("source_family_qualifying_min_fraction_per_split")),
                 floor(fraction("source_family_max_fraction_per_split")),
                 s["known_category_min_count_meeting_floor_per_split"],
                 ceil(fraction("known_category_qualifying_min_fraction_per_split")),
                 floor(fraction("category_max_fraction_per_split")),
                 floor(fraction("other_unknown_max_fraction_per_split")))


def _group_counts(rows, attr):
    pairs = {(getattr(r, attr), r.component) for r in rows}
    return dict(sorted(Counter(value for value, _ in pairs).items()))


def coverage_for(rows, rules):
    """Independent necessary upper bounds, never summed across overlapping buckets."""
    strata = _group_counts(rows, "stratum")
    families = _group_counts(rows, "family")
    categories = _group_counts(rows, "category")
    components = len({r.component for r in rows})
    gaps = {f"stratum:{k}": n - strata.get(k, 0)
            for k, n in rules.strata.items() if strata.get(k, 0) < n}
    if components < rules.total:
        gaps["total_distinct_components"] = rules.total - components
    family_count = sum(n >= rules.family_floor for n in families.values())
    category_count = sum(n >= rules.category_floor for k, n in categories.items() if k != UNKNOWN)
    if family_count < rules.family_min_groups:
        gaps["source_families_meeting_floor"] = rules.family_min_groups - family_count
    if category_count < rules.category_min_groups:
        gaps["known_categories_meeting_floor"] = rules.category_min_groups - category_count
    return {"eligible_rows": len(rows), "eligible_components": components,
            "component_upper_bounds_by_stratum": {k: strata.get(k, 0) for k in sorted(rules.strata)},
            "component_upper_bounds_by_family": families, "component_upper_bounds_by_category": categories,
            "necessary_condition_shortfalls": gaps}


def witness_counts(rows, rules):
    """Return counts for an exact valid subset; none for any infeasible subset."""
    if len(rows) != rules.total or len({r.component for r in rows}) != rules.total:
        return None
    strata = Counter(r.stratum for r in rows)
    families = Counter(r.family for r in rows)
    cats = Counter(r.category for r in rows)
    if (any(k not in rules.strata for k in strata)
            or any(strata[k] != n for k, n in rules.strata.items())
            or any(n > rules.family_cap for n in families.values())
            or sum(n >= rules.family_floor for n in families.values()) < rules.family_min_groups
            or any(n > rules.category_cap for n in cats.values())
            or cats[UNKNOWN] > rules.unknown_cap
            or sum(n >= rules.category_floor for k, n in cats.items() if k != UNKNOWN) < rules.category_min_groups):
        return None
    return {"strata": {k: strata[k] for k in sorted(rules.strata)},
            "families": dict(sorted(families.items())),
            "categories": {k: n for k, n in sorted(cats.items()) if n},
            "components": rules.total}


def _ordered(rows, rules):
    ranked = sorted(rows, key=lambda r: (r.rank, r.candidate_id))
    if (len({r.candidate_id for r in ranked}) != len(ranked)
            or len({r.role for r in ranked}) > 1
            or any(r.role not in ROLES or r.stratum not in rules.strata for r in ranked)):
        raise AuditError("invalid independent verification pool")
    return ranked


def _exhaustive_completion(prefix, remaining, rules, budget):
    """Return a feasible completion or proven absence, or UNKNOWN on budget.

    Exhaustively enumerate combinations only when the full count fits the
    remaining deterministic budget. No producer search, backend or trace used.
    """
    need = rules.total - len(prefix)
    if need < 0 or need > len(remaining):
        return "ABSENT", 0
    n = comb(len(remaining), need)
    if n > min(budget, MAX_WITNESS_ROW_CHECKS // max(1, rules.total)):
        return "UNKNOWN", 0
    for i, suffix in enumerate(combinations(remaining, need), 1):
        if witness_counts([*prefix, *suffix], rules) is not None:
            return "EXISTS", i
    return "ABSENT", n


def prove_canonical(rows, rules, ids):
    """Prove witness and lex preference by independent prefix checks.

    A skipped earlier candidate must have an impossible inclusion given the
    already fixed prefix. Use hard constraints, conservative suffix upper
    bounds and bounded exact enumeration. If proof is exhausted, do not pass.
    """
    rows = _ordered(rows, rules)
    if not isinstance(ids, list) or any(not isinstance(i, str) for i in ids):
        raise AuditError("invalid selected identifier list")
    chosen = set(ids)
    wanted = [r for r in rows if r.candidate_id in chosen]
    if [r.candidate_id for r in wanted] != ids:
        raise AuditError("unknown, duplicate or noncanonical-order selected IDs")
    counts = witness_counts(wanted, rules)
    if counts is None:
        raise AuditError("independent selected witness violates exact quota or uniqueness")
    prefix, groups = [], set()
    strata, families, cats = Counter(), Counter(), Counter()
    hard = suffix_proofs = exhaustive = scans = enumerated = 0
    for i, r in enumerate(rows):
        if len(prefix) == rules.total:
            break
        if r.candidate_id in chosen:
            prefix.append(r)
            groups.add(r.component)
            strata[r.stratum] += 1
            families[r.family] += 1
            cats[r.category] += 1
            continue
        cap = min(rules.category_cap, rules.unknown_cap) if r.category == UNKNOWN else rules.category_cap
        if (r.component in groups or strata[r.stratum] >= rules.strata[r.stratum]
                or families[r.family] >= rules.family_cap or cats[r.category] >= cap):
            hard += 1
            continue
        if scans >= MAX_SUFFIX_CHECKS:
            return {"status": "INDETERMINATE_CANONICAL_PROOF", "selected_counts": counts,
                    "hard_prefix_proofs": hard, "suffix_bound_proofs": suffix_proofs,
                    "exhaustive_proofs": exhaustive, "enumerated_combinations": enumerated,
                    "unproven_rank_index": i}
        scans += 1
        forced = [*prefix, r]
        forced_groups = groups | {r.component}
        forced_strata = strata + Counter([r.stratum])
        remaining = [x for x in rows[i + 1:] if x.component not in forced_groups
                     and forced_strata[x.stratum] < rules.strata[x.stratum]]
        need = rules.total - len(forced)
        # These are optimistic component upper bounds, not a solver.
        by_stratum = _group_counts(remaining, "stratum")
        if (len({x.component for x in remaining}) < need
                or any(forced_strata[k] + by_stratum.get(k, 0) < n for k, n in rules.strata.items())):
            suffix_proofs += 1
            continue
        status, used = _exhaustive_completion(forced, remaining, rules, min(MAX_COMBINATIONS, MAX_WITNESS_ROW_CHECKS // max(1, rules.total)) - enumerated)
        enumerated += used
        if status == "EXISTS":
            raise AuditError("earlier ranked feasible selection contradicts canonical claim")
        if status == "UNKNOWN":
            return {"status": "INDETERMINATE_CANONICAL_PROOF", "selected_counts": counts,
                    "hard_prefix_proofs": hard, "suffix_bound_proofs": suffix_proofs,
                    "exhaustive_proofs": exhaustive, "enumerated_combinations": enumerated,
                    "unproven_rank_index": i}
        exhaustive += 1
    return {"status": "CANONICAL_PROVEN", "selected_counts": counts, "hard_prefix_proofs": hard,
            "suffix_bound_proofs": suffix_proofs, "exhaustive_proofs": exhaustive,
            "enumerated_combinations": enumerated}


def _check_role_metadata(status, basis, calls, trace, total):
    """Reject impossible protocol combinations, without authenticating traces."""
    empty = trace == digest(canonical_json([]))
    if basis == "necessary_condition_shortfall":
        valid = calls == 0 and empty
    elif basis == "initial_milp":
        # Only the first probe can produce this verdict. No decisions have
        # been appended. Resource exhaustion can prevent even that probe.
        valid = empty and (calls in (0, 1) if status == "UNKNOWN_RESOURCE_OR_SOLVER"
                           else calls == 1)
    elif basis == "forced_inclusion_indeterminate":
        # A valid greedy witness follows the same ordered hard-prefix rules
        # and never needs a forced probe. Thus an initial backend witness is
        # required. Resource exhaustion may prevent the next call; an
        # invalid forced backend answer requires that second call.
        valid = calls >= (2 if status == "UNKNOWN_INVALID_WITNESS" else 1)
    elif basis in {"canonical_sequential_feasibility", "final_integer_recheck"}:
        # A completed positive-size selection (or its final recheck) must
        # have at least one recorded decision.
        valid = total == 0 or not empty
    else:
        # A prefix-conflict diagnostic can occur before recording a bit.
        valid = True
    if not valid:
        raise AuditError("impossible solver status, basis, call count or trace metadata")


def _check_role(rows, rules, result, full_selection):
    fields(result, ROLE_FIELDS, "invalid selection role schema")
    ranked = _ordered(rows, rules)
    status, basis = result["status"], result["basis"]
    calls = result["solver_calls"]
    if (not isinstance(status, str) or not isinstance(basis, str)
            or status not in ROLE_BASES or basis not in ROLE_BASES[status]
            or type(calls) is not int or not 0 <= calls <= MAX_CALLS):
        raise AuditError("invalid solver role verdict or resource count")
    trace = sha_id(result["decision_trace_sha256"])
    _check_role_metadata(status, basis, calls, trace, rules.total)
    cov = coverage_for(ranked, rules)
    if canonical_json(cov) != canonical_json(result["coverage"]):
        raise AuditError("independent coverage differs")
    ids = result["selected_ids"]
    if not isinstance(ids, list) or (not full_selection and ids):
        raise AuditError("partial or malformed selection is forbidden")
    if status == "INFEASIBLE_PROVEN":
        if not cov["necessary_condition_shortfalls"]:
            raise AuditError("unsubstantiated mathematical coverage shortfall")
        return {"status": "COVERAGE_SHORTFALL_PROVEN", "coverage": cov}
    if cov["necessary_condition_shortfalls"]:
        raise AuditError("solver status contradicts necessary coverage shortfall")
    if status == "INFEASIBLE_SOLVER":
        proof, used = _exhaustive_completion([], ranked, rules, MAX_COMBINATIONS)
        if proof == "EXISTS":
            raise AuditError("independent witness contradicts backend infeasibility")
        return {"status": "EXHAUSTIVE_INFEASIBILITY_PROVEN" if proof == "ABSENT"
                else "INDETERMINATE_BACKEND_INFEASIBILITY", "coverage": cov,
                "enumerated_combinations": used}
    if status == "FEASIBLE_MILP_REFERENCE":
        if not full_selection:
            return {"status": "UNVERIFIED_WITHHELD_ONE_SIDED_WITNESS", "coverage": cov}
        return {"coverage": cov, **prove_canonical(ranked, rules, ids)}
    if full_selection:
        raise AuditError("indeterminate role cannot publish a selection")
    return {"status": "INDETERMINATE_PRODUCER_SEARCH", "coverage": cov}


def verify_claims(rows, rules_by_role, claim):
    """Verify both roles and global status, without silently promoting unknowns."""
    seen_ids, groups = set(), {}
    for r in rows:
        if (r.role not in ROLES or r.candidate_id in seen_ids
                or groups.setdefault(r.component, r.role) != r.role):
            raise AuditError("duplicate candidate or cross-role component")
        seen_ids.add(r.candidate_id)
    if len(rows) > MAX_POOL:
        if claim != {"selection_status": "SYNTHETIC_SEARCH_INDETERMINATE", "roles": {},
                     "basis": "global_candidate_limit"}:
            raise AuditError("invalid global candidate-limit verdict")
        return {"status": "INDETERMINATE_GLOBAL_LIMIT", "global_claim_proven": False, "roles": {}}
    fields(claim, ["selection_status", "roles"])
    role_results = fields(claim["roles"], ROLES)
    for r in role_results.values():
        fields(r, ROLE_FIELDS)
        if not isinstance(r["status"], str) or r["status"] not in ROLE_BASES:
            raise AuditError("unknown role verdict")
    states = {r["status"] for r in role_results.values()}
    if states == {"FEASIBLE_MILP_REFERENCE"}:
        expected = "SYNTHETIC_MILP_FEASIBLE"
    elif "INFEASIBLE_PROVEN" in states:
        expected = "SYNTHETIC_SHORTFALL_PROVEN"
    elif "INFEASIBLE_SOLVER" in states:
        expected = "SYNTHETIC_BACKEND_INFEASIBLE"
    else:
        expected = "SYNTHETIC_SEARCH_INDETERMINATE"
    if claim["selection_status"] != expected:
        raise AuditError("global selection status inconsistent with roles")
    results = {role: _check_role([r for r in rows if r.role == role], rules_by_role[role],
                                role_results[role], expected == "SYNTHETIC_MILP_FEASIBLE")
               for role in ROLES}
    proofs = {r["status"] for r in results.values()}
    if expected == "SYNTHETIC_MILP_FEASIBLE" and proofs == {"CANONICAL_PROVEN"}:
        verdict = "VERIFIED_SYNTHETIC_CANONICAL_SELECTION"
    elif expected == "SYNTHETIC_SHORTFALL_PROVEN" and "COVERAGE_SHORTFALL_PROVEN" in proofs:
        verdict = "VERIFIED_SYNTHETIC_COVERAGE_SHORTFALL"
    elif expected == "SYNTHETIC_BACKEND_INFEASIBLE" and "EXHAUSTIVE_INFEASIBILITY_PROVEN" in proofs:
        verdict = "VERIFIED_SYNTHETIC_EXHAUSTIVE_INFEASIBILITY"
    else:
        verdict = "INDETERMINATE_SELECTION_CLAIM"
    return {"status": verdict, "global_claim_proven": verdict.startswith("VERIFIED_SYNTHETIC_"), "roles": results}


def _report_identities(root):
    """Record physical directory/file identities without following leaf links."""
    identities = {}
    for name in (".", *sorted(OUTPUT_NAMES)):
        entry = (root / name).lstat()
        expected_type = stat.S_ISDIR if name == "." else stat.S_ISREG
        if not expected_type(entry.st_mode):
            raise AuditError("invalid or linked selection directory entry")
        identities[name] = (entry.st_dev, entry.st_ino)
    if len(set(identities.values())) != len(identities):
        raise AuditError("selection entries share a physical identity")
    return identities


def _decode_report(raw):
    """Bound JSON nesting before decoding; brackets inside strings are inert."""
    depth = 0
    in_string = escaped = False
    for byte in raw:
        if in_string:
            if escaped:
                escaped = False
            elif byte == 92:  # backslash
                escaped = True
            elif byte == 34:  # quote
                in_string = False
        elif byte == 34:
            in_string = True
        elif byte in (91, 123):  # [ or {
            depth += 1
            if depth > MAX_REPORT_JSON_DEPTH:
                raise AuditError("selection JSON nesting limit exceeded")
        elif byte in (93, 125):
            depth -= 1
            if depth < 0:
                raise AuditError("invalid selection JSON nesting")
    # Syntax, duplicate keys, strings and number validation remain in the
    # existing strict decoder; this scanner is only a depth guard.
    return decode_json(raw)


def _read_selection(directory):
    path = Path(directory)
    if path.is_symlink() or not path.is_dir():
        raise AuditError("independent selection directory required")
    root = path.resolve()
    if {p.name for p in root.iterdir()} != OUTPUT_NAMES:
        raise AuditError("unexpected selection output directory contents")
    identities = _report_identities(root)
    raw = {name: _read_local(root, name) for name in sorted(OUTPUT_NAMES)}
    if identities != _report_identities(root):
        raise AuditError("selection output identity changed during read")
    output = fields(_decode_report(raw["output-manifest.json"]), ["mode", "qualified_dataset", "outputs"])
    if output["mode"] != MODE or output["qualified_dataset"] is not False:
        raise AuditError("real qualification is forbidden")
    hashes = fields(output["outputs"], ["selection.json"])
    if digest(raw["selection.json"]) != sha_id(hashes["selection.json"]):
        raise AuditError("selection output digest mismatch")
    report = _decode_report(raw["selection.json"])
    if (canonical_json(report) != raw["selection.json"]
            or canonical_json(output) != raw["output-manifest.json"]):
        raise AuditError("noncanonical selection serialization")
    return root, raw, report, identities


def _activation(policy):
    actual = {"approved_source_snapshots", "source_permissions", "reviewer_capacity_and_ids",
              "secure_storage_policy", "runtime_and_solver_lock", "historical_inventory_verification",
              "sealed_holdout_reservation", "independent_approval", "actual_acquisition_schedule_utc"}
    a = fields(policy["activation"], actual | {"requires_new_hashed_manifest", "status"})
    if (a["status"] != "BLOCKED_UNVERIFIED_PREREQUISITES"
            or a["requires_new_hashed_manifest"] is not True or any(a[k] is not None for k in actual)):
        raise AuditError("frozen real activation prerequisites must remain unverified")
    return {"contract_sha256": POLICY_SHA256, "mode": MODE, "qualification_status": "BLOCKED_ACTIVATION",
            "real_activation_authorized": False, "real_admissions": 0,
            "actual_prerequisites": {k: "UNVERIFIED" for k in sorted(actual)}, "actual_approval_required": True}


def _solver_metadata(implementation_sha):
    # Check the release protocol, not a producer-supplied runtime assertion.
    # This verifier does not import or execute the producer solver.
    return {"id": "issue42-sparse-sequential-milp-v1",
            "runtime": {"numpy": "2.3.5", "scipy": "1.17.0", "highs": "1.8.0"},
            "workers": 1, "seed": 0, "max_pool": MAX_POOL, "max_calls_per_role": MAX_CALLS,
            "max_nodes_per_call": 5000, "max_seconds_per_role": 60, "max_seconds_per_call": 15,
            "implementation_sha256": implementation_sha}


def _recompute_pool(bundle, policy):
    audit, queue = evaluate(bundle, policy)
    checks = verify_domain_logic(bundle, audit, queue, policy)
    e = EvidenceInputs(bundle, policy)
    seed = policy["sampling"]["seed"]
    rows = []
    for r in audit["records"]:
        if r["status"] != "SYNTHETIC_EVIDENCE_AND_DOMAIN_ELIGIBLE":
            continue
        candidate = e.candidates[r["candidate_id"]]
        source = e.sources[candidate["source_id"]]
        component = sha_id(r["component_sha256"])
        # Independent recomputation of the frozen tuple and role hash.
        rank_fields = (seed, "candidate", digest(candidate["url"].encode("utf-8")),
                       source["snapshot_sha256"], candidate["record_id"])
        raw = bytes.fromhex(digest(f"{seed}\nsplit\n{component}".encode("utf-8")))
        role = "train" if int.from_bytes(raw[:8], "big") % 10000 < 8000 else "validation"
        if role != r["synthetic_role"] or rank_fields[2] != r["url_sha256"]:
            raise AuditError("independent rank or fixed role differs")
        candidate_id = identifier(r["candidate_id"])
        rank = (digest("\n".join(rank_fields).encode("utf-8")), rank_fields, candidate_id)
        rows.append(Row(candidate_id, component, role, r["stratum"], source["family"], candidate["category"], rank))
    return rows, checks, digest(canonical_json(audit))


def verify(fixture, selection, repeat):
    """Read two distinct synthetic reports and independently check their claims.

    Byte equality of two directories is not proof of independently executed
    builds. All real gates remain blocked, even when synthetic claims prove.
    """
    try:
        return _verify(fixture, selection, repeat)
    except RecursionError:
        # A malformed deeply nested fixture or serialization must not leak
        # a traceback or a non-protocol exit status.
        raise AuditError("synthetic input nesting exceeds safe processing depth") from None


def _verify(fixture, selection, repeat):
    policy = load_policy()
    bundle = FixtureInputs(fixture)
    implementation_sha = digest(SOLVER_FILE.read_bytes())
    verifier_sha = digest(Path(__file__).read_bytes())
    a, first_raw, report, first_identities = _read_selection(selection)
    b, second_raw, _, second_identities = _read_selection(repeat)
    roots = [bundle.root, a, b]
    if any(x == y or x.is_relative_to(y) or y.is_relative_to(x)
           for x, y in combinations(roots, 2)):
        raise AuditError("fixture and both report directories must be distinct and disjoint")
    if set(first_identities.values()) & set(second_identities.values()):
        raise AuditError("selection directories share a physical file or directory identity")
    if first_raw != second_raw:
        raise AuditError("two synthetic report outputs are not byte-identical")
    activation = _activation(policy)
    rows, checks, audit_hash = _recompute_pool(bundle, policy)
    expected = {"schema": SCHEMA, "mode": MODE, "contract_sha256": POLICY_SHA256,
                "input_manifest_sha256": digest(bundle.manifest_raw), "input_sha256": bundle.hashes,
                "synthetic_audit_sha256": audit_hash, "synthetic_domain_checks": checks,
                "solver": _solver_metadata(implementation_sha),
                "frozen_targets": policy["sampling"]["exact_domain_targets"],
                "activation_preflight": activation, "qualification_status": "BLOCKED_ACTIVATION",
                "qualified_dataset": False, "real_admissions": 0, "dataset_partitions_written": False}
    claim_keys = {"selection_status", "roles"} | ({"basis"} if len(rows) > MAX_POOL else set())
    fields(report, set(expected) | claim_keys, "invalid synthetic selection report schema")
    if any(canonical_json(report[k]) != canonical_json(v) for k, v in expected.items()):
        raise AuditError("selection provenance, policy, runtime or activation metadata differs")
    claims = verify_claims(rows, {r: rules_for(policy, r) for r in ROLES},
                           {k: report[k] for k in claim_keys})
    bundle.recheck()
    if digest(Path(__file__).read_bytes()) != verifier_sha:
        raise AuditError("verifier implementation changed during verification")
    if digest(SOLVER_FILE.read_bytes()) != implementation_sha:
        raise AuditError("solver implementation changed during verification")
    for root, raw, identities in ((a, first_raw, first_identities), (b, second_raw, second_identities)):
        if ({p.name for p in root.iterdir()} != OUTPUT_NAMES
                or _report_identities(root) != identities
                or any(_read_local(root, name) != value for name, value in raw.items())
                or _report_identities(root) != identities):
            raise AuditError("selection output or identity changed during verification")
    final_a, final_b = _report_identities(a), _report_identities(b)
    if (final_a != first_identities or final_b != second_identities
            or set(final_a.values()) & set(final_b.values())):
        raise AuditError("selection output identities changed or overlap during verification")
    return {"schema": "issue42-synthetic-selection-verifier-v1", "mode": MODE,
            "contract_sha256": POLICY_SHA256, "input_manifest_sha256": digest(bundle.manifest_raw),
            "selection_sha256": digest(first_raw["selection.json"]), "byte_identical_report_directories": True,
            "verifier_implementation_sha256": verifier_sha,
            "separate_report_file_identities": True,
            "max_report_json_depth": MAX_REPORT_JSON_DEPTH,
            "proof_limits": {"max_suffix_checks_per_role": MAX_SUFFIX_CHECKS,
                             "max_combinations_per_role": MAX_COMBINATIONS,
                             "max_witness_row_checks_per_role": MAX_WITNESS_ROW_CHECKS},
            "synthetic_domain_checks": checks, "selection_claim_verification": claims,
            "producer_trace_authenticated": False, "producer_runtime_authenticated": False,
            "real_activation_authorized": False, "real_admissions": 0, "qualified_dataset": False,
            "qualification_status": "BLOCKED_ACTIVATION",
            "real_gates": {"G0": "BLOCKED_ACTIVATION", "G1": "BLOCKED_SHORTFALL",
                           "G2": "BLOCKED_EVIDENCE", "G3": "BLOCKED_INDEPENDENCE",
                           "G4": "BLOCKED_REPRODUCIBILITY", "G5": "BLOCKED_REVIEW"},
            "limitations": ["Report-directory equality is not proof of separately executed builds.",
                            "Evidence replay shares parser and synthetic evidence primitives; real evidence is not authenticated.",
                            "Trace hashes and runtime metadata are not independent execution attestations.",
                            "Bounded verifier may be indeterminate; no synthetic result qualifies a real dataset."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--repeat", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = verify(args.fixture, args.selection, args.repeat)
        raw = canonical_json(result)
    except (AuditError, OSError, TypeError, KeyError, ValueError, RecursionError):
        parser.exit(2, "Independent selection verification blocked: invalid or inaccessible synthetic inputs\n")
    print(raw.decode(), end="")
    if not result["selection_claim_verification"]["global_claim_proven"]:
        parser.exit(3, "Synthetic claim indeterminate; real activation blocked\n")


if __name__ == "__main__":
    main()
