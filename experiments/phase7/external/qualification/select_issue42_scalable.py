"""Sparse, bounded, synthetic-only MILP feasibility and canonical selection.

No real release entry point. A valid integral witness is checked independently
with Python integer counts; backend infeasibility is not an external certificate.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import warnings

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .activation_preflight import frozen_readiness
from .audit_issue42_synthetic import evaluate, publish_noreplace
from .common import AuditError, FixtureInputs, MODE, POLICY_SHA256, _read_local, canonical_json, digest, load_policy
from .domain_verification import split_role
from .evidence_ingestion import EvidenceInputs
from .select_issue42_synthetic import Candidate, ROLES, UNKNOWN, coverage, quota_for
from .verify_issue42_synthetic import verify_domain_logic

SOLVER = "issue42-sparse-sequential-milp-v1"
PINNED = {"numpy": "2.3.5", "scipy": "1.17.0", "highs": "1.8.0"}
MAX_POOL = 25_000
MAX_CALLS = 512
MAX_NODES = 5_000
MAX_SECONDS = 60
MAX_CALL_SECONDS = 15


def versions():
    try:
        from scipy.optimize._highspy._core import HIGHS_VERSION_MAJOR, HIGHS_VERSION_MINOR, HIGHS_VERSION_PATCH
        highs = f"{HIGHS_VERSION_MAJOR}.{HIGHS_VERSION_MINOR}.{HIGHS_VERSION_PATCH}"
    except ImportError:
        highs = "unverified"
    return {"numpy": np.__version__, "scipy": scipy.__version__, "highs": highs}


def require_runtime():
    if versions() != PINNED:
        raise AuditError("unlocked synthetic MILP runtime")


def valid_witness(rows, indices, quota):
    """Independent integer-only validation of candidate bits, no MILP matrices."""
    if len(indices) != quota.total or len(set(indices)) != len(indices):
        return False
    if any(not isinstance(i, int) or i < 0 or i >= len(rows) for i in indices):
        return False
    picked = [rows[i] for i in indices]
    s = Counter(r.stratum for r in picked)
    f = Counter(r.family for r in picked)
    c = Counter(r.category for r in picked)
    return (len({r.component for r in picked}) == len(picked)
            and all(s[k] == n for k, n in quota.strata.items())
            and all(k in quota.strata for k in s)
            and all(n <= quota.source_cap for n in f.values())
            and sum(n >= quota.source_floor for n in f.values()) >= quota.source_floor_count
            and all(n <= quota.category_cap for n in c.values())
            and c[UNKNOWN] <= quota.unknown_cap
            and sum(n >= quota.category_floor for k, n in c.items() if k != UNKNOWN) >= quota.known_category_floor_count)


def bucket_indices(rows, field):
    result = defaultdict(list)
    for i, row in enumerate(rows):
        result[getattr(row, field)].append(i)
    return result


class SparseModel:
    """Binary x plus source/category qualifying indicator variables."""
    def __init__(self, rows, quota):
        n = len(rows)
        family = bucket_indices(rows, "family")
        category = bucket_indices(rows, "category")
        known = sorted(k for k in category if k != UNKNOWN)
        self.size = n + len(family) + len(known)
        rr, cc, vv, lb, ub = [], [], [], [], []

        def add(indices, low, high, extra=None):
            k = len(lb)
            rr.extend([k] * len(indices))
            cc.extend(indices)
            vv.extend([1.] * len(indices))
            if extra is not None:
                rr.append(k)
                cc.append(extra[0])
                vv.append(float(extra[1]))
            lb.append(low)
            ub.append(high)

        for k, v in bucket_indices(rows, "component").items():
            add(v, 0, 1)
        strata = bucket_indices(rows, "stratum")
        for k, target in sorted(quota.strata.items()):
            add(strata.get(k, []), target, target)
        family_vars, category_vars = [], []
        for j, k in enumerate(sorted(family), n):
            family_vars.append(j)
            add(family[k], 0, quota.source_cap)
            add(family[k], 0, np.inf, (j, -quota.source_floor))
        add(family_vars, quota.source_floor_count, np.inf)
        for k, indices in sorted(category.items()):
            cap = min(quota.category_cap, quota.unknown_cap) if k == UNKNOWN else quota.category_cap
            add(indices, 0, cap)
        for j, k in enumerate(known, n + len(family)):
            category_vars.append(j)
            add(category[k], 0, np.inf, (j, -quota.category_floor))
        add(category_vars, quota.known_category_floor_count, np.inf)
        matrix = coo_matrix((vv, (rr, cc)), shape=(len(lb), self.size)).tocsc()
        self.constraints = LinearConstraint(matrix, np.array(lb), np.array(ub))
        self.integrality = np.ones(self.size, dtype=np.uint8)
        self.objective = np.zeros(self.size)
        self.lb = np.zeros(self.size)
        self.ub = np.ones(self.size)

    def probe(self, rows, quota, seconds):
        # SciPy passes additional options verbatim to the pinned HiGHS build.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected:.*passed to HiGHS verbatim", category=RuntimeWarning)
            result = milp(self.objective, integrality=self.integrality,
                          bounds=Bounds(self.lb, self.ub), constraints=self.constraints,
                          options={"threads": 1, "random_seed": 0, "node_limit": MAX_NODES,
                                   "time_limit": seconds, "mip_rel_gap": 0.0,
                                   "mip_abs_gap": 0.0, "mip_feasibility_tolerance": 1e-9})
        if result.status == 2:
            return "INFEASIBLE_SOLVER", None
        if result.status != 0 or result.x is None:
            return "UNKNOWN_RESOURCE_OR_SOLVER", None
        bits = np.asarray(result.x, dtype=float)
        rounded = np.rint(bits)
        if (bits.shape != (self.size,) or not np.isfinite(bits).all()
                or (np.abs(bits - rounded) > 1e-7).any()
                or (rounded < self.lb).any() or (rounded > self.ub).any()):
            return "UNKNOWN_INVALID_WITNESS", None
        chosen = {int(i) for i in np.flatnonzero(rounded[:len(rows)])}
        if not valid_witness(rows, list(chosen), quota):
            return "UNKNOWN_INVALID_WITNESS", None
        return "FEASIBLE", chosen


def greedy_witness(rows, quota):
    chosen, groups = set(), set()
    s, f, c = Counter(), Counter(), Counter()
    for i, row in enumerate(rows):
        cap = min(quota.category_cap, quota.unknown_cap) if row.category == UNKNOWN else quota.category_cap
        if (row.component in groups or s[row.stratum] >= quota.strata[row.stratum]
                or f[row.family] >= quota.source_cap or c[row.category] >= cap):
            continue
        chosen.add(i)
        groups.add(row.component)
        s[row.stratum] += 1
        f[row.family] += 1
        c[row.category] += 1
        if len(chosen) == quota.total:
            break
    return chosen if valid_witness(rows, list(chosen), quota) else None


def solve_role(rows, quota):
    """Prefer inclusion at each rank, using checked witnesses and forced probes.

    No weighted objective, relaxed quotas, or partial result. A known feasible
    witness proves a 1 bit immediately; otherwise test forced inclusion. A
    local fixed-prefix hard bound proves a 0 bit without a solver call.
    """
    require_runtime()
    rows = sorted(rows, key=lambda row: (row.rank, row.candidate_id))
    if (len({row.candidate_id for row in rows}) != len(rows)
            or len({row.role for row in rows}) > 1
            or any(row.role not in ROLES or row.stratum not in quota.strata for row in rows)):
        raise AuditError("invalid scalable solver input")
    stats = coverage(rows, quota)
    trace = []
    calls = 0

    def result(status, basis, chosen=()):
        return {"status": status, "basis": basis, "coverage": stats, "solver_calls": calls,
                "decision_trace_sha256": digest(canonical_json(trace)),
                "selected_ids": [rows[i].candidate_id for i in sorted(chosen)]}

    if stats["necessary_condition_shortfalls"]:
        return result("INFEASIBLE_PROVEN", "necessary_condition_shortfall")
    if len(rows) > MAX_POOL:
        return result("UNKNOWN_RESOURCE_OR_SOLVER", "candidate_limit")
    deadline = monotonic() + MAX_SECONDS
    model = SparseModel(rows, quota)

    def probe():
        nonlocal calls
        started = monotonic()
        remaining = deadline - started
        if calls >= MAX_CALLS or remaining <= 0:
            return "UNKNOWN_RESOURCE_OR_SOLVER", None
        call_budget = min(MAX_CALL_SECONDS, remaining)
        call_deadline = min(deadline, started + call_budget)
        calls += 1
        try:
            answer = model.probe(rows, quota, call_budget)
        except (ValueError, RuntimeError, ArithmeticError):
            return "UNKNOWN_RESOURCE_OR_SOLVER", None
        # The backend time limit is cooperative, not a native process
        # watchdog. Never use a late answer, including an infeasibility claim.
        if monotonic() >= call_deadline:
            return "UNKNOWN_RESOURCE_OR_SOLVER", None
        return answer

    witness = greedy_witness(rows, quota)
    if witness is None:
        status, witness = probe()
        if status != "FEASIBLE":
            return result(status, "initial_milp")
    fixed, groups = set(), set()
    strata, families, categories = Counter(), Counter(), Counter()
    for i, row in enumerate(rows):
        if len(fixed) == quota.total:
            break
        cap = min(quota.category_cap, quota.unknown_cap) if row.category == UNKNOWN else quota.category_cap
        if (row.component in groups or strata[row.stratum] >= quota.strata[row.stratum]
                or families[row.family] >= quota.source_cap or categories[row.category] >= cap):
            if i in witness:
                return result("UNKNOWN_INVALID_WITNESS", "prefix_conflict")
            model.ub[i] = 0
            trace.append([i, 0, "fixed_prefix_bound"])
            continue
        if i in witness:
            basis = "checked_witness"
        else:
            model.lb[i] = 1
            status, alternative = probe()
            if status == "INFEASIBLE_SOLVER":
                model.lb[i] = model.ub[i] = 0
                trace.append([i, 0, "forced_milp_infeasible"])
                continue
            if status != "FEASIBLE":
                return result(status, "forced_inclusion_indeterminate")
            witness = alternative
            basis = "forced_checked_witness"
        model.lb[i] = 1
        fixed.add(i)
        groups.add(row.component)
        strata[row.stratum] += 1
        families[row.family] += 1
        categories[row.category] += 1
        trace.append([i, 1, basis])
    if not valid_witness(rows, list(fixed), quota):
        return result("UNKNOWN_INVALID_WITNESS", "final_integer_recheck")
    return result("FEASIBLE_MILP_REFERENCE", "canonical_sequential_feasibility", fixed)


def solve_selection(rows, quotas):
    require_runtime()
    roles, ids = {}, set()
    for row in rows:
        if (row.role not in ROLES or row.candidate_id in ids
                or roles.setdefault(row.component, row.role) != row.role):
            raise AuditError("duplicate candidate or cross-role component")
        ids.add(row.candidate_id)
    if len(rows) > MAX_POOL:
        return {"selection_status": "SYNTHETIC_SEARCH_INDETERMINATE", "roles": {},
                "basis": "global_candidate_limit"}
    results = {role: solve_role([r for r in rows if r.role == role], quotas[role]) for role in ROLES}
    states = {r["status"] for r in results.values()}
    if states == {"FEASIBLE_MILP_REFERENCE"}:
        state = "SYNTHETIC_MILP_FEASIBLE"
    elif "INFEASIBLE_PROVEN" in states:
        state = "SYNTHETIC_SHORTFALL_PROVEN"
    elif "INFEASIBLE_SOLVER" in states:
        state = "SYNTHETIC_BACKEND_INFEASIBLE"
    else:
        state = "SYNTHETIC_SEARCH_INDETERMINATE"
    if state != "SYNTHETIC_MILP_FEASIBLE":
        for r in results.values():
            r["selected_ids"] = []
    return {"selection_status": state, "roles": results}


def report_for(bundle, policy):
    # Recompute from hash-locked fixture. There is no manifest/real mode override.
    activation = frozen_readiness()
    audit, queue = evaluate(bundle, policy)
    checks = verify_domain_logic(bundle, audit, queue, policy)
    evidence = EvidenceInputs(bundle, policy)
    sampling = policy["sampling"]
    seed = sampling["seed"]
    rows = []
    for rec in audit["records"]:
        if rec["status"] != "SYNTHETIC_EVIDENCE_AND_DOMAIN_ELIGIBLE":
            continue
        cand = evidence.candidates[rec["candidate_id"]]
        source = evidence.sources[cand["source_id"]]
        fields = (seed, "candidate", rec["url_sha256"], source["snapshot_sha256"], cand["record_id"])
        role = split_role(seed, rec["component_sha256"])
        if role != rec["synthetic_role"]:
            raise AuditError("synthetic role mismatch")
        rows.append(Candidate(rec["candidate_id"], rec["component_sha256"], role, rec["stratum"],
                              source["family"], cand["category"], (digest("\n".join(fields).encode()), fields, rec["candidate_id"])))
    quotas = {r: quota_for(sampling, r) for r in ROLES}
    return {"schema": "issue42-synthetic-scalable-v1", "mode": MODE, "contract_sha256": POLICY_SHA256,
            "input_manifest_sha256": digest(bundle.manifest_raw), "input_sha256": bundle.hashes,
            "synthetic_audit_sha256": digest(canonical_json(audit)), "synthetic_domain_checks": checks,
            "solver": {"id": SOLVER, "runtime": versions(), "workers": 1, "seed": 0,
                       "max_pool": MAX_POOL, "max_calls_per_role": MAX_CALLS, "max_nodes_per_call": MAX_NODES,
                       "max_seconds_per_role": MAX_SECONDS, "max_seconds_per_call": MAX_CALL_SECONDS,
                       "implementation_sha256": digest(Path(__file__).read_bytes())},
            "frozen_targets": sampling["exact_domain_targets"],
            "activation_preflight": activation,
            "qualification_status": "BLOCKED_ACTIVATION", "qualified_dataset": False,
            "real_admissions": 0, "dataset_partitions_written": False,
            **solve_selection(rows, quotas)}


def run(fixture, output):
    require_runtime()
    solver_hash = digest(Path(__file__).read_bytes())
    bundle = FixtureInputs(fixture)
    policy = load_policy()
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise AuditError("choose a new output directory")
    output = output.parent.resolve() / output.name
    if output.is_relative_to(bundle.root):
        raise AuditError("output inside immutable fixture")
    report = report_for(bundle, policy)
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
        require_runtime()
        if frozen_readiness() != report["activation_preflight"]:
            raise AuditError("activation readiness changed")
        if solver_hash != report["solver"]["implementation_sha256"] or solver_hash != digest(Path(__file__).read_bytes()):
            raise AuditError("solver changed during calculation")
        if ({p.name for p in staged.iterdir()} != set(expected)
                or any(_read_local(staged.resolve(), name) != content for name, content in expected.items())):
            raise AuditError("staged output changed")
        publish_noreplace(staged, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = run(args.fixture, args.output)
    except (AuditError, OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"Synthetic selection blocked: {exc if isinstance(exc, AuditError) else 'invalid input'}\n")
    print(f"{result['selection_status']}; BLOCKED_ACTIVATION; no real admissions.")


if __name__ == "__main__":
    main()
