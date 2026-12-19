"""Independent synthetic selection verification, including forged rehashed reports."""
import os
import random
from dataclasses import replace
from itertools import combinations

import pytest

from experiments.phase7.external.qualification import verify_issue42_selection as v
from experiments.phase7.external.qualification.common import (
    AuditError, canonical_json, decode_json, digest, load_policy,
)
from experiments.phase7.external.qualification.create_synthetic_fixture import write_fixture

HOME, PATH = "homepage", "single_path"
CATS = ["education_research", "commercial_services", "civic_nonprofit", "publishing_media"]
Q = v.Rules({HOME: 2, PATH: 2}, 2, 1, 3, 2, 1, 3, 1)


def row(i, *, role="train", comp=None, stratum=HOME, fam="a", cat=CATS[0]):
    return v.Row(f"synthetic-{role}-{i}", comp or f"component-{role}-{i}",
                 role, stratum, fam, cat, (i,))


def good(role="train"):
    return [row(0, role=role), row(1, role=role, fam="b", cat=CATS[1]),
            row(2, role=role, stratum=PATH), row(3, role=role, stratum=PATH, fam="b", cat=CATS[1])]


def ids(rows):
    return [r.candidate_id for r in rows]


def role_claim(rows, q, status, selected=()):
    return {"status": status, "basis": sorted(v.ROLE_BASES[status])[0],
            "coverage": v.coverage_for(rows, q), "solver_calls": int(status == "INFEASIBLE_SOLVER"),
            "decision_trace_sha256": digest(canonical_json([])), "selected_ids": ids(selected)}


def test_canonical_alias_trap_and_reversed_input():
    rows = [row(0, comp="shared"), row(1, fam="b", cat=CATS[1]),
            row(2, fam="b", cat=CATS[1]), row(3, comp="shared", stratum=PATH),
            row(4, stratum=PATH, fam="b", cat=CATS[1])]
    r = v.prove_canonical(rows, Q, ids(rows[1:]))
    assert r["status"] == "CANONICAL_PROVEN" and r["suffix_bound_proofs"] == 1
    assert r == v.prove_canonical(rows[::-1], Q, ids(rows[1:]))


@pytest.mark.parametrize("kind", ["later", "duplicate", "missing", "reversed", "unknown", "alias", "cap"])
def test_invalid_canonical_claim(kind):
    rows = good() + [row(4)]
    chosen = rows[:4]
    if kind == "later":
        chosen = rows[1:]
    elif kind == "duplicate":
        chosen = [rows[0], *rows[:3]]
    elif kind == "missing":
        chosen = rows[:3]
    elif kind == "reversed":
        chosen = chosen[::-1]
    elif kind == "unknown":
        chosen = [*chosen[:3], row(100)]
    elif kind == "alias":
        rows[3] = replace(rows[3], component=rows[0].component)
        chosen = rows[:4]
    elif kind == "cap":
        rows[1] = replace(rows[1], family="a")
        rows[3] = replace(rows[3], family="a")
        chosen = rows[:4]
    with pytest.raises(AuditError):
        v.prove_canonical(rows, Q, ids(chosen))


def test_bounded_canonical_proof_does_not_pass(monkeypatch):
    rows = good() + [row(4)]
    monkeypatch.setattr(v, "MAX_COMBINATIONS", 0)
    assert v.prove_canonical(rows, Q, ids(rows[1:]))["status"] == "INDETERMINATE_CANONICAL_PROOF"


def test_cross_role_and_partial_output_rejected():
    train, val = good(), good("validation")
    rules = {r: Q for r in v.ROLES}
    claim = {"selection_status": "SYNTHETIC_MILP_FEASIBLE",
             "roles": {r: role_claim(rows, Q, "FEASIBLE_MILP_REFERENCE", rows)
                       for r, rows in zip(v.ROLES, (train, val))}}
    assert v.verify_claims(train+val, rules, claim)["status"] == "VERIFIED_SYNTHETIC_CANONICAL_SELECTION"
    with pytest.raises(AuditError, match="cross-role"):
        v.verify_claims(train+[replace(val[0], component=train[0].component)]+val[1:], rules, claim)
    claim["selection_status"] = "SYNTHETIC_SHORTFALL_PROVEN"
    claim["roles"]["validation"] = role_claim([], Q, "INFEASIBLE_PROVEN")
    with pytest.raises(AuditError, match="partial"):
        v.verify_claims(train, rules, claim)
    claim["roles"]["train"]["selected_ids"] = []
    assert v.verify_claims(train, rules, claim)["status"] == "VERIFIED_SYNTHETIC_COVERAGE_SHORTFALL"


def test_exhaustive_backend_claim_and_bound(monkeypatch):
    rows = [row(0), row(1), row(2, stratum=PATH), row(3, stratum=PATH),
            row(4, comp="shared", fam="b", cat=CATS[1]), row(5, comp="shared", fam="b", cat=CATS[1])]
    q = replace(Q, family_cap=2)
    assert not v.coverage_for(rows, q)["necessary_condition_shortfalls"]
    claim = role_claim(rows, q, "INFEASIBLE_SOLVER")
    assert v._check_role(rows, q, claim, False)["status"] == "EXHAUSTIVE_INFEASIBILITY_PROVEN"
    feasible = good()
    with pytest.raises(AuditError, match="contradicts"):
        v._check_role(feasible, q, role_claim(feasible, q, "INFEASIBLE_SOLVER"), False)
    monkeypatch.setattr(v, "MAX_WITNESS_ROW_CHECKS", 0)
    assert v._check_role(rows, q, claim, False)["status"] == "INDETERMINATE_BACKEND_INFEASIBILITY"


def test_producer_unknown_not_promoted_even_for_feasible_pool():
    train, val = good(), good("validation")
    claim = {"selection_status": "SYNTHETIC_SEARCH_INDETERMINATE",
             "roles": {r: role_claim(rows, Q, "UNKNOWN_RESOURCE_OR_SOLVER")
                       for r, rows in zip(v.ROLES, (train, val))}}
    assert not v.verify_claims(train+val, {r: Q for r in v.ROLES}, claim)["global_claim_proven"]


@pytest.mark.parametrize("seed", range(20))
def test_canonical_proof_agrees_with_small_exhaustive_oracle(seed):
    rng = random.Random(seed)
    rows = [row(i, comp=f"c{rng.randrange(7)}", stratum=rng.choice([HOME, PATH]),
                fam=rng.choice(["a","b","c"]), cat=rng.choice(CATS+["other_unknown"]))
            for i in range(10)]
    feasible = [c for c in combinations(rows, Q.total) if v.witness_counts(c, Q) is not None]
    if feasible:
        assert v.prove_canonical(rows, Q, ids(feasible[0]))["status"] == "CANONICAL_PROVEN"
        if len(feasible) > 1:
            with pytest.raises(AuditError, match="earlier ranked"):
                v.prove_canonical(rows, Q, ids(feasible[-1]))
    else:
        assert v._exhaustive_completion([], rows, Q, v.MAX_COMBINATIONS)[0] == "ABSENT"


def test_scale_and_constrained_validation_witness():
    rules = {r: v.rules_for(load_policy(), r) for r in v.ROLES}
    pools = {}
    for role, q in rules.items():
        base = []
        for stratum, count in sorted(q.strata.items()):
            for _ in range(count):
                i = len(base)
                base.append(row(i, role=role, stratum=stratum, fam=f"f{i%5}", cat=CATS[i%4]))
        alternatives = [row(len(base)+j*len(base)+i, role=role, comp=r.component,
                            stratum=r.stratum, fam=f"f{(i+j+1)%5}", cat=CATS[(i+j+1)%4])
                        for j in range(4) for i,r in enumerate(base)]
        pools[role] = base+alternatives, base
    assert sum(len(r[0]) for r in pools.values()) == 25000
    for role, (pool, base) in pools.items():
        assert v.prove_canonical(pool, rules[role], ids(base))["status"] == "CANONICAL_PROVEN"
    pool, base = pools["validation"]
    deep = next(r for r in base if r.stratum == "deep_path")
    pool[-1] = replace(pool[-1], component=deep.component, stratum=HOME, rank=(-1,))
    proof = v.prove_canonical(pool, rules["validation"], ids(base))
    assert proof["status"] == "CANONICAL_PROVEN" and proof["suffix_bound_proofs"] == 1


@pytest.fixture
def reports(tmp_path):
    from experiments.phase7.external.qualification import select_issue42_scalable as producer
    if producer.versions() != producer.PINNED:
        if os.getenv("ISSUE42_REQUIRE_PINNED") == "1":
            pytest.fail("pinned report integration required")
        pytest.skip("dedicated pinned CI runs report integration")
    fixture = write_fixture(tmp_path/"fixture")
    a,b = tmp_path/"a",tmp_path/"b"
    producer.run(fixture,a)
    producer.run(fixture,b)
    return fixture,a,b


def rewrite_both(reports, mutate):
    _,a,b = reports
    doc = decode_json((a/"selection.json").read_bytes())
    mutate(doc)
    raw = canonical_json(doc)
    for d in (a,b):
        (d/"selection.json").write_bytes(raw)
        manifest = decode_json((d/"output-manifest.json").read_bytes())
        manifest["outputs"]["selection.json"] = digest(raw)
        (d/"output-manifest.json").write_bytes(canonical_json(manifest))


def test_report_replay_and_blocked_activation(reports):
    result = v.verify(*reports)
    assert result == v.verify(*reports)
    assert result["selection_claim_verification"]["status"] == "VERIFIED_SYNTHETIC_COVERAGE_SHORTFALL"
    assert result["real_activation_authorized"] is False
    assert result["real_admissions"] == 0 and result["qualified_dataset"] is False
    assert all(s.startswith("BLOCKED") for s in result["real_gates"].values())
    assert not result["producer_trace_authenticated"] and not result["producer_runtime_authenticated"]


@pytest.mark.parametrize("key,value", [
    ("qualified_dataset", True), ("real_admissions", 1), ("dataset_partitions_written", True),
    ("input_manifest_sha256", "0"*64), ("unrecognized", 1), ("selection_status", "SYNTHETIC_MILP_FEASIBLE"),
])
def test_rehashed_metadata_forgery_rejected(reports,key,value):
    rewrite_both(reports, lambda d: d.__setitem__(key,value))
    with pytest.raises(AuditError):
        v.verify(*reports)


@pytest.mark.parametrize("mutation", ["activation", "solver", "coverage", "partial", "trace", "calls"])
def test_rehashed_nested_forgery_rejected(reports,mutation):
    def mutate(d):
        train = d["roles"]["train"]
        if mutation == "activation":
            d["activation_preflight"]["real_activation_authorized"] = True
        elif mutation == "solver":
            d["solver"]["implementation_sha256"] = "0"*64
        elif mutation == "coverage":
            train["coverage"]["eligible_components"] += 1
        elif mutation == "partial":
            train["selected_ids"] = ["synthetic-test"]
        elif mutation == "trace":
            train["decision_trace_sha256"] = "0"*64
        elif mutation == "calls":
            train["solver_calls"] = True
    rewrite_both(reports, mutate)
    with pytest.raises(AuditError):
        v.verify(*reports)


@pytest.mark.parametrize("mutation", ["same", "extra", "digest", "symlink", "whitespace", "repeat"])
def test_selection_directory_integrity(reports,mutation):
    fixture,a,b = reports
    if mutation == "same":
        b = a
    elif mutation == "extra":
        (a/"extra.json").write_text("{}")
    elif mutation == "digest":
        (a/"selection.json").write_bytes(b"{}")
    elif mutation == "symlink":
        (a/"selection.json").unlink()
        (a/"selection.json").symlink_to(b/"selection.json")
    elif mutation == "whitespace":
        (a/"output-manifest.json").write_bytes((a/"output-manifest.json").read_bytes()+b" ")
    elif mutation == "repeat":
        raw = decode_json((b/"selection.json").read_bytes())
        raw["solver"]["seed"] = 2
        data = canonical_json(raw)
        (b/"selection.json").write_bytes(data)
        manifest = decode_json((b/"output-manifest.json").read_bytes())
        manifest["outputs"]["selection.json"] = digest(data)
        (b/"output-manifest.json").write_bytes(canonical_json(manifest))
    with pytest.raises(AuditError):
        v.verify(fixture,a,b)


@pytest.mark.parametrize("mutation", ["fixture", "report"])
def test_postflight_mutation_rejected(reports, monkeypatch, mutation):
    fixture,a,b = reports
    original = v.verify_claims
    def change(*args):
        result = original(*args)
        path = fixture/"candidates.json" if mutation == "fixture" else a/"selection.json"
        path.write_bytes(b"[]")
        return result
    monkeypatch.setattr(v,"verify_claims",change)
    with pytest.raises(AuditError, match="changed"):
        v.verify(*reports)


def test_verifier_cli_and_no_producer_solver_call(reports, monkeypatch, capsys):
    import sys
    from experiments.phase7.external.qualification import select_issue42_scalable as producer
    fixture,a,b = reports
    def forbidden(*args, **kwargs):
        pytest.fail("producer solver must not execute during independent verification")
    monkeypatch.setattr(producer, "solve_selection", forbidden)
    monkeypatch.setattr(producer, "solve_role", forbidden)
    monkeypatch.setattr(sys, "argv", ["verify", "--fixture", str(fixture),
                                       "--selection", str(a), "--repeat", str(b)])
    v.main()
    result = decode_json(capsys.readouterr().out.encode())
    assert result["selection_claim_verification"]["global_claim_proven"]
    original = v.verify
    def indeterminate(*args):
        r = original(*args)
        r["selection_claim_verification"]["global_claim_proven"] = False
        return r
    monkeypatch.setattr(v, "verify", indeterminate)
    with pytest.raises(SystemExit) as exc:
        v.main()
    assert exc.value.code == 3
    assert "indeterminate" in capsys.readouterr().err
    (a/"selection.json").write_bytes(b"{}")
    with pytest.raises(SystemExit) as exc:
        v.main()
    assert exc.value.code == 2
    assert "blocked" in capsys.readouterr().err


def test_global_pool_limit_never_verified(monkeypatch):
    monkeypatch.setattr(v, "MAX_POOL", 7)
    rows = good()+good("validation")
    claim = {"selection_status": "SYNTHETIC_SEARCH_INDETERMINATE",
             "roles": {}, "basis": "global_candidate_limit"}
    assert v.verify_claims(rows, {r: Q for r in v.ROLES}, claim) == {
        "status": "INDETERMINATE_GLOBAL_LIMIT", "global_claim_proven": False, "roles": {}}
    claim["selection_status"] = "SYNTHETIC_MILP_FEASIBLE"
    with pytest.raises(AuditError):
        v.verify_claims(rows, {r: Q for r in v.ROLES}, claim)
