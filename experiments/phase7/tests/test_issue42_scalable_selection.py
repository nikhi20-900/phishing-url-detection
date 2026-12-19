"""Offline synthetic MILP tests; dedicated pinned CI must run, not skip."""
import os
import random

import pytest

from experiments.phase7.external.qualification import select_issue42_scalable as s
from experiments.phase7.external.qualification.common import AuditError, load_policy
from experiments.phase7.external.qualification.create_synthetic_fixture import write_fixture
from experiments.phase7.external.qualification.select_issue42_synthetic import Candidate, Quota, quota_for, solve_role as reference


@pytest.fixture(autouse=True)
def pinned_runtime():
    if s.versions() != s.PINNED:
        if os.getenv("ISSUE42_REQUIRE_PINNED") == "1":
            pytest.fail(f"pinned solver environment required, found {s.versions()}")
        pytest.skip("dedicated pinned MILP CI runs these tests")


Q = Quota({"homepage": 2, "single_path": 2}, 2, 1, 3, 2, 1, 3, 1)
CATS = ["education_research", "commercial_services", "civic_nonprofit", "publishing_media"]
HOME, PATH = "homepage", "single_path"


def row(i, *, role="train", comp=None, stratum=HOME, fam="a", cat=CATS[0]):
    return Candidate(f"synthetic-{role}-{i}", comp or f"component-{role}-{i}", role, stratum, fam, cat, (i,))


def good_rows():
    return [row(0), row(1, fam="b", cat=CATS[1]), row(2, stratum=PATH), row(3, stratum=PATH, fam="b", cat=CATS[1])]


def test_greedy_trap_requires_backend_and_matches_reference():
    rows = [row(0, comp="shared"), row(1, fam="b", cat=CATS[1]),
            row(2, fam="b", cat=CATS[1]), row(3, comp="shared", stratum=PATH),
            row(4, stratum=PATH, fam="b", cat=CATS[1])]
    result = s.solve_role(rows, Q)
    assert result["status"] == "FEASIBLE_MILP_REFERENCE" and result["solver_calls"] > 0
    assert result["selected_ids"] == reference(rows, Q)["selected_ids"]
    assert s.solve_role(rows[::-1], Q) == result


@pytest.mark.parametrize("seed", range(30))
def test_matches_small_exact_reference(seed):
    rng = random.Random(seed)
    rows = [row(i, comp=f"component-{rng.randrange(8)}", stratum=rng.choice([HOME, PATH]),
                fam=rng.choice(["a", "b", "c"]), cat=rng.choice(CATS + ["other_unknown"]))
            for i in range(11)]
    expected = reference(rows, Q)
    actual = s.solve_role(rows, Q)
    assert actual["selected_ids"] == expected["selected_ids"]
    if expected["selected_ids"]:
        assert actual["status"] == "FEASIBLE_MILP_REFERENCE"
    else:
        assert actual["status"] in {"INFEASIBLE_SOLVER", "INFEASIBLE_PROVEN"}


def test_solver_infeasibility_distinct_from_proven_coverage_shortfall():
    rows = [row(0), row(1), row(2, stratum=PATH), row(3, stratum=PATH),
            row(4, comp="shared", fam="b", cat=CATS[1]), row(5, comp="shared", fam="b", cat=CATS[1])]
    q = Quota({HOME: 2, PATH: 2}, 2, 1, 2, 2, 1, 3, 1)
    r = s.solve_role(rows, q)
    assert r["status"] == "INFEASIBLE_SOLVER" and r["selected_ids"] == []


def test_interrupted_forced_search_never_exports_partial(monkeypatch):
    rows = [row(0, comp="shared"), row(1, fam="b", cat=CATS[1]),
            row(2, fam="b", cat=CATS[1]), row(3, comp="shared", stratum=PATH),
            row(4, stratum=PATH, fam="b", cat=CATS[1])]
    monkeypatch.setattr(s, "MAX_CALLS", 1)
    result = s.solve_role(rows, Q)
    assert result["status"] == "UNKNOWN_RESOURCE_OR_SOLVER"
    assert result["selected_ids"] == []


def test_invalid_witness_rejected(monkeypatch):
    class Bad:
        status = 0
        x = [0.5] * 99
    monkeypatch.setattr(s, "milp", lambda *args, **kwargs: Bad())
    rows = good_rows()
    model = s.SparseModel(rows, Q)
    assert model.probe(rows, Q, 1) == ("UNKNOWN_INVALID_WITNESS", None)


def test_no_partial_result_and_role_overlap():
    result = s.solve_selection(good_rows(), {r: Q for r in s.ROLES})
    assert result["selection_status"] == "SYNTHETIC_SHORTFALL_PROVEN"
    assert not any(r["selected_ids"] for r in result["roles"].values())
    with pytest.raises(AuditError):
        s.solve_selection([row(0, comp="shared"), row(1, role="validation", comp="shared")],
                          {r: Q for r in s.ROLES})


def test_runtime_pin_rejects_mismatch(monkeypatch):
    monkeypatch.setattr(s, "versions", lambda: {"numpy": "wrong"})
    with pytest.raises(AuditError, match="unlocked"):
        s.solve_role(good_rows(), Q)


def full_pool(role, q):
    # First exact quota-sized prefix has balanced independent families/categories.
    # Four later alternatives per component, including alias/stratum alternatives.
    base = []
    for stratum, count in sorted(q.strata.items()):
        for _ in range(count):
            i = len(base)
            base.append(row(i, role=role, stratum=stratum, fam="f" + str(i % 5), cat=CATS[i % 4]))
    rows = list(base)
    for repeat in range(4):
        for i, r in enumerate(base):
            rows.append(row(len(rows), role=role, comp=r.component, stratum=r.stratum,
                            fam="f" + str((i + repeat + 1) % 5), cat=CATS[(i + repeat + 1) % 4]))
    return rows, base


def test_full_25000_candidate_scale_and_actual_sparse_backend():
    sampling = load_policy()["sampling"]
    quotas = {r: quota_for(sampling, r) for r in s.ROLES}
    train, train_prefix = full_pool("train", quotas["train"])
    val, val_prefix = full_pool("validation", quotas["validation"])
    assert len(train) + len(val) == 25000
    all_rows = train + val
    result = s.solve_selection(all_rows, quotas)
    assert result["selection_status"] == "SYNTHETIC_MILP_FEASIBLE"
    assert result["roles"]["train"]["selected_ids"] == [r.candidate_id for r in train_prefix]
    assert result["roles"]["validation"]["selected_ids"] == [r.candidate_id for r in val_prefix]
    assert s.solve_selection(list(reversed(all_rows)), quotas) == result
    # Exercise actual sparse backend on full 20,000-row training problem,
    # rather than claiming the greedy checked-witness path tested HiGHS scale.
    model = s.SparseModel(train, quotas["train"])
    assert model.constraints.A.nnz < 7 * len(train)
    status, indices = model.probe(train, quotas["train"], s.MAX_CALL_SECONDS)
    assert status == "FEASIBLE" and s.valid_witness(train, list(indices), quotas["train"])


def test_cli_fixture_replay_is_blocked(tmp_path):
    fixture = write_fixture(tmp_path / "fixture")
    a, b = tmp_path / "a", tmp_path / "b"
    r = s.run(fixture, a)
    assert r == s.run(fixture, b)
    assert r["qualification_status"] == "BLOCKED_ACTIVATION" and r["real_admissions"] == 0
    assert r["selection_status"] == "SYNTHETIC_SHORTFALL_PROVEN"
    assert (a / "selection.json").read_bytes() == (b / "selection.json").read_bytes()
    assert set(p.name for p in a.iterdir()) == {"selection.json", "output-manifest.json"}
    with pytest.raises(AuditError, match="new output"):
        s.run(fixture, a)


def test_time_limited_incumbent_is_not_accepted(monkeypatch):
    class Limited:
        status = 1
        x = [1.0] * 10
    monkeypatch.setattr(s, "milp", lambda *args, **kwargs: Limited())
    rows = good_rows()
    assert s.SparseModel(rows, Q).probe(rows, Q, 1) == ("UNKNOWN_RESOURCE_OR_SOLVER", None)


def test_forged_witness_that_violates_counts_rejected(monkeypatch):
    rows = good_rows()
    model = s.SparseModel(rows, Q)
    class Forged:
        status = 0
        x = [0] * model.size
    monkeypatch.setattr(s, "milp", lambda *args, **kwargs: Forged())
    assert model.probe(rows, Q, 1) == ("UNKNOWN_INVALID_WITNESS", None)


def test_fixture_mutation_refuses_publish(tmp_path, monkeypatch):
    fixture = write_fixture(tmp_path / "fixture")
    original = s.report_for
    def change(bundle, policy):
        report = original(bundle, policy)
        (fixture / "candidates.json").write_bytes(b"[]")
        return report
    monkeypatch.setattr(s, "report_for", change)
    with pytest.raises(AuditError):
        s.run(fixture, tmp_path / "report")
    assert not (tmp_path / "report").exists()
