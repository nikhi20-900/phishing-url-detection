"""Reference integer feasibility and synthetic qualification boundary regressions."""
import itertools
import json
import random
from collections import Counter

import pytest

from experiments.phase7.external.qualification import select_issue42_synthetic as selector
from experiments.phase7.external.qualification.common import AuditError, NonSyntheticInput, digest, load_policy
from experiments.phase7.external.qualification.create_synthetic_fixture import fixture_data, write_fixture
from experiments.phase7.external.qualification.select_issue42_synthetic import Candidate, Quota, solve_role, solve_selection

HOME, PATH = "homepage", "single_path"
CAT_A, CAT_B, CAT_C = "education_research", "commercial_services", "publishing_media"
UNKNOWN = "other_unknown"
MINI = Quota({HOME: 2, PATH: 2}, 2, 1, 3, 2, 1, 3, 1)


def row(i, *, component=None, role="train", stratum=HOME, family="a", category=CAT_A):
    return Candidate(f"synthetic-{i:03}", component or f"fictional-component-{role}-{i}",
                     role, stratum, family, category, (i,))


def good_rows(role="train", offset=0):
    return [row(offset, role=role), row(offset+1, role=role, family="b", category=CAT_B),
            row(offset+2, role=role, stratum=PATH),
            row(offset+3, role=role, stratum=PATH, family="b", category=CAT_B)]


def brute_force(rows, q):
    """Independent small-space oracle, not using solver pruning or counters."""
    ordered = sorted(rows, key=lambda r: (r.rank, r.candidate_id))
    # combinations enumerate inclusion of earlier indexes preferentially.
    for group in itertools.combinations(ordered, q.total):
        s = Counter(r.stratum for r in group)
        f = Counter(r.family for r in group)
        c = Counter(r.category for r in group)
        if (len({r.component for r in group}) == q.total
                and all(s[k] == count for k, count in q.strata.items())
                and max(f.values()) <= q.source_cap
                and sum(n >= q.source_floor for n in f.values()) >= q.source_floor_count
                and all(n <= q.category_cap for n in c.values())
                and c[UNKNOWN] <= q.unknown_cap
                and sum(n >= q.category_floor for k, n in c.items() if k != UNKNOWN) >= q.known_category_floor_count):
            return [r.candidate_id for r in group]
    return []


def test_exact_frozen_quota_conversion():
    p = load_policy()["sampling"]
    train, val = (selector.quota_for(p, role) for role in selector.ROLES)
    assert train.total == 4000 and val.total == 1000
    assert train.strata == {"homepage": 800, "single_path": 1000, "deep_path": 1400, "query_bearing": 800}
    assert val.strata == {"homepage": 200, "single_path": 250, "deep_path": 350, "query_bearing": 200}
    assert (train.source_floor, train.source_cap, train.category_floor, train.category_cap, train.unknown_cap) == (400, 2000, 400, 1600, 400)
    assert (val.source_floor, val.source_cap, val.category_floor, val.category_cap, val.unknown_cap) == (100, 500, 100, 400, 100)
    assert train.source_floor_count == val.source_floor_count == 3
    assert train.known_category_floor_count == val.known_category_floor_count == 4


def test_reference_feasible():
    r = solve_role(good_rows(), MINI)
    assert r["status"] == "FEASIBLE_REFERENCE"
    assert r["selected_ids"] == [x.candidate_id for x in good_rows()]
    assert r["selected_counts"]["components"] == 4


def test_component_and_stratum_greedy_trap():
    # Earliest homepage blocks the only second single-path component;
    # later homepage must be used to satisfy exact quotas.
    rows = [row(0, component="shared"), row(1, family="b", category=CAT_B),
            row(2, family="b", category=CAT_B), row(3, component="shared", stratum=PATH),
            row(4, stratum=PATH, family="b", category=CAT_B)]
    r = solve_role(rows, MINI)
    assert r["status"] == "FEASIBLE_REFERENCE"
    assert r["selected_ids"] == [x.candidate_id for x in rows[1:]]
    assert r["selected_ids"] == brute_force(rows, MINI)
    assert solve_role(list(reversed(rows)), MINI) == r


def test_rank_not_candidate_id_order():
    rows = good_rows() + [row(4, family="b", category=CAT_B)]
    rows[-1] = Candidate("synthetic-zzz", rows[-1].component, "train", HOME, "b", CAT_B, (-1,))
    assert solve_role(rows, MINI)["selected_ids"][0] == "synthetic-zzz"


def test_necessary_bounds_use_unique_components():
    rows = [row(i, component="only", stratum=HOME if i < 3 else PATH,
                family="b" if i % 2 else "a", category=CAT_B if i % 2 else CAT_A) for i in range(6)]
    r = solve_role(rows, MINI)
    assert r["status"] == "INFEASIBLE_PROVEN"
    assert r["coverage"]["necessary_condition_shortfalls"]["total_distinct_components"] == 3
    assert r["coverage"]["necessary_condition_shortfalls"]["stratum:homepage"] == 1
    assert r["nodes_visited"] == 0


def test_interacting_constraints_infeasible_despite_necessary_bounds():
    # Exact two homepages require source a/category a; both paths are
    # from a or two share the same component. Source cap 3 prevents a solution.
    rows = [row(0), row(1), row(2, stratum=PATH), row(3, stratum=PATH),
            row(4, stratum=HOME, family="b", category=CAT_B, component="shared"),
            row(5, stratum=HOME, family="b", category=CAT_B, component="shared")]
    # Tight source cap: two families with at least two rows each, but b
    # only has one distinct component. Use a separate quota for the trap.
    q = Quota({HOME: 2, PATH: 2}, 2, 1, 2, 2, 1, 3, 1)
    assert not brute_force(rows, q)
    r = solve_role(rows, q)
    assert r["coverage"]["necessary_condition_shortfalls"] == {}
    assert r["status"] == "INFEASIBLE_PROVEN" and r["basis"] == "exhaustive_search"


def test_source_and_known_category_floor_shortfalls():
    rows = [row(i, stratum=HOME if i < 2 else PATH) for i in range(4)]
    r = solve_role(rows, MINI)
    assert r["coverage"]["necessary_condition_shortfalls"] == {
        "source_families_meeting_floor": 1, "known_categories_meeting_floor": 1}


def test_unknown_is_not_known_and_cap_applies():
    rows = good_rows() + [row(4, category=UNKNOWN), row(5, family="b", category=UNKNOWN)]
    assert solve_role(rows, MINI)["selected_ids"] == brute_force(rows, MINI)
    rows = [row(0, category=UNKNOWN), row(1, family="b", category=UNKNOWN),
            row(2, stratum=PATH), row(3, stratum=PATH, category=CAT_B, family="b")]
    assert solve_role(rows, MINI)["status"] == "INFEASIBLE_PROVEN"


def test_node_limit_never_proves_shortfall_or_emits_partial_rows():
    r = solve_role(good_rows(), MINI, max_nodes=2)
    assert r["status"] == "UNKNOWN_RESOURCE_LIMIT"
    assert r["basis"] == "node_limit" and r["nodes_visited"] == 2
    assert r["selected_ids"] == [] and r["selected_counts"] is None


def test_candidate_limit_unknown_not_infeasible():
    r = solve_role(good_rows(), MINI, max_candidates=3)
    assert r["status"] == "UNKNOWN_RESOURCE_LIMIT"
    assert r["basis"] == "candidate_limit"


def test_never_move_components_to_fill_other_role():
    r = solve_selection(good_rows(), {role: MINI for role in selector.ROLES})
    assert r["selection_status"] == "SYNTHETIC_SHORTFALL_PROVEN"
    assert r["roles"]["train"]["status"] == "FEASIBLE_REFERENCE"
    assert not any(s["selected_ids"] for s in r["roles"].values())


def test_two_feasible_roles():
    r = solve_selection(good_rows() + good_rows("validation", 10), {role: MINI for role in selector.ROLES})
    assert r["selection_status"] == "SYNTHETIC_REFERENCE_FEASIBLE"
    assert all(len(s["selected_ids"]) == 4 for s in r["roles"].values())


def test_cross_role_component_is_error():
    with pytest.raises(AuditError, match="cross-role"):
        solve_selection([row(0, component="shared"), row(1, component="shared", role="validation")],
                        {role: MINI for role in selector.ROLES})


def test_duplicate_ids_are_error():
    with pytest.raises(AuditError):
        solve_role([row(0), row(0)], MINI)


@pytest.mark.parametrize("seed", range(20))
def test_reference_matches_independent_exhaustive_oracle(seed):
    rng = random.Random(seed)
    rows = [row(i, component=f"component-{rng.randrange(7)}", stratum=rng.choice([HOME, PATH]),
                family=rng.choice(["a", "b", "c"]), category=rng.choice([CAT_A, CAT_B, CAT_C, UNKNOWN]))
            for i in range(10)]
    expected = brute_force(rows, MINI)
    actual = solve_role(rows, MINI)
    assert actual["selected_ids"] == expected
    assert actual["status"] == ("FEASIBLE_REFERENCE" if expected else "INFEASIBLE_PROVEN")
    rng.shuffle(rows)
    assert solve_role(rows, MINI) == actual


def test_real_frozen_targets_fixture_reports_only_shortfall_and_deterministic_bytes(tmp_path):
    fixture = write_fixture(tmp_path / "fixture")
    a, b = tmp_path / "a", tmp_path / "b"
    first, second = selector.run(fixture, a), selector.run(fixture, b)
    assert first == second
    assert first["selection_status"] == "SYNTHETIC_SHORTFALL_PROVEN"
    assert first["qualification_status"] == "BLOCKED_ACTIVATION"
    assert first["qualified_dataset"] is False and first["real_admissions"] == 0
    assert first["dataset_partitions_written"] is False
    assert first["roles"]["train"]["coverage"]["eligible_components"] == 5
    assert first["roles"]["validation"]["coverage"]["eligible_components"] == 2
    assert first["roles"]["train"]["coverage"]["necessary_condition_shortfalls"]["total_distinct_components"] == 3995
    assert first["roles"]["validation"]["coverage"]["necessary_condition_shortfalls"]["total_distinct_components"] == 998
    assert set(p.name for p in a.iterdir()) == {"selection.json", "output-manifest.json"}
    for p in a.iterdir():
        assert p.read_bytes() == (b / p.name).read_bytes()
    raw = (a / "selection.json").read_bytes()
    assert b"https://" not in raw and b"SYNTHETIC:" not in raw
    assert json.loads((a / "output-manifest.json").read_text())["outputs"]["selection.json"] == digest(raw)


def test_non_synthetic_fixture_blocks_publication(tmp_path):
    data = fixture_data()
    data["candidates.json"][0]["url"] = "https://example.com/"
    fixture = write_fixture(tmp_path / "fixture", data)
    output = tmp_path / "output"
    with pytest.raises(NonSyntheticInput):
        selector.run(fixture, output)
    assert not output.exists()


def test_input_hash_mutation_blocks_publication(tmp_path, monkeypatch):
    fixture = write_fixture(tmp_path / "fixture")
    build = selector.build_report

    def mutate(bundle, policy):
        report = build(bundle, policy)
        (fixture / "candidates.json").write_bytes(b"[]")
        return report

    monkeypatch.setattr(selector, "build_report", mutate)
    with pytest.raises(AuditError, match="changed"):
        selector.run(fixture, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_staged_mutation_and_existing_destination_fail_closed(tmp_path, monkeypatch):
    fixture = write_fixture(tmp_path / "fixture")
    output = tmp_path / "output"
    output.mkdir()
    (output / "keep").write_text("preserve")
    with pytest.raises(AuditError, match="new output"):
        selector.run(fixture, output)
    assert (output / "keep").read_text() == "preserve"
    read = selector._read_local

    def mutate(root, name):
        if name == "selection.json":
            return b"changed"
        return read(root, name)

    monkeypatch.setattr(selector, "_read_local", mutate)
    with pytest.raises(AuditError, match="staged selection"):
        selector.run(fixture, tmp_path / "new-output")
    assert not (tmp_path / "new-output").exists()


def test_scaled_nontrivial_source_and_category_floors():
    # Miniature, test-only exact quotas with nontrivial floor counts.
    q = Quota({HOME: 4, PATH: 4}, 3, 2, 4, 4, 2, 3, 1)
    cats = [CAT_A, CAT_B, CAT_C, "civic_nonprofit"]
    families = ["a", "b", "c"]
    rows = [
        row(i, stratum=HOME if i < 4 else PATH, family=families[i % 3],
            category=cats[i % 4]) for i in range(8)
    ]
    # Higher-ranked extra rows compete with multiple floors/caps.
    rows += [row(8, family="a", category=CAT_A), row(9, stratum=PATH, family="b", category=UNKNOWN)]
    assert solve_role(rows, q)["selected_ids"] == brute_force(rows, q)
    assert solve_role(rows, q)["status"] == "FEASIBLE_REFERENCE"
    # Only one row remains in the fourth known category.
    rows = [r for r in rows if r.candidate_id != "synthetic-007"]
    assert solve_role(rows, q)["status"] == "INFEASIBLE_PROVEN"
    assert solve_role(rows, q)["coverage"]["necessary_condition_shortfalls"]["known_categories_meeting_floor"] == 1
