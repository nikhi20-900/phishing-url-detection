"""Synthetic-only Issue #42 ingestion, evidence, domain and integrity regressions."""
import copy
import json
from pathlib import Path

import pytest

from experiments.phase7.external.qualification import audit_issue42_synthetic as audit
from experiments.phase7.external.qualification.common import (
    AuditError, FixtureInputs, NonSyntheticInput, Reject, canonical_json, digest, load_policy,
)
from experiments.phase7.external.qualification.create_synthetic_fixture import (
    PSL, fixture_data, payload, write_fixture,
)
from experiments.phase7.external.qualification.domain_verification import (
    ExclusionRegistry, SyntheticPSL, audit_chain, components, identify, split_role,
)


def find(data, name, key, value):
    return next(row for row in data[name] if row[key] == value)


def candidate(data, name="root"):
    return find(data, "candidates.json", "candidate_id", "candidate-" + name)


def chain(data, name="root"):
    return find(data, "captures.json", "chain_id", "chain-" + name)


def ref(data, name="root"):
    return find(data, "corroborations.json", "corroboration_id", "ref-" + name)


def reviews(data, name="root"):
    return find(data, "reviews.json", "candidate_id", "candidate-" + name)["events"]


def rec(result, name):
    return next(row for row in result["records"] if row["candidate_id"] == "candidate-" + name)


def run_data(tmp, data):
    fixture = write_fixture(tmp / "fixture", data)
    result = audit.run(fixture, tmp / "audit")
    return result


@pytest.fixture
def psl():
    return SyntheticPSL(PSL)


def test_frozen_policy_cannot_activate():
    p = load_policy()
    assert p["specification_status"] == "FROZEN_PENDING_ACTIVATION"
    assert p["activation"]["approved_source_snapshots"] is None


def test_demo_reports_only_synthetic_eligibility(tmp_path):
    result = run_data(tmp_path, fixture_data())
    assert result["candidate_count"] == 14
    assert result["synthetic_eligible_candidate_count"] == 8
    assert result["synthetic_excluded_candidate_count"] == 6
    assert result["qualification_status"] == "BLOCKED_ACTIVATION"
    assert result["qualified_dataset"] is False and result["real_admissions"] == 0
    assert result["dataset_partitions_written"] is False
    assert result["scoring_performed"] is False
    assert result["synthetic_eligible_components"] == {"train": 5, "validation": 2}
    assert result["synthetic_component_overlap_between_roles"] == 0
    assert rec(result, "historical")["reason"] == "historical_overlap"
    assert rec(result, "holdout")["reason"] == "holdout_overlap"
    assert rec(result, "cross")["reason"] == "cross_domain_redirect"
    assert rec(result, "missing")["reason"] == "missing_source_or_capture"
    assert rec(result, "insufficient")["reason"] == "review_not_agreed"
    assert rec(result, "adjudicated")["adjudications"] == 1
    tenants = [rec(result, "tenant-a"), rec(result, "tenant-b")]
    assert tenants[0]["component_sha256"] == tenants[1]["component_sha256"]
    assert tenants[0]["synthetic_role"] == tenants[1]["synthetic_role"]
    assert sum(rec(result, n)["reason"] == "duplicate_or_same_group" for n in ("root", "duplicate")) == 1
    outputs = set(p.name for p in (tmp_path / "audit").iterdir())
    assert outputs == {"audit.json", "blinded-review-queue.json", "output-manifest.json"}
    queue = json.loads((tmp_path / "audit/blinded-review-queue.json").read_text())
    assert all(set(r) == {"candidate_id", "capture_chain_id", "corroboration_id"} for r in queue)
    assert "https://" not in (tmp_path / "audit/audit.json").read_text()
    assert "SYNTHETIC:" not in (tmp_path / "audit/audit.json").read_text()


@pytest.mark.parametrize("url,stratum", [
    ("https://page.test", "homepage"), ("https://page.test/", "homepage"),
    ("https://page.test/?", "homepage"), ("https://page.test/page/", "single_path"),
    ("https://page.test//page//topic", "deep_path"), ("https://page.test/a%2Fb", "single_path"),
    ("https://page.test/a/b?x=1", "query_bearing"), ("https://page.test/?x=1", "query_bearing"),
])
def test_stratum_raw_semantics(psl, url, stratum):
    assert identify(url, psl).stratum == stratum


def test_psl_private_wildcard_exception_and_legacy(psl):
    x = identify("https://sub.alpha.hosted.test/", psl)
    assert x.full_domain == "alpha.hosted.test" and x.legacy_domain == "hosted.test"
    assert identify("https://a.b.wild.test/", psl).full_domain == "a.b.wild.test"
    assert identify("https://a.exception.wild.test/", psl).full_domain == "exception.wild.test"
    with pytest.raises(Reject, match="unresolved_domain"):
        identify("https://b.wild.test/", psl)


def test_canonical_idna_and_default_ports(psl):
    a = identify("HTTPS://BÜCHER.TEST:443/path?q=1&y=2", psl)
    b = identify("https://xn--bcher-kva.test/path?q=1&y=2", psl)
    assert a.raw_digest != b.raw_digest and a.canonical_digest == b.canonical_digest
    assert a.canonical_digest != identify("https://xn--bcher-kva.test/path?y=2&q=1", psl).canonical_digest
    assert a.canonical_digest != identify("https://xn--bcher-kva.test:444/path?q=1&y=2", psl).canonical_digest


@pytest.mark.parametrize("url", [
    "ftp://site.test/a", "site.test/a", "https://user:pass@site.test/", "https://site.test/#",
    "https://site.test./", "http://127.0.0.1/", "https://site.test/a b", "https://site.test/a%Z1",
    "https://site.test:0/", "https://site.test:99999/", "https://site.test/a\\b", "https://.test/",
])
def test_reject_unsupported_or_ambiguous(psl, url):
    with pytest.raises(Reject):
        identify(url, psl)


def test_real_host_and_non_synthetic_psl_block(psl):
    with pytest.raises(NonSyntheticInput):
        identify("https://example.com/", psl)
    with pytest.raises(NonSyntheticInput):
        SyntheticPSL(b"com\n")
    with pytest.raises(NonSyntheticInput):
        SyntheticPSL(b"// SYNTHETIC TEST PSL; NOT PRODUCTION\ntest\ncom\n")


def test_components_transitively_group_and_stable():
    pool = {"a": {"full:one.test", "legacy:one.test"},
            "b": {"full:two.test", "legacy:one.test"},
            "c": {"full:two.test", "legacy:other.test"},
            "d": {"full:four.test", "legacy:four.test"}}
    first = components(pool)
    assert first["a"] == first["b"] == first["c"] != first["d"]
    assert first == components(dict(reversed(list(pool.items()))))
    role = split_role(load_policy()["sampling"]["seed"], first["a"])
    assert role in {"train", "validation"} and role == split_role(load_policy()["sampling"]["seed"], first["c"])


def test_legacy_and_bare_suffix_exclusions(psl):
    data = fixture_data()
    data["historical.json"]["history-01"].append("https://alpha.hosted.test/")
    data["historical.json"]["history-02"].append("https://b.wild.test/")
    registry = ExclusionRegistry(data["historical.json"], data["holdout.json"], psl)
    hit = registry.hits([identify("https://beta.hosted.test/a", psl)])
    assert "legacy_domain" in hit["history-01"]["kinds"]
    assert "full_domain" not in hit["history-01"]["kinds"]
    hit = registry.hits([identify("https://a.b.wild.test/a", psl)])
    assert "bare_suffix_namespace" in hit["history-02"]["kinds"]


@pytest.mark.parametrize("kind", ["missing", "empty", "unresolved", "holdout_overlap", "holdout_duplicate"])
def test_inventory_and_reservation_fail_closed(tmp_path, kind):
    data = fixture_data()
    if kind == "missing":
        del data["historical.json"]["history-01"]
    elif kind == "empty":
        data["historical.json"]["history-01"] = []
    elif kind == "unresolved":
        data["historical.json"]["history-01"] = ["not a URL"]
    elif kind == "holdout_overlap":
        data["holdout.json"]["holdout-legitimate"] = ["https://sub.historic-01.test/"]
    else:
        data["holdout.json"]["holdout-phishing"] = ["https://reserved-phishing.test/", "https://sub.reserved-phishing.test/"]
    fixture = write_fixture(tmp_path / "fixture", data)
    with pytest.raises(AuditError):
        audit.run(fixture, tmp_path / "result")
    assert not (tmp_path / "result").exists()


@pytest.mark.parametrize("filename", ["candidates.json", "captures.json", "reviews.json", "psl.dat", "historical.json", "manifest.json"])
def test_changed_input_digest_blocks(tmp_path, filename):
    fixture = write_fixture(tmp_path / "fixture")
    # A manifest edit changes a pinned value rather than merely whitespace.
    if filename == "manifest.json":
        m = json.loads((fixture / filename).read_text())
        m["contract_sha256"] = "0" * 64
        (fixture / filename).write_bytes(canonical_json(m))
    else:
        p = fixture / filename
        p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(AuditError):
        audit.run(fixture, tmp_path / "result")
    assert not (tmp_path / "result").exists()


def test_symlink_and_non_synthetic_manifest_block(tmp_path):
    fixture = write_fixture(tmp_path / "fixture")
    f = fixture / "psl.dat"
    outside = tmp_path / "outside.dat"
    outside.write_bytes(f.read_bytes())
    f.unlink()
    f.symlink_to(outside)
    with pytest.raises(AuditError):
        audit.run(fixture, tmp_path / "result")
    f.unlink()
    f.write_bytes(PSL)
    m = json.loads((fixture / "manifest.json").read_text())
    m["mode"] = "REAL"
    (fixture / "manifest.json").write_bytes(canonical_json(m))
    with pytest.raises(NonSyntheticInput):
        audit.run(fixture, tmp_path / "result")


@pytest.mark.parametrize("kind,expected", [
    ("out_of_window", "out_of_window"), ("privacy", "sensitive_or_unauthorized"),
    ("url_digest", "date_or_url_mismatch"), ("capture_date", "date_or_url_mismatch"),
    ("capture_digest", "missing_or_insufficient_page_evidence"),
    ("empty_capture", "missing_or_insufficient_page_evidence"),
    ("capture_mime", "missing_or_insufficient_page_evidence"),
    ("capture_url", "date_or_url_mismatch"), ("conflict", "conflicting_label"),
    ("same_reviewer", "review_not_agreed"), ("review_digest", "review_not_agreed"),
    ("same_family", "missing_independent_corroboration"),
    ("other_subject", "missing_independent_corroboration"),
    ("ref_digest", "missing_independent_corroboration"),
    ("same_payload", "missing_independent_corroboration"),
])
def test_evidence_and_review_rejection(tmp_path, kind, expected):
    # Use single candidate to avoid canonical duplicate competition.
    data = fixture_data()
    data["candidates.json"] = [candidate(data)]
    data["reviews.json"] = [find(data, "reviews.json", "candidate_id", "candidate-root")]
    row, hop, corroboration, ev = candidate(data), chain(data)["hops"][0], ref(data), reviews(data)
    if kind == "out_of_window":
        row["observed_at"] = "2026-12-19T00:00:00Z"
    elif kind == "privacy":
        row["privacy_ok"] = False
    elif kind == "url_digest":
        row["url_sha256"] = "0" * 64
    elif kind == "capture_date":
        hop["captured_at"] = "2026-11-02T12:00:00Z"
    elif kind == "capture_digest":
        hop["payload_sha256"] = "0" * 64
    elif kind == "empty_capture":
        hop["payload_b64"], hop["payload_sha256"] = "", digest(b"")
    elif kind == "capture_mime":
        hop["mime"] = "image/png"
    elif kind == "capture_url":
        hop["url"] = "https://other.test/"
    elif kind == "conflict":
        ev[0]["unresolved_conflict"] = True
    elif kind == "same_reviewer":
        ev[0]["reviewer_id"] = ev[1]["reviewer_id"]
    elif kind == "review_digest":
        ev[0]["page_sha256"] = "0" * 64
    elif kind == "same_family":
        corroboration["source_id"] = row["source_id"]
    elif kind == "other_subject":
        corroboration["subject_url"] = "https://other.test/"
    elif kind == "ref_digest":
        corroboration["payload_sha256"] = "0" * 64
    else:
        corroboration["payload_b64"], corroboration["payload_sha256"] = hop["payload_b64"], hop["payload_sha256"]
    result = run_data(tmp_path, data)
    assert rec(result, "root")["reason"] == expected
    assert result["synthetic_eligible_candidate_count"] == 0


def test_unresolved_redirect_and_chain(psl):
    original = identify("https://redirect.test/a", psl)
    hops = [{"url": "https://redirect.test/a", "status": 302, "location": "https://redirect.test/b"},
            {"url": "https://redirect.test/c", "status": 200, "location": None}]
    with pytest.raises(Reject, match="unresolved_redirect"):
        audit_chain(original, hops, psl)
    hops[1]["url"] = "https://redirect.test/b"
    assert len(audit_chain(original, hops, psl)) == 2
    hops[1]["location"] = "https://redirect.test/c"
    with pytest.raises(Reject):
        audit_chain(original, hops, psl)


def test_unblinded_extra_review_field_is_blocked(tmp_path):
    data = fixture_data()
    reviews(data)[0]["model_score"] = .9
    fixture = write_fixture(tmp_path / "fixture", data)
    with pytest.raises(AuditError, match="unblinded"):
        audit.run(fixture, tmp_path / "result")


def test_non_synthetic_payload_and_host_fail_closed(tmp_path):
    data = fixture_data()
    candidate(data)["url"] = "https://example.com/"
    fixture = write_fixture(tmp_path / "fixture", data)
    with pytest.raises(NonSyntheticInput):
        audit.run(fixture, tmp_path / "result")
    data = fixture_data()
    source = data["sources.json"][0]
    source["snapshot_b64"] = "cmVhbCBkYXRh"
    source["snapshot_sha256"] = digest(b"real data")
    fixture = write_fixture(tmp_path / "fixture2", data)
    with pytest.raises(NonSyntheticInput):
        audit.run(fixture, tmp_path / "result")


def test_duplicate_ids_and_shared_source_family_block(tmp_path):
    data = fixture_data()
    data["candidates.json"].append(copy.deepcopy(data["candidates.json"][0]))
    fixture = write_fixture(tmp_path / "fixture", data)
    with pytest.raises(AuditError, match="duplicate"):
        audit.run(fixture, tmp_path / "result")
    data = fixture_data()
    source1, source2 = data["sources.json"][:2]
    source2["snapshot_b64"], source2["snapshot_sha256"] = source1["snapshot_b64"], source1["snapshot_sha256"]
    fixture = write_fixture(tmp_path / "fixture2", data)
    with pytest.raises(AuditError, match="independent families"):
        audit.run(fixture, tmp_path / "result")


def test_deterministic_replay_and_refuse_overwrite(tmp_path):
    fixture = write_fixture(tmp_path / "fixture")
    first, second = tmp_path / "first", tmp_path / "second"
    audit.run(fixture, first)
    audit.run(fixture, second)
    assert {p.name: p.read_bytes() for p in first.iterdir()} == {p.name: p.read_bytes() for p in second.iterdir()}
    with pytest.raises(AuditError, match="new output"):
        audit.run(fixture, first)
    with pytest.raises(AuditError, match="immutable fixture"):
        audit.run(fixture, fixture / "nested")


def test_order_permutation_preserves_semantic_records(tmp_path):
    data = fixture_data()
    first = write_fixture(tmp_path / "fixture", data)
    a = audit.run(first, tmp_path / "first")
    for name in ["sources.json", "candidates.json", "captures.json", "corroborations.json", "reviews.json"]:
        data[name].reverse()
    second = write_fixture(tmp_path / "fixture2", data)
    b = audit.run(second, tmp_path / "second")
    assert a["records"] == b["records"]
    assert a["exclusion_counts"] == b["exclusion_counts"]
    assert a["input_manifest_sha256"] != b["input_manifest_sha256"]


def test_postflight_mutation_rejects_publication(tmp_path, monkeypatch):
    fixture = write_fixture(tmp_path / "fixture")
    original = audit.evaluate
    def mutate(bundle, policy):
        result = original(bundle, policy)
        p = fixture / "reviews.json"
        p.write_bytes(p.read_bytes() + b" ")
        return result
    monkeypatch.setattr(audit, "evaluate", mutate)
    with pytest.raises(AuditError, match="changed during audit"):
        audit.run(fixture, tmp_path / "result")
    assert not (tmp_path / "result").exists()


def test_round_robin_intake_cap():
    class Original:
        stratum = "homepage"
    pool = {
        "a1": {"original": Original(), "source": {"family": "a"}, "rank": ("1",)},
        "a2": {"original": Original(), "source": {"family": "a"}, "rank": ("2",)},
        "b1": {"original": Original(), "source": {"family": "b"}, "rank": ("0",)},
    }
    assert audit.deterministic_intake(pool, {"homepage": 2}) == {"a1", "b1"}


def test_source_record_mismatch_even_with_valid_snapshot_hash(tmp_path):
    data = fixture_data()
    data["candidates.json"] = [candidate(data)]
    data["reviews.json"] = [find(data, "reviews.json", "candidate_id", "candidate-root")]
    row = candidate(data)
    row["url"] = "https://fabricated-record.test/"
    row["url_sha256"] = digest(row["url"].encode())
    # Even though candidate and corresponding archive agree, the pinned source
    # record still refers to the original URL.
    chain(data)["hops"][0]["url"] = row["url"]
    result = run_data(tmp_path, data)
    assert rec(result, "root")["reason"] == "date_or_url_mismatch"


def test_separate_domain_verifier_and_replay(tmp_path):
    from experiments.phase7.external.qualification.verify_issue42_synthetic import verify
    fixture = write_fixture(tmp_path / "fixture")
    out = tmp_path / "result"
    report = audit.run(fixture, out)
    v = verify(fixture, out)
    assert v["verified"] is True and v["real_admissions"] == 0
    assert v["independent_domain_checks"]["synthetic_candidates_checked"] == report["candidate_count"]
    assert v["independent_domain_checks"]["synthetic_role_overlap"] == 0
    assert v["byte_identical_evidence_replay"] is True


@pytest.mark.parametrize("kind", ["hash", "fake_role", "fake_overlap", "fake_queue", "fake_review"])
def test_separate_verifier_rejects_mutated_outputs(tmp_path, kind):
    from experiments.phase7.external.qualification.verify_issue42_synthetic import verify
    fixture = write_fixture(tmp_path / "fixture")
    out = tmp_path / "result"
    audit.run(fixture, out)
    path = out / ("blinded-review-queue.json" if kind == "fake_queue" else "audit.json")
    data = json.loads(path.read_text())
    if kind == "fake_queue":
        data.pop()
    elif kind == "fake_role":
        row = rec(data, "tenant-a")
        row["synthetic_role"] = "validation" if row["synthetic_role"] == "train" else "train"
    elif kind == "fake_overlap":
        rec(data, "historical")["inventory_hits"] = {}
    elif kind == "fake_review":
        rec(data, "insufficient")["reason"] = "missing_source_or_capture"
    else:
        data["real_admissions"] = 1
    path.write_bytes(canonical_json(data))
    if kind != "hash":
        # Even rehashing the tampered artifact must not fool the verifier.
        mpath = out / "output-manifest.json"
        m = json.loads(mpath.read_text())
        m["outputs"][path.name] = digest(path.read_bytes())
        mpath.write_bytes(canonical_json(m))
    with pytest.raises(AuditError):
        verify(fixture, out)


def test_zero_network_and_no_model_access(tmp_path, monkeypatch):
    import socket
    import urllib.request
    import joblib

    def forbidden(*args, **kwargs):
        pytest.fail("network or model artifact access attempted")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(joblib, "load", forbidden)
    result = run_data(tmp_path, fixture_data())
    assert result["scoring_performed"] is False


def test_contract_mutation_rejected_without_output(tmp_path, monkeypatch):
    from experiments.phase7.external.qualification import common
    fixture = write_fixture(tmp_path / "fixture")
    copy_dir = tmp_path / "fake-contract"
    copy_dir.mkdir()
    for ext in ("md", "json"):
        path = common.REPORTS / f"{common.PREFIX}.{ext}"
        (copy_dir / path.name).write_bytes(path.read_bytes())
    path = copy_dir / f"{common.PREFIX}.json"
    path.write_bytes(path.read_bytes() + b" ")
    monkeypatch.setattr(common, "REPORTS", copy_dir)
    with pytest.raises(AuditError, match="frozen v1 specification digest"):
        audit.run(fixture, tmp_path / "result")
    assert not (tmp_path / "result").exists()


def test_cross_private_suffix_redirect_rejected_under_full_resolver(psl):
    original = identify("https://alpha.hosted.test/a", psl)
    chain = [
        {"url": "https://alpha.hosted.test/a", "status": 302, "location": "https://beta.hosted.test/b"},
        {"url": "https://beta.hosted.test/b", "status": 200, "location": None},
    ]
    with pytest.raises(Reject, match="cross_domain_redirect"):
        audit_chain(original, chain, psl)


def test_ambiguous_empty_port_rejected(psl):
    with pytest.raises(Reject):
        identify("https://page.test:/", psl)
