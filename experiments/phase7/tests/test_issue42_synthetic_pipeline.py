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
    assert result["synthetic_intake_count"] == result["synthetic_review_queue_count"] == 9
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
    from experiments.phase7.external.qualification.verify_issue42_synthetic import verify
    assert verify(tmp_path / "fixture", tmp_path / "audit")["verified"] is True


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


def isolate(data, name="root"):
    data["candidates.json"] = [candidate(data, name)]
    data["reviews.json"] = [find(data, "reviews.json", "candidate_id", "candidate-" + name)]


def reissue_source_lock(data, source_id, record_id, **changes):
    """Explicit test-only reissue of one fictional source record's snapshot.

    Needed to isolate chronology from the evidence-lock invariants. Ordinary
    tamper tests intentionally leave the source snapshots unchanged.
    """
    import base64
    source = find(data, "sources.json", "source_id", source_id)
    old = source["snapshot_sha256"]
    metadata = json.loads(base64.b64decode(source["snapshot_b64"])[len(b"SYNTHETIC:"):])
    record = find({"records": metadata["records"]}, "records", "record_id", record_id)
    record.update(changes)
    raw = b"SYNTHETIC:" + canonical_json(metadata)
    source["snapshot_b64"] = base64.b64encode(raw).decode("ascii")
    source["snapshot_sha256"] = digest(raw)
    for row in data["candidates.json"]:
        if row["source_id"] == source_id:
            assert row["source_snapshot_sha256"] == old
            row["source_snapshot_sha256"] = source["snapshot_sha256"]


@pytest.mark.parametrize("part,expected", [
    ("page", "missing_or_insufficient_page_evidence"),
    ("corroboration", "missing_independent_corroboration"),
    ("both", "missing_or_insufficient_page_evidence"),
    ("capture_id", "missing_or_insufficient_page_evidence"),
    ("capture_mime", "missing_or_insufficient_page_evidence"),
    ("capture_status", "missing_or_insufficient_page_evidence"),
    ("reference_id", "missing_independent_corroboration"),
    ("reference_purpose", "missing_independent_corroboration"),
])
def test_locked_source_record_binds_exact_evidence(tmp_path, part, expected):
    from experiments.phase7.external.qualification.verify_issue42_synthetic import verify
    data = fixture_data()
    isolate(data)
    snapshots = copy.deepcopy(data["sources.json"])
    page, other_page = chain(data)["hops"][-1], chain(data, "single")["hops"][-1]
    reference, other_reference = ref(data), ref(data, "single")
    if part in {"page", "both"}:
        page["payload_b64"], page["payload_sha256"] = other_page["payload_b64"], other_page["payload_sha256"]
    if part in {"corroboration", "both"}:
        reference["payload_b64"], reference["payload_sha256"] = other_reference["payload_b64"], other_reference["payload_sha256"]
    if part == "capture_id":
        page["capture_id"] = "renamed-fictional-capture"
    if part == "capture_mime":
        page["mime"] = "text/html"
    if part == "capture_status":
        page["status"] = 201
    if part == "reference_id":
        reference["corroboration_id"] = "renamed-fictional-reference"
        candidate(data)["corroboration_id"] = reference["corroboration_id"]
    if part == "reference_purpose":
        reference["purpose"] = "different fictional purpose"
    for event in reviews(data):
        event["page_sha256"] = page["payload_sha256"]
        event["corroboration_sha256"] = reference["payload_sha256"]
    assert data["sources.json"] == snapshots
    result = run_data(tmp_path, data)
    row = rec(result, "root")
    assert row["reason"] == expected and result["synthetic_eligible_candidate_count"] == 0
    assert result["synthetic_intake_count"] == 1 and result["synthetic_review_queue_count"] == 0
    if part == "both":
        assert row["observed_reasons"] == ["missing_or_insufficient_page_evidence", "missing_independent_corroboration"]
    assert verify(tmp_path / "fixture", tmp_path / "audit")["verified"]


@pytest.mark.parametrize("record,location", [
    ("historical", "capture_payload"), ("holdout", "corroboration_url"),
    ("cross", "redirect_location"), ("cross", "redirect_url"),
    ("duplicate", "capture_payload"), ("missing", "corroboration_payload"),
    ("historical", "candidate_url"), ("historical", "capture_url"),
    ("orphan", "capture_payload"), ("orphan", "corroboration_url"),
    ("historical", "invalid_payload"),
])
def test_whole_fixture_synthetic_scope_even_when_unused(tmp_path, record, location):
    import base64
    from experiments.phase7.external.qualification.verify_issue42_synthetic import verify
    data = fixture_data()
    name = "single" if record == "orphan" else record
    if record == "orphan":
        isolate(data, "root")  # single's chain/reference remain dangling.
    page = chain(data, name)["hops"][-1]
    reference = ref(data, name)
    # Reserved .invalid is fictional but outside the .test-only fixture boundary.
    outside = "https://synthetic-probe.invalid/"
    markerless = b"Fictional bytes intentionally missing marker"
    if location == "capture_payload":
        page["payload_b64"], page["payload_sha256"] = base64.b64encode(markerless).decode(), digest(markerless)
    elif location == "corroboration_payload":
        reference["payload_b64"], reference["payload_sha256"] = base64.b64encode(markerless).decode(), digest(markerless)
    elif location == "corroboration_url":
        reference["subject_url"] = outside
    elif location == "candidate_url":
        candidate(data, name)["url"] = outside
    elif location == "redirect_location":
        chain(data, name)["hops"][0]["location"] = outside
    elif location in {"redirect_url", "capture_url"}:
        page["url"] = outside
    elif location == "invalid_payload":
        page["payload_b64"] = "not-base64!"
    fixture = write_fixture(tmp_path / "fixture", data)
    # Also check verifier rejects the *new* nonconforming input bundle even
    # against a valid pre-existing output, rather than merely returning a mismatch.
    valid = write_fixture(tmp_path / "valid")
    audit.run(valid, tmp_path / "valid-out")
    with pytest.raises(NonSyntheticInput):
        audit.run(fixture, tmp_path / "result")
    assert not (tmp_path / "result").exists()
    with pytest.raises(NonSyntheticInput):
        verify(fixture, tmp_path / "valid-out")


@pytest.mark.parametrize("latest", ["source_observation", "capture", "corroboration", "equal"])
def test_review_timestamp_after_all_referenced_evidence(tmp_path, latest):
    from experiments.phase7.external.qualification.evidence_ingestion import evidence_record_digest
    from experiments.phase7.external.qualification.verify_issue42_synthetic import verify
    data = fixture_data()
    isolate(data)
    page = chain(data)["hops"][0]
    reference = ref(data)
    # Source observation at noon, capture at 09:00, corroboration at 09:00,
    # reviews at 10:00. Independently lock the modified fixture records.
    page["captured_at"] = "2026-11-01T09:00:00Z"
    reference["observed_at"] = "2026-11-01T09:00:00Z"
    reviewed = "2026-11-01T10:00:00Z"
    if latest == "capture":
        page["captured_at"] = "2026-11-01T14:00:00Z"
        reviewed = "2026-11-01T13:00:00Z"
    elif latest == "corroboration":
        reference["observed_at"] = "2026-11-01T14:00:00Z"
        reviewed = "2026-11-01T13:00:00Z"
    elif latest == "equal":
        reviewed = "2026-11-01T12:00:00Z"
    reissue_source_lock(data, candidate(data)["source_id"], candidate(data)["record_id"],
                        evidence_sha256=evidence_record_digest(chain(data)))
    reissue_source_lock(data, reference["source_id"], reference["record_id"],
                        observed_at=reference["observed_at"], evidence_sha256=evidence_record_digest(reference))
    for event in reviews(data):
        event["reviewed_at"] = reviewed
    result = run_data(tmp_path, data)
    expected = None if latest == "equal" else "review_not_agreed"
    assert rec(result, "root")["reason"] == expected
    # Valid evidence still belongs in the blinded queue, even when review fails.
    assert result["synthetic_review_queue_count"] == 1
    assert verify(tmp_path / "fixture", tmp_path / "audit")["verified"]


def test_adjudicator_cannot_predate_initial_reviews(tmp_path):
    data = fixture_data()
    isolate(data, "adjudicated")
    reviews(data, "adjudicated")[-1]["reviewed_at"] = "2026-12-19T11:00:00Z"
    report = run_data(tmp_path, data)
    assert rec(report, "adjudicated")["reason"] == "review_not_agreed"


@pytest.mark.parametrize("kind", ["audit", "manifest", "rehash_both", "extra_file"])
def test_staged_output_mutation_at_postflight_blocks_publish(tmp_path, monkeypatch, kind):
    fixture = write_fixture(tmp_path / "fixture")
    original = FixtureInputs.recheck
    def mutate(bundle):
        original(bundle)
        stage = next(tmp_path.glob("tmp*/audit"))
        if kind == "extra_file":
            (stage / "unexpected.json").write_bytes(b"{}")
            return
        if kind in {"audit", "rehash_both"}:
            path = stage / "audit.json"
            path.write_bytes(path.read_bytes() + b" ")
        manifest_path = stage / "output-manifest.json"
        if kind == "manifest":
            manifest_path.write_bytes(manifest_path.read_bytes() + b" ")
        elif kind == "rehash_both":
            manifest = json.loads(manifest_path.read_bytes())
            manifest["outputs"]["audit.json"] = digest((stage / "audit.json").read_bytes())
            manifest_path.write_bytes(canonical_json(manifest))
    monkeypatch.setattr(FixtureInputs, "recheck", mutate)
    with pytest.raises(AuditError, match="staged synthetic output changed"):
        audit.run(fixture, tmp_path / "result")
    assert not (tmp_path / "result").exists()


@pytest.mark.parametrize("target_kind", ["empty", "nonempty", "symlink"])
def test_atomic_publish_never_replaces_concurrent_destination(tmp_path, monkeypatch, target_kind):
    fixture = write_fixture(tmp_path / "fixture")
    out = tmp_path / "result"
    original = audit.publish_noreplace
    identity = {}
    def race(staged, destination):
        if target_kind == "symlink":
            (tmp_path / "other").mkdir()
            destination.symlink_to(tmp_path / "other", target_is_directory=True)
        else:
            destination.mkdir()
            if target_kind == "nonempty":
                (destination / "sentinel").write_text("preserve")
        identity["inode"] = destination.lstat().st_ino
        return original(staged, destination)
    monkeypatch.setattr(audit, "publish_noreplace", race)
    with pytest.raises(AuditError, match="new output directory"):
        audit.run(fixture, out)
    assert out.lstat().st_ino == identity["inode"]
    if target_kind == "nonempty":
        assert (out / "sentinel").read_text() == "preserve"
    elif target_kind == "symlink":
        assert out.is_symlink() and not list((tmp_path / "other").iterdir())
    else:
        assert not list(out.iterdir())


@pytest.mark.parametrize("kind,reason", [
    ("privacy", "sensitive_or_unauthorized"), ("date", "out_of_window"),
    ("url_digest", "date_or_url_mismatch"), ("unknown_source", "missing_source_or_capture"),
    ("multiple", "date_or_url_mismatch"),
])
def test_report_exclusion_source_and_all_observed_metadata_reasons(tmp_path, kind, reason):
    from experiments.phase7.external.qualification.verify_issue42_synthetic import verify
    data = fixture_data()
    isolate(data)
    c = candidate(data)
    if kind in {"privacy", "multiple"}:
        c["privacy_ok"] = False
    if kind in {"date", "multiple"}:
        c["observed_at"] = "2026-12-19T00:00:00Z"
    if kind in {"url_digest", "multiple"}:
        c["url_sha256"] = "0" * 64
    if kind == "unknown_source":
        c["source_id"] = "unknown-fictional-source"
    report = run_data(tmp_path, data)
    row = rec(report, "root")
    family = None if kind == "unknown_source" else "family-0"
    assert row["family"] == family
    assert row["reason"] == reason
    assert report["exclusions_by_family_stratum"][f"{reason}/{family or 'unknown'}/homepage"] == 1
    if kind == "multiple":
        assert row["observed_reasons"] == [reason, "sensitive_or_unauthorized", "out_of_window"]
        assert report["observed_exclusion_counts"] == dict.fromkeys(row["observed_reasons"], 1)
    assert verify(tmp_path / "fixture", tmp_path / "audit")["verified"]


@pytest.mark.parametrize("kind", ["page", "corroboration"])
def test_invalid_evidence_not_queued_for_review(tmp_path, kind):
    from experiments.phase7.external.qualification.verify_issue42_synthetic import verify
    data = fixture_data()
    isolate(data)
    target = chain(data)["hops"][0] if kind == "page" else ref(data)
    target["payload_sha256"] = "0" * 64
    report = run_data(tmp_path, data)
    assert report["synthetic_intake_count"] == 1
    assert report["synthetic_review_queue_count"] == 0
    assert report["synthetic_eligible_candidate_count"] == 0
    assert json.loads((tmp_path / "audit" / "blinded-review-queue.json").read_bytes()) == []
    assert verify(tmp_path / "fixture", tmp_path / "audit")["verified"]


def test_invalid_evidence_consumes_fixed_intake_slot_without_backfill(tmp_path):
    from experiments.phase7.external.qualification.verify_issue42_synthetic import verify_domain_logic
    data = fixture_data()
    data["candidates.json"] = [candidate(data), candidate(data, "insufficient")]
    data["reviews.json"] = [find(data, "reviews.json", "candidate_id", f"candidate-{n}")
                            for n in ("root", "insufficient")]
    # Unit-only policy copy exercising a small cap; no contract mutation.
    policy = copy.deepcopy(load_policy())
    policy["sampling"]["review_caps"]["homepage"] = 1
    bundle = FixtureInputs(write_fixture(tmp_path / "fixture", data))
    first, queue = audit.evaluate(bundle, policy)
    chosen = queue[0]["candidate_id"].removeprefix("candidate-")
    chain(data, chosen)["hops"][0]["payload_sha256"] = "0" * 64
    modified = FixtureInputs(write_fixture(tmp_path / "modified", data))
    second, queue = audit.evaluate(modified, policy)
    assert first["synthetic_intake_count"] == second["synthetic_intake_count"] == 1
    assert second["synthetic_review_queue_count"] == 0 and queue == []
    assert second["exclusion_counts"] == {"missing_or_insufficient_page_evidence": 1, "unreviewed_budget": 1}
    assert verify_domain_logic(modified, second, queue, policy)["synthetic_review_queue_count"] == 0


def test_legacy_unbound_fixture_schema_refused(tmp_path):
    fixture = write_fixture(tmp_path / "fixture")
    mpath = fixture / "manifest.json"
    manifest = json.loads(mpath.read_bytes())
    manifest["schema"] = "issue42-synthetic-v1"
    mpath.write_bytes(canonical_json(manifest))
    with pytest.raises(NonSyntheticInput):
        audit.run(fixture, tmp_path / "result")
    assert not (tmp_path / "result").exists()


def test_destination_symlink_created_before_path_resolution_is_not_followed(tmp_path, monkeypatch):
    fixture = write_fixture(tmp_path / "fixture")
    out = tmp_path / "result"
    other = tmp_path / "uncreated-target"
    original = Path.resolve
    def race(path, *args, **kwargs):
        if path == out or path == out.parent:
            if not out.is_symlink():
                out.symlink_to(other, target_is_directory=True)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "resolve", race)
    with pytest.raises(AuditError, match="new output directory"):
        audit.run(fixture, out)
    assert out.is_symlink() and not other.exists()
