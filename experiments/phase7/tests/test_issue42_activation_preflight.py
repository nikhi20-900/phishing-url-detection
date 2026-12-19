"""A simulated complete packet is never real activation authorization."""
from copy import deepcopy

import pytest

from experiments.phase7.external.qualification import activation_preflight as preflight
from experiments.phase7.external.qualification.common import AuditError, MODE, POLICY_SHA256, canonical_json, digest

SHA = "a" * 64


def packet():
    records = {}
    for name in preflight.PREREQUISITES:
        detail = {"mock_lock_id": "synthetic-lock", "mock_lock_sha256": SHA}
        if name == "reviewer_capacity_and_ids":
            detail = {"initial_decision_capacity": 10000, "reviewer_ids": ["synthetic-r1", "synthetic-r2"],
                      "adjudicator_id": "synthetic-adjudicator"}
        elif name == "independent_approval":
            detail = {"technical_reviewer_id": "synthetic-tech", "maintainer_id": "synthetic-maintainer",
                      "approval": "SIMULATED_NOT_AUTHORIZATION"}
        elif name == "sealed_holdout_reservation":
            detail = {"reservation_sha256": SHA, "custodian_id": "synthetic-custodian",
                      "benign_domains": 5000, "phishing_domains": 1000}
        elif name == "historical_inventory_verification":
            detail = {"synthetic_inventory_count": 27, "inventory_index_sha256": SHA}
        evidence = {"mode": MODE, "prerequisite": name, "exercise_id": "synthetic-exercise", "details": detail}
        records[name] = {"state": "SIMULATED_LOCKED", "evidence": evidence,
                         "evidence_sha256": digest(canonical_json(evidence))}
    return {"schema": preflight.SCHEMA, "mode": MODE, "contract_sha256": POLICY_SHA256,
            "qualification_status": "BLOCKED_ACTIVATION", "prerequisites": records}


def mutate(data, name, **kwargs):
    record = data["prerequisites"][name]
    record["evidence"]["details"].update(kwargs)
    record["evidence_sha256"] = digest(canonical_json(record["evidence"]))


def test_actual_all_unverified():
    r = preflight.frozen_readiness()
    assert r["qualification_status"] == "BLOCKED_ACTIVATION"
    assert r["real_activation_authorized"] is False and r["real_admissions"] == 0
    assert len(r["actual_prerequisites"]) == 9
    assert set(r["actual_prerequisites"].values()) == {"UNVERIFIED"}


def test_all_mock_locked_still_blocked_and_deterministic(tmp_path):
    data = packet()
    p = tmp_path / "mock.json"
    p.write_bytes(canonical_json(data))
    r = preflight.inspect_file(p)
    assert r == preflight.validate_mock_packet(data)
    assert r["mock_prerequisites_locked"] == 9
    assert r["mock_exercise_id"] == "synthetic-exercise"
    assert r["actual_prerequisites"] == preflight.frozen_readiness()["actual_prerequisites"]
    assert r["real_activation_authorized"] is False


@pytest.mark.parametrize("field,value", [("mode", "REAL"), ("qualification_status", "PASS"),
                                         ("contract_sha256", SHA)])
def test_mode_contract_and_activation_overrides_forbidden(field, value):
    data = packet()
    data[field] = value
    with pytest.raises(AuditError):
        preflight.validate_mock_packet(data)


@pytest.mark.parametrize("name,details", [
    ("reviewer_capacity_and_ids", {"initial_decision_capacity": 9999}),
    ("reviewer_capacity_and_ids", {"reviewer_ids": ["synthetic-r1", "synthetic-r1"]}),
    ("reviewer_capacity_and_ids", {"adjudicator_id": "synthetic-r1"}),
    ("independent_approval", {"technical_reviewer_id": "synthetic-maintainer"}),
    ("independent_approval", {"approval": "PASS"}),
    ("sealed_holdout_reservation", {"phishing_domains": 999}),
    ("sealed_holdout_reservation", {"benign_domains": True}),
    ("historical_inventory_verification", {"synthetic_inventory_count": 26}),
    ("source_permissions", {"mock_lock_id": "real-owner"}),
])
def test_rehashed_invalid_mock_attestations_rejected(name, details):
    data = packet()
    mutate(data, name, **details)
    with pytest.raises(AuditError):
        preflight.validate_mock_packet(data)


def test_missing_swap_and_digest_invalid():
    for variant in range(3):
        data = packet()
        records = data["prerequisites"]
        if variant == 0:
            del records["source_permissions"]
        elif variant == 1:
            records["source_permissions"] = deepcopy(records["secure_storage_policy"])
        else:
            records["source_permissions"]["evidence_sha256"] = "b" * 64
        with pytest.raises(AuditError):
            preflight.validate_mock_packet(data)


def test_unverified_state_can_only_have_null_evidence():
    data = packet()
    rec = data["prerequisites"]["source_permissions"]
    rec["state"] = "UNVERIFIED"
    with pytest.raises(AuditError):
        preflight.validate_mock_packet(data)
    rec.update(evidence=None, evidence_sha256=None)
    assert preflight.validate_mock_packet(data)["mock_prerequisites_locked"] == 8


def unlock_except(data, *names):
    for name, rec in data["prerequisites"].items():
        if name not in names:
            rec.update(state="UNVERIFIED", evidence=None, evidence_sha256=None)


@pytest.mark.parametrize("custodian", ["synthetic-r1", "synthetic-r2", "synthetic-adjudicator"])
@pytest.mark.parametrize("partial", [False, True])
def test_custodian_cannot_be_development_reviewer_across_records(custodian, partial):
    data = packet()
    mutate(data, "sealed_holdout_reservation", custodian_id=custodian)
    if partial:
        unlock_except(data, "reviewer_capacity_and_ids", "sealed_holdout_reservation")
    with pytest.raises(AuditError, match="custodian overlaps development reviewers"):
        preflight.validate_mock_packet(data)


@pytest.mark.parametrize("partial", [False, True])
def test_rehashed_cross_exercise_record_rejected(partial):
    data = packet()
    rec = data["prerequisites"]["independent_approval"]
    rec["evidence"]["exercise_id"] = "synthetic-other-exercise"
    rec["evidence_sha256"] = digest(canonical_json(rec["evidence"]))
    if partial:
        unlock_except(data, "independent_approval", "source_permissions")
    with pytest.raises(AuditError, match="different exercises"):
        preflight.validate_mock_packet(data)


@pytest.mark.parametrize("locked", [(), ("reviewer_capacity_and_ids",),
                                    ("sealed_holdout_reservation",),
                                    ("reviewer_capacity_and_ids", "sealed_holdout_reservation")])
def test_coherent_partial_packet_remains_blocked(locked):
    data = packet()
    unlock_except(data, *locked)
    report = preflight.validate_mock_packet(data)
    assert report["mock_prerequisites_locked"] == len(locked)
    assert report["mock_exercise_id"] == ("synthetic-exercise" if locked else None)
    assert report["qualification_status"] == "BLOCKED_ACTIVATION"
    assert report["real_activation_authorized"] is False
    assert set(report["actual_prerequisites"].values()) == {"UNVERIFIED"}
