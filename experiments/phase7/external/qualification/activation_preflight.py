"""Blocked-only Issue #42 activation preflight and mock manifest integrity checks.

No real source access, permission approval, or activation operation exists.
A syntactically valid mock packet never changes any actual activation gate.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re

from .common import AuditError, MODE, POLICY_SHA256, canonical_json, decode_json, digest, fields, load_policy, sha_id

SCHEMA = "issue42-synthetic-activation-preflight-v1"
PREREQUISITES = (
    "approved_source_snapshots", "source_permissions", "reviewer_capacity_and_ids",
    "secure_storage_policy", "runtime_and_solver_lock", "historical_inventory_verification",
    "sealed_holdout_reservation", "independent_approval", "actual_acquisition_schedule_utc",
)
MAX_MANIFEST_BYTES = 128 * 1024


def frozen_readiness():
    """No real verification; enumerate unresolved requirements from actual frozen bytes."""
    policy = load_policy()
    a = policy["activation"]
    if (a["status"] != "BLOCKED_UNVERIFIED_PREREQUISITES"
            or any(a[name] is not None for name in PREREQUISITES)
            or a["requires_new_hashed_manifest"] is not True):
        raise AuditError("unexpected frozen activation status")
    return {"contract_sha256": POLICY_SHA256, "mode": MODE,
            "qualification_status": "BLOCKED_ACTIVATION", "real_activation_authorized": False,
            "real_admissions": 0, "actual_prerequisites": {name: "UNVERIFIED" for name in PREREQUISITES},
            "actual_approval_required": True}


def _mock_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"synthetic-[a-z0-9-]{1,60}", value):
        raise AuditError("mock identifiers must be explicitly synthetic")
    return value


def _count(value, minimum):
    if type(value) is not int or value < minimum:
        raise AuditError("insufficient or invalid mock count")


def validate_mock_packet(packet):
    """Verify strict, digest-bound mock readiness records without accepting real proof."""
    readiness = frozen_readiness()
    fields(packet, ["schema", "mode", "contract_sha256", "qualification_status", "prerequisites"])
    if (packet["schema"] != SCHEMA or packet["mode"] != MODE
            or packet["contract_sha256"] != POLICY_SHA256
            or packet["qualification_status"] != "BLOCKED_ACTIVATION"):
        raise AuditError("mock packet cannot authorize activation")
    records = fields(packet["prerequisites"], PREREQUISITES)
    simulated = {}
    exercise_ids = set()
    development_review_ids = set()
    custodian_id = None
    for name in PREREQUISITES:
        record = fields(records[name], ["state", "evidence", "evidence_sha256"])
        state = record["state"]
        if state == "UNVERIFIED":
            if record["evidence"] is not None or record["evidence_sha256"] is not None:
                raise AuditError("unverified mock record cannot assert evidence")
            simulated[name] = state
            continue
        if state != "SIMULATED_LOCKED":
            raise AuditError("only unverified or simulated prerequisites are allowed")
        item = fields(record["evidence"], ["mode", "prerequisite", "exercise_id", "details"])
        if item["mode"] != MODE or item["prerequisite"] != name:
            raise AuditError("mock evidence scope mismatch")
        exercise_ids.add(_mock_id(item["exercise_id"]))
        if sha_id(record["evidence_sha256"]) != digest(canonical_json(item)):
            raise AuditError("mock evidence digest mismatch")
        d = item["details"]
        if name == "reviewer_capacity_and_ids":
            fields(d, ["initial_decision_capacity", "reviewer_ids", "adjudicator_id"])
            _count(d["initial_decision_capacity"], 10_000)
            if not isinstance(d["reviewer_ids"], list) or len(d["reviewer_ids"]) < 2:
                raise AuditError("mock independent reviewer capacity missing")
            ids = [_mock_id(i) for i in d["reviewer_ids"]] + [_mock_id(d["adjudicator_id"])]
            if len(ids) != len(set(ids)):
                raise AuditError("mock independent reviewer identities overlap")
            development_review_ids.update(ids)
        elif name == "independent_approval":
            fields(d, ["technical_reviewer_id", "maintainer_id", "approval"])
            if (_mock_id(d["technical_reviewer_id"]) == _mock_id(d["maintainer_id"])
                    or d["approval"] != "SIMULATED_NOT_AUTHORIZATION"):
                raise AuditError("mock approval cannot substitute independent real approval")
        elif name == "sealed_holdout_reservation":
            fields(d, ["reservation_sha256", "custodian_id", "benign_domains", "phishing_domains"])
            sha_id(d["reservation_sha256"])
            custodian_id = _mock_id(d["custodian_id"])
            _count(d["benign_domains"], 5_000)
            _count(d["phishing_domains"], 1_000)
        elif name == "historical_inventory_verification":
            fields(d, ["synthetic_inventory_count", "inventory_index_sha256"])
            _count(d["synthetic_inventory_count"], 27)
            sha_id(d["inventory_index_sha256"])
        else:
            # Opaque mock lock references only; actual permission, source,
            # storage, runtime and schedule evidence must be separately verified.
            fields(d, ["mock_lock_id", "mock_lock_sha256"])
            _mock_id(d["mock_lock_id"])
            sha_id(d["mock_lock_sha256"])
        simulated[name] = state
    # Individual record hashes do not establish shared exercise scope or
    # independent roles across records. Check even a partially locked packet.
    if len(exercise_ids) > 1:
        raise AuditError("mock locked prerequisites refer to different exercises")
    if custodian_id is not None and custodian_id in development_review_ids:
        raise AuditError("mock holdout custodian overlaps development reviewers")
    return {**readiness, "mock_packet_sha256": digest(canonical_json(packet)),
            "mock_exercise_id": next(iter(exercise_ids), None),
            "simulated_prerequisites": simulated,
            "mock_prerequisites_locked": sum(s == "SIMULATED_LOCKED" for s in simulated.values()),
            "limitations": "Mock integrity/shape checks only; no actual source permission, evidence, identity, lineage, custodian or approval is authenticated."}


def inspect_file(path):
    p = Path(path)
    if p.is_symlink() or not p.is_file() or p.stat().st_size > MAX_MANIFEST_BYTES:
        raise AuditError("bounded local mock manifest file required")
    with p.open("rb") as stream:
        raw = stream.read(MAX_MANIFEST_BYTES + 1)
    if len(raw) > MAX_MANIFEST_BYTES:
        raise AuditError("mock manifest too large")
    result = validate_mock_packet(decode_json(raw))
    with p.open("rb") as stream:
        if stream.read(MAX_MANIFEST_BYTES + 1) != raw:
            raise AuditError("mock manifest changed during verification")
    frozen_readiness()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock-manifest", type=Path, help="optional simulated manifest; never authorizes collection")
    args = parser.parse_args()
    try:
        report = inspect_file(args.mock_manifest) if args.mock_manifest else frozen_readiness()
    except (AuditError, OSError, ValueError, TypeError, KeyError):
        parser.exit(2, "Activation preflight blocked: invalid or inaccessible mock input\n")
    print(canonical_json(report).decode().rstrip())


if __name__ == "__main__":
    main()
