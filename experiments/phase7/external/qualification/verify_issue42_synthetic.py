"""Recheck synthetic report hashes, independently recompute domain grouping and replay.

Shares the parser, PSL and evidence-schema primitives, but not the audit's
registry matching, union-find, duplicate selection or intake scheduling.
This does not constitute a real independent release verifier.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from .audit_issue42_synthetic import evaluate
from .common import (
    AUDIT_SCHEMA, AuditError, FixtureInputs, MODE, POLICY_SHA256, Reject, _read_local, canonical_json,
    decode_json, digest, fields, load_policy,
)
from .domain_verification import SyntheticPSL, audit_chain, identify
from .evidence_ingestion import EvidenceInputs


def verify_domain_logic(bundle, manifest, queue, policy):
    """Reference comparisons and graph traversal separate from the auditor."""
    psl = SyntheticPSL(bundle.raw["psl.dat"])
    e = EvidenceInputs(bundle, policy)
    history = bundle.json("historical.json")
    holdout = bundle.json("holdout.json")
    references = {
        name: (role, [identify(url, psl, allow_bare=(role == "historical")) for url in urls])
        for role, sets in (("historical", history), ("holdout", holdout))
        for name, urls in sets.items()
    }
    rows = {r["candidate_id"]: r for r in manifest["records"]}
    if len(rows) != len(manifest["records"]) or rows.keys() != e.candidates.keys():
        raise AuditError("synthetic report record coverage differs")
    seed = policy["sampling"]["seed"]
    pool = {}
    for candidate_id, candidate in sorted(e.candidates.items()):
        record = rows[candidate_id]
        reason = None
        hits = {}
        try:
            original = identify(candidate["url"], psl)
            source, observed, chain = e.metadata(candidate, original)
            identities = [original, *audit_chain(original, chain["hops"], psl)]
            # Independent direct pair comparisons (no ExclusionRegistry.hits).
            for name, (role, old_rows) in references.items():
                kinds = set()
                for new in identities:
                    for old in old_rows:
                        if new.raw_digest == old.raw_digest:
                            kinds.add("raw_url")
                        if new.canonical_digest == old.canonical_digest:
                            kinds.add("canonical_url")
                        if new.full_domain and new.full_domain == old.full_domain:
                            kinds.add("full_domain")
                        if new.legacy_domain and new.legacy_domain == old.legacy_domain:
                            kinds.add("legacy_domain")
                        if (not old.full_domain or not old.legacy_domain) and (
                                new.host == old.host or new.host.endswith("." + old.host)):
                            kinds.add("bare_suffix_namespace")
                if kinds:
                    hits[name] = {"role": role, "kinds": sorted(kinds)}
            if hits:
                reason = "historical_overlap" if any(x["role"] == "historical" for x in hits.values()) else "holdout_overlap"
            else:
                rank_fields = (seed, "candidate", original.raw_digest, source["snapshot_sha256"], candidate["record_id"])
                rank = (digest("\n".join(rank_fields).encode("utf-8")), rank_fields, candidate_id)
                pool[candidate_id] = {"keys": set().union(*(x.keys for x in identities)),
                    "canonical": original.canonical_digest, "rank": rank,
                    "stratum": original.stratum, "family": source["family"], "source": source,
                    "observed": observed, "chain": chain, "identities": identities}
        except Reject as exc:
            reason = exc.reason
        if record["family"] != e.known_family(candidate):
            raise AuditError("independent source attribution differs")
        if record["inventory_hits"] != hits or (reason is not None and (
                record["status"] != "EXCLUDED" or record["reason"] != reason)):
            raise AuditError("independent inventory/exclusion recomputation differs")

    # Independent graph traversal over record-to-key bipartite membership.
    key_to_records = defaultdict(set)
    for candidate_id, item in pool.items():
        for key in item["keys"]:
            key_to_records[key].add(candidate_id)
    groups = {}
    for candidate_id in sorted(pool):
        if candidate_id in groups:
            continue
        pending, members, keys = [candidate_id], set(), set()
        while pending:
            current = pending.pop()
            if current in members:
                continue
            members.add(current)
            for key in pool[current]["keys"] - keys:
                keys.add(key)
                pending.extend(key_to_records[key] - members)
        component = digest("\n".join(sorted(keys)).encode("utf-8"))
        groups.update({member: component for member in members})

    # Reference canonical dedupe followed by stratum-wise round-robin matrix.
    canonical = {}
    families = defaultdict(lambda: defaultdict(list))
    for i in sorted(pool, key=lambda k: pool[k]["rank"]):
        item = pool[i]
        if item["canonical"] in canonical:
            if rows[i]["reason"] != "duplicate_or_same_group" or rows[i].get("primary_candidate_id") != canonical[item["canonical"]]:
                raise AuditError("independent duplicate selection differs")
            continue
        canonical[item["canonical"]] = i
        families[item["stratum"]][item["family"]].append(i)
    expected_intake = set()
    for stratum, by_family in families.items():
        columns = [by_family[f] for f in sorted(by_family)]
        sequence = [i for line in zip_longest(*columns) for i in line if i is not None]
        kept = sequence[:policy["sampling"]["review_caps"][stratum]]
        expected_intake.update(kept)
        if any(rows[i]["reason"] != "unreviewed_budget" for i in sequence[len(kept):]):
            raise AuditError("independent review cap selection differs")
    expected_queue = set()
    for i in expected_intake:
        item = pool[i]
        try:
            e.verify_evidence(e.candidates[i], item["source"], item["observed"], item["chain"],
                              item["identities"], psl)
        except Reject as exc:
            if rows[i]["status"] != "EXCLUDED" or rows[i]["reason"] != exc.reason:
                raise AuditError("review queue contains invalid synthetic evidence")
        else:
            expected_queue.add(i)
    actual_queue = {r["candidate_id"] for r in queue}
    if (len(actual_queue) != len(queue) or expected_queue != actual_queue or
            manifest["synthetic_intake_count"] != len(expected_intake) or
            manifest["synthetic_review_queue_count"] != len(expected_queue)):
        raise AuditError("independent intake or blinded queue selection differs")
    eligible_groups = defaultdict(set)
    for candidate_id, row in rows.items():
        if candidate_id in expected_intake and row.get("component_sha256") != groups[candidate_id]:
            raise AuditError("independent connected component differs")
        if row["status"] == "SYNTHETIC_EVIDENCE_AND_DOMAIN_ELIGIBLE":
            if candidate_id not in actual_queue:
                raise AuditError("synthetic eligible record absent from queue")
            hash_bytes = bytes.fromhex(digest(f"{seed}\nsplit\n{groups[candidate_id]}".encode("utf-8")))
            role = "train" if int.from_bytes(hash_bytes[:8], "big") % 10000 < 8000 else "validation"
            if row.get("synthetic_role") != role:
                raise AuditError("independent split assignment differs")
            eligible_groups[role].add(groups[candidate_id])
    if eligible_groups["train"] & eligible_groups["validation"]:
        raise AuditError("independent split isolation failed")
    return {"synthetic_candidates_checked": len(rows), "synthetic_pre_review_components": len(set(groups.values())),
            "synthetic_role_overlap": 0, "synthetic_intake_count": len(expected_intake),
            "synthetic_review_queue_count": len(actual_queue)}


def verify(fixture, release):
    policy = load_policy()
    bundle = FixtureInputs(fixture)
    path = Path(release)
    if path.is_symlink() or not path.is_dir():
        raise AuditError("synthetic report directory required")
    path = path.resolve()
    names = {"audit.json", "blinded-review-queue.json", "output-manifest.json"}
    if {p.name for p in path.iterdir()} != names:
        raise AuditError("unexpected synthetic report directory contents")
    manifest_raw = _read_local(path, "output-manifest.json")
    output_manifest = fields(decode_json(manifest_raw), ["mode", "qualified_dataset", "outputs"])
    if output_manifest["mode"] != MODE or output_manifest["qualified_dataset"] is not False:
        raise AuditError("real qualification is forbidden")
    hashes = fields(output_manifest["outputs"], names - {"output-manifest.json"})
    raw = {name: _read_local(path, name) for name in sorted(hashes)}
    for name, data in raw.items():
        if digest(data) != hashes[name]:
            raise AuditError("synthetic report output digest mismatch")
    report, queue = decode_json(raw["audit.json"]), decode_json(raw["blinded-review-queue.json"])
    if (report["schema"] != AUDIT_SCHEMA or report["mode"] != MODE or report["contract_sha256"] != POLICY_SHA256
            or report["qualification_status"] != "BLOCKED_ACTIVATION" or report["qualified_dataset"] is not False):
        raise AuditError("synthetic activation boundary mismatch")
    # Revalidate fixture schema/reservation and re-exercise evidence primitives.
    replay_report, replay_queue = evaluate(bundle, policy)
    domain_checks = verify_domain_logic(bundle, report, queue, policy)
    if canonical_json(replay_report) != raw["audit.json"] or canonical_json(replay_queue) != raw["blinded-review-queue.json"]:
        raise AuditError("synthetic evidence replay differs from published report")
    bundle.recheck()
    if _read_local(path, "output-manifest.json") != manifest_raw or any(
            _read_local(path, name) != data for name, data in raw.items()):
        raise AuditError("synthetic report changed during verification")
    return {"mode": MODE, "verified": True, "real_admissions": 0, "qualification_status": "BLOCKED_ACTIVATION",
            "independent_domain_checks": domain_checks, "byte_identical_evidence_replay": True,
            "limitations": "Shared parser/PSL and evidence primitives; synthetic fixtures only; no real release qualification."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = verify(args.fixture, args.audit)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f"Verification blocked: {exc if isinstance(exc, AuditError) else 'invalid or inaccessible report'}\n")
    print(canonical_json(result).decode("utf-8"), end="")


if __name__ == "__main__":
    main()
