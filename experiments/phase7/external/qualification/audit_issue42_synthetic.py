"""Offline synthetic-only evidence and dual-resolver domain audit, not a release builder."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import (
    AuditError, MODE, POLICY_SHA256, FixtureInputs, Reject, canonical_json, digest, load_policy,
)
from .domain_verification import (
    ExclusionRegistry, SyntheticPSL, audit_chain, components, identify, split_role,
)
from .evidence_ingestion import EvidenceInputs


def deterministic_intake(pool, caps):
    """Per-stratum, round-robin lexical families, stable candidate rank order."""
    queues = defaultdict(lambda: defaultdict(list))
    for candidate_id, item in pool.items():
        queues[item["original"].stratum][item["source"]["family"]].append(candidate_id)
    retained = set()
    for stratum, by_family in sorted(queues.items()):
        ranked = {f: deque(sorted(ids, key=lambda i: pool[i]["rank"])) for f, ids in by_family.items()}
        cap = caps[stratum]
        count = 0
        while count < cap and any(ranked.values()):
            for family in sorted(ranked):
                if ranked[family] and count < cap:
                    retained.add(ranked[family].popleft())
                    count += 1
    return retained


def evaluate(bundle, policy):
    psl = SyntheticPSL(bundle.raw["psl.dat"])
    registry = ExclusionRegistry(bundle.json("historical.json"), bundle.json("holdout.json"), psl)
    evidence = EvidenceInputs(bundle, policy)
    sampling = policy["sampling"]
    seed = sampling["seed"]
    rows, pool = {}, {}
    for candidate_id, cand in sorted(evidence.candidates.items()):
        rec = {"candidate_id": candidate_id, "status": "EXCLUDED", "reason": None,
               "stratum": None, "family": None, "inventory_hits": {}}
        rows[candidate_id] = rec
        try:
            original = identify(cand["url"], psl)
            rec["stratum"] = original.stratum
            source, observed, chain = evidence.metadata(cand, original)
            rec["family"] = source["family"]
            identities = audit_chain(original, chain["hops"], psl)
            identities = [original, *identities]
            hits = registry.hits(identities)
            if hits:
                rec["inventory_hits"] = hits
                raise Reject("historical_overlap" if any(v["role"] == "historical" for v in hits.values())
                             else "holdout_overlap")
            rank_fields = (seed, "candidate", original.raw_digest, source["snapshot_sha256"], cand["record_id"])
            rank = (digest("\n".join(rank_fields).encode("utf-8")), rank_fields, candidate_id)
            pool[candidate_id] = {"original": original, "source": source, "observed": observed,
                                  "chain": chain, "identities": identities, "rank": rank,
                                  "keys": set().union(*(x.keys for x in identities))}
        except Reject as exc:
            rec["reason"] = exc.reason

    # Freeze component membership before evidence review and intake caps.
    component_keys = components({i: row["keys"] for i, row in pool.items()})
    # Preserve all duplicate lineage, select one primary candidate by fixed rank.
    by_url = defaultdict(list)
    for candidate_id, item in pool.items():
        by_url[item["original"].canonical_digest].append(candidate_id)
    primary = {}
    for ids in by_url.values():
        ids.sort(key=lambda i: pool[i]["rank"])
        first = ids[0]
        primary[first] = pool[first]
        if len(ids) > 1:
            rows[first]["duplicate_lineage_ids"] = sorted(ids)
        for i in ids[1:]:
            rows[i].update(reason="duplicate_or_same_group", primary_candidate_id=first)

    queued = deterministic_intake(primary, sampling["review_caps"])
    review_queue = []
    for candidate_id, item in sorted(primary.items()):
        rec = rows[candidate_id]
        if candidate_id not in queued:
            rec["reason"] = "unreviewed_budget"
            continue
        cand = evidence.candidates[candidate_id]
        # Review requests deliberately omit family/role/rank/label/score.
        review_queue.append({"candidate_id": candidate_id, "capture_chain_id": cand["capture_chain_id"],
                             "corroboration_id": cand["corroboration_id"]})
        rec["component_sha256"] = component_keys[candidate_id]
        rec["url_sha256"] = item["original"].raw_digest
        rec["canonical_url_sha256"] = item["original"].canonical_digest
        try:
            page, corroboration, capture_time = evidence.verify_evidence(
                cand, item["source"], item["observed"], item["chain"], item["identities"], psl)
            initial, adjudicators = evidence.verify_reviews(candidate_id, page, corroboration, capture_time)
            rec.update(status="SYNTHETIC_EVIDENCE_AND_DOMAIN_ELIGIBLE", reason=None,
                       page_sha256=page, corroboration_sha256=corroboration,
                       initial_reviews=initial, adjudications=adjudicators,
                       synthetic_role=split_role(seed, component_keys[candidate_id]))
        except Reject as exc:
            rec["reason"] = exc.reason

    eligible = [r for r in rows.values() if r["status"] == "SYNTHETIC_EVIDENCE_AND_DOMAIN_ELIGIBLE"]
    # This is eligibility, not selection: different URLs in one component may
    # be eligible but a future solver must choose at most one. No dataset rows.
    groups_by_role = defaultdict(set)
    for rec in eligible:
        groups_by_role[rec["synthetic_role"]].add(rec["component_sha256"])
    if groups_by_role["train"] & groups_by_role["validation"]:
        raise AuditError("component crossed synthetic roles")
    reason_counts = Counter(r["reason"] for r in rows.values() if r["reason"])
    hits_counts = Counter(name for rec in rows.values() for name in rec["inventory_hits"])
    eligibility_by_stratum = Counter(r["stratum"] for r in eligible)
    eligibility_by_family = Counter(r["family"] for r in eligible)
    exclusions_by_family_stratum = Counter(
        f'{r["reason"]}/{r["family"] or "unknown"}/{r["stratum"] or "unknown"}'
        for r in rows.values() if r["reason"])
    return {
        "schema": "issue42-synthetic-audit-v1", "mode": MODE, "contract_sha256": POLICY_SHA256,
        "qualification_status": "BLOCKED_ACTIVATION", "qualified_dataset": False,
        "real_admissions": 0, "dataset_partitions_written": False, "scoring_performed": False,
        "input_manifest_sha256": digest(bundle.manifest_raw), "input_sha256": bundle.hashes,
        "synthetic_psl_sha256": bundle.hashes["psl.dat"], "historical_inventory_scope": "synthetic fixtures only",
        "synthetic_inventories": registry.statistics, "inventory_hit_counts": dict(hits_counts),
        "candidate_count": len(rows), "synthetic_review_queue_count": len(review_queue),
        "synthetic_eligible_candidate_count": len(eligible),
        "synthetic_excluded_candidate_count": len(rows) - len(eligible),
        "synthetic_eligible_components": {k: len(v) for k, v in sorted(groups_by_role.items())},
        "synthetic_eligible_by_stratum": dict(eligibility_by_stratum),
        "synthetic_eligible_by_family": dict(eligibility_by_family),
        "exclusion_counts": dict(reason_counts), "exclusions_by_family_stratum": dict(exclusions_by_family_stratum),
        "synthetic_component_overlap_between_roles": 0,
        "limitations": [
            "Synthetic PSL and synthetic inventory only; real pinned PSL and required historical data not audited.",
            "Synthetic review events validate schema and logic, not authentic human decisions or benign labels.",
            "No quota solver, qualified release, real review, holdout qualification, training, or prediction.",
        ],
        "records": list(rows.values()),
    }, review_queue


def run(fixture, output):
    policy = load_policy()
    bundle = FixtureInputs(fixture)
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise AuditError("choose a new output directory")
    output = output.resolve()
    if output.is_relative_to(bundle.root):
        raise AuditError("output cannot be inside immutable fixture inputs")
    report, queue = evaluate(bundle, policy)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "audit"
        staged.mkdir()
        for name, data in (("audit.json", report), ("blinded-review-queue.json", queue)):
            (staged / name).write_bytes(canonical_json(data))
        manifest = {"mode": MODE, "qualified_dataset": False,
                    "outputs": {p.name: digest(p.read_bytes()) for p in sorted(staged.iterdir())}}
        (staged / "output-manifest.json").write_bytes(canonical_json(manifest))
        bundle.recheck()
        if output.exists() or output.is_symlink():
            raise AuditError("choose a new output directory")
        staged.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path, help="hash-locked synthetic fixture directory")
    parser.add_argument("--output", required=True, type=Path, help="new report directory (no train/val output)")
    args = parser.parse_args()
    try:
        report = run(args.fixture, args.output)
    except (AuditError, OSError, ValueError) as exc:
        # Controlled errors from internal code carry no raw inputs. Avoid
        # dumping arbitrary OS/parser exception content into logs.
        parser.exit(2, f"Audit blocked: {exc if isinstance(exc, AuditError) else 'invalid or inaccessible input'}\n")
    print(f"Synthetic audit: {report['candidate_count']} candidates; "
          f"{report['synthetic_eligible_candidate_count']} synthetic eligible; "
          f"{report['synthetic_excluded_candidate_count']} excluded. Real activation remains BLOCKED.")


if __name__ == "__main__":
    main()
