"""Create an inert deterministic .test fixture; no network, model or real archive."""
from __future__ import annotations

import argparse
import base64
from pathlib import Path

from .common import INPUT_NAMES, MODE, POLICY_SHA256, SCHEMA, canonical_json, digest, load_policy
from .domain_verification import HISTORICAL_IDS
from .evidence_ingestion import evidence_record_digest

OBSERVED = "2026-11-01T12:00:00Z"
REVIEWED = "2026-12-19T12:00:00Z"
PSL = b"""// SYNTHETIC TEST PSL; NOT PRODUCTION
// ICANN fixture
test
*.wild.test
!exception.wild.test
// PRIVATE fixture
hosted.test
"""


def payload(message):
    raw = ("SYNTHETIC:" + message).encode("utf-8")
    return base64.b64encode(raw).decode("ascii"), digest(raw)


def fixture_data():
    """Synthetic source registry, archived response bytes and review events."""
    sources = []
    for i in range(3):
        content, sha = payload(f"fixture source snapshot {i}")
        sources.append({"source_id": f"source-{i}", "family": f"family-{i}",
                        "snapshot_b64": content, "snapshot_sha256": sha,
                        "authorized": True, "synthetic": True})
    candidates, captures, corroborations, reviews = [], [], [], []

    def candidate(name, url, *, source_index=0, redirect=None, decisions=None):
        source = sources[source_index]
        other = sources[(source_index + 1) % len(sources)]
        candidate_id, record_id = f"candidate-{name}", f"record-{name}"
        page_b64, page_sha = payload(f"inert archived page fixture {name}; synthetic publisher context")
        ref_b64, ref_sha = payload(f"independent synthetic reference fixture {name}")
        final_url = redirect or url
        hops = []
        if redirect:
            redirect_b64, redirect_sha = payload(f"synthetic redirect response {name}")
            hops.append({"capture_id": f"hop-{name}", "url": url, "captured_at": OBSERVED,
                         "status": 302, "mime": "text/plain", "location": redirect,
                         "payload_b64": redirect_b64, "payload_sha256": redirect_sha})
        hops.append({"capture_id": f"capture-{name}", "url": final_url, "captured_at": OBSERVED,
                     "status": 200, "mime": "text/plain", "location": None,
                     "payload_b64": page_b64, "payload_sha256": page_sha})
        row = {"candidate_id": candidate_id, "source_id": source["source_id"], "record_id": record_id,
               "source_snapshot_sha256": source["snapshot_sha256"], "url": url,
               "url_sha256": digest(url.encode("utf-8")), "observed_at": OBSERVED,
               "privacy_ok": True, "category": "education_research", "geography": "unknown",
               "capture_chain_id": f"chain-{name}", "corroboration_id": f"ref-{name}"}
        candidates.append(row)
        captures.append({"chain_id": f"chain-{name}", "source_id": source["source_id"],
                         "record_id": record_id, "hops": hops})
        corroborations.append({"corroboration_id": f"ref-{name}", "source_id": other["source_id"],
                               "record_id": f"reference-{name}", "observed_at": OBSERVED,
                               "subject_url": final_url, "purpose": "synthetic fixture only",
                               "payload_b64": ref_b64, "payload_sha256": ref_sha})
        events = []
        for i, decision in enumerate(decisions or ["VERIFIED_BENIGN", "VERIFIED_BENIGN"]):
            events.append({"reviewer_id": f"synthetic-reviewer-{i}", "role": "initial" if i < 2 else "adjudicator",
                           "decision": decision, "reason": "synthetic event fixture, not a real reviewer",
                           "reviewed_at": REVIEWED, "page_sha256": page_sha, "corroboration_sha256": ref_sha,
                           "unresolved_conflict": False, "resolution": "synthetic disagreement resolution" if i >= 2 else None})
        reviews.append({"candidate_id": candidate_id, "events": events})
        return row

    candidate("root", "https://root-domain.test/")
    candidate("single", "https://single-domain.test/about", source_index=1)
    candidate("deep", "https://deep-domain.test/docs/topic", source_index=2)
    candidate("query", "https://query-domain.test/docs/topic?topic=fixture", source_index=2)
    candidate("tenant-a", "https://alpha.hosted.test/docs/topic", source_index=0)
    candidate("tenant-b", "https://beta.hosted.test/search?fixture=yes", source_index=1)
    candidate("redirect", "https://www.redirect-domain.test/start", source_index=1,
              redirect="https://redirect-domain.test/final")
    candidate("duplicate", "HTTPS://ROOT-DOMAIN.TEST:443/", source_index=1)
    candidate("historical", "https://sub.historic-01.test/new")
    candidate("holdout", "https://sub.reserved-benign.test/new")
    candidate("cross", "https://cross-domain.test/start", redirect="https://different-domain.test/end")
    candidate("insufficient", "https://insufficient-domain.test/", decisions=["INSUFFICIENT", "INSUFFICIENT"])
    candidate("adjudicated", "https://adjudicated-domain.test/page", decisions=["VERIFIED_BENIGN", "INSUFFICIENT", "VERIFIED_BENIGN"])
    missing = candidate("missing", "https://missing-domain.test/")
    missing["capture_chain_id"] = "missing-chain"
    # Freeze the exact record-level evidence as well as the source metadata.
    # The deliberately missing candidate still points at an absent chain;
    # its source snapshot attests the original generated chain.
    chains_by_record = {(r["source_id"], r["record_id"]): r for r in captures}
    for source in sources:
        sid = source["source_id"]
        records = [{"record_id": r["record_id"], "kind": "candidate", "url_sha256": r["url_sha256"],
                    "observed_at": r["observed_at"],
                    "evidence_sha256": evidence_record_digest(chains_by_record[(sid, r["record_id"])])}
                   for r in candidates if r["source_id"] == sid]
        records += [{"record_id": r["record_id"], "kind": "corroboration",
                     "url_sha256": digest(r["subject_url"].encode("utf-8")),
                     "observed_at": r["observed_at"], "evidence_sha256": evidence_record_digest(r)}
                    for r in corroborations if r["source_id"] == sid]
        raw = b"SYNTHETIC:" + canonical_json({"records": sorted(records, key=lambda r: r["record_id"])})
        source["snapshot_b64"] = base64.b64encode(raw).decode("ascii")
        source["snapshot_sha256"] = digest(raw)
        for row in candidates:
            if row["source_id"] == sid:
                row["source_snapshot_sha256"] = source["snapshot_sha256"]

    history = {name: [f"https://historic-{i:02}.test/historical"] for i, name in enumerate(HISTORICAL_IDS, 1)}
    history["history-27"].append("https://wild.test/")  # ordinary synthetic historical domain
    holdout = {"holdout-legitimate": ["https://reserved-benign.test/"],
               "holdout-phishing": ["https://reserved-phishing.test/"]}
    return {"sources.json": sources, "candidates.json": candidates, "captures.json": captures,
            "corroborations.json": corroborations, "reviews.json": reviews,
            "historical.json": history, "holdout.json": holdout, "psl.dat": PSL}


def write_fixture(directory, data=None):
    """Publish a synthetic fixture in a new directory with checksummed inputs."""
    load_policy()
    p = Path(directory)
    p.mkdir(parents=True, exist_ok=False)
    data = fixture_data() if data is None else data
    if set(data) != set(INPUT_NAMES):
        raise ValueError("invalid synthetic input set")
    hashes = {}
    for name in INPUT_NAMES:
        raw = data[name] if isinstance(data[name], bytes) else canonical_json(data[name])
        (p / name).write_bytes(raw)
        hashes[name] = digest(raw)
    manifest = {"schema": SCHEMA, "mode": MODE, "contract_sha256": POLICY_SHA256, "files": hashes}
    (p / "manifest.json").write_bytes(canonical_json(manifest))
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    write_fixture(args.output)
    print("Created checksummed, fictional .test fixture; no real evidence acquired.")


if __name__ == "__main__":
    main()
