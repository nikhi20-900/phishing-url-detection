"""Validate synthetic metadata, inert evidence hashes and blinded review events."""
from __future__ import annotations

from .common import (
    AuditError, Reject, canonical_json, decode_json, digest, fields, identifier, index_records,
    nonempty, sha_id, synthetic_payload, utc, verified_payload,
)
from .domain_verification import assert_synthetic_url_scope, identify

SOURCE_FIELDS = (
    "source_id", "family", "snapshot_b64", "snapshot_sha256", "authorized", "synthetic",
)
CANDIDATE_FIELDS = (
    "candidate_id", "source_id", "record_id", "source_snapshot_sha256", "url", "url_sha256",
    "observed_at", "privacy_ok", "category", "geography", "capture_chain_id", "corroboration_id",
)
CHAIN_FIELDS = ("chain_id", "source_id", "record_id", "hops")
HOP_FIELDS = ("capture_id", "url", "captured_at", "status", "mime", "location", "payload_b64", "payload_sha256")
CORROBORATION_FIELDS = (
    "corroboration_id", "source_id", "record_id", "observed_at", "subject_url", "purpose",
    "payload_b64", "payload_sha256",
)
SOURCE_RECORD_FIELDS = ("record_id", "kind", "url_sha256", "observed_at", "evidence_sha256")


def evidence_record_digest(record):
    """Bind all chain/reference metadata and bytes to the source record."""
    return digest(canonical_json(record))


REVIEW_FIELDS = ("candidate_id", "events")
EVENT_FIELDS = (
    "reviewer_id", "role", "decision", "reason", "reviewed_at", "page_sha256",
    "corroboration_sha256", "unresolved_conflict", "resolution",
)


class EvidenceInputs:
    def __init__(self, bundle, policy):
        self.policy = policy
        self.sources = index_records(bundle.json("sources.json"), "source_id", SOURCE_FIELDS)
        if not self.sources:
            raise AuditError("no synthetic source registry")
        snapshot_families = {}
        self.source_records = {}
        for source in self.sources.values():
            identifier(source["family"])
            if source["synthetic"] is not True or source["authorized"] is not True:
                raise AuditError("synthetic source registry must explicitly permit fixture use")
            snapshot = sha_id(source["snapshot_sha256"])
            try:
                raw = verified_payload(source["snapshot_b64"], snapshot)
                metadata = fields(decode_json(raw[len(b"SYNTHETIC:"):]), ["records"])
                self.source_records[source["source_id"]] = index_records(
                    metadata["records"], "record_id", SOURCE_RECORD_FIELDS)
                for record in self.source_records[source["source_id"]].values():
                    if record["kind"] not in ("candidate", "corroboration"):
                        raise AuditError("invalid synthetic source record kind")
                    sha_id(record["url_sha256"])
                    sha_id(record["evidence_sha256"])
                    utc(record["observed_at"])
            except Reject as exc:
                raise AuditError("synthetic source snapshot digest failed") from exc
            previous = snapshot_families.setdefault(snapshot, source["family"])
            if previous != source["family"]:
                raise AuditError("identical snapshot cannot claim independent families")
        self.candidates = index_records(bundle.json("candidates.json"), "candidate_id", CANDIDATE_FIELDS)
        self.chains = index_records(bundle.json("captures.json"), "chain_id", CHAIN_FIELDS)
        self.corroborations = index_records(bundle.json("corroborations.json"), "corroboration_id", CORROBORATION_FIELDS)
        self.reviews = index_records(bundle.json("reviews.json"), "candidate_id", REVIEW_FIELDS)
        if not self.reviews.keys() <= self.candidates.keys():
            raise AuditError("review refers to unknown candidate")
        all_capture_ids = set()
        source_records = set()
        corroboration_records = set()
        for cand in self.candidates.values():
            assert_synthetic_url_scope(cand["url"])
            key = (identifier(cand["source_id"]), identifier(cand["record_id"]))
            if key in source_records:
                raise AuditError("duplicate source record namespace")
            source_records.add(key)
            identifier(cand["capture_chain_id"])
            identifier(cand["corroboration_id"])
        for chain in self.chains.values():
            identifier(chain["source_id"])
            identifier(chain["record_id"])
            if not isinstance(chain["hops"], list):
                raise AuditError("invalid archive chain schema")
            for hop in chain["hops"]:
                fields(hop, HOP_FIELDS)
                assert_synthetic_url_scope(hop["url"])
                if hop["location"] is not None:
                    assert_synthetic_url_scope(hop["location"])
                synthetic_payload(hop["payload_b64"])
                capture_id = identifier(hop["capture_id"])
                if capture_id in all_capture_ids:
                    raise AuditError("duplicate capture identifier")
                all_capture_ids.add(capture_id)
        for ref in self.corroborations.values():
            assert_synthetic_url_scope(ref["subject_url"])
            synthetic_payload(ref["payload_b64"])
            key = (identifier(ref["source_id"]), identifier(ref["record_id"]))
            if key in corroboration_records:
                raise AuditError("duplicate corroboration source record")
            corroboration_records.add(key)
        for review in self.reviews.values():
            if not isinstance(review["events"], list):
                raise AuditError("invalid review event list")
            for event in review["events"]:
                fields(event, EVENT_FIELDS, "invalid or unblinded review event schema")
        dates = policy["sampling"]
        self.start = utc(dates["observation_start_utc_inclusive"])
        self.end = utc(dates["observation_end_utc_exclusive"])

    def source_record_matches(self, source_id, record_id, kind, url_digest, observed_at):
        record = self.source_records.get(source_id, {}).get(record_id)
        return bool(record and record["kind"] == kind and record["url_sha256"] == url_digest
                    and record["observed_at"] == observed_at)

    def source_record_evidence_matches(self, source_id, record_id, evidence):
        record = self.source_records.get(source_id, {}).get(record_id)
        return bool(record and record["evidence_sha256"] == evidence_record_digest(evidence))

    def known_family(self, candidate):
        # Registry source IDs were validated, even when the row later fails.
        source = self.sources.get(candidate["source_id"])
        return source["family"] if source else None

    def metadata(self, candidate, original):
        source = self.sources.get(candidate["source_id"])
        reasons = []
        if not source or candidate["source_snapshot_sha256"] != source["snapshot_sha256"]:
            reasons.append("missing_source_or_capture")
        if candidate["url_sha256"] != original.raw_digest:
            reasons.append("date_or_url_mismatch")
        if candidate["privacy_ok"] is not True:
            reasons.append("sensitive_or_unauthorized")
        observed = None
        try:
            observed = utc(candidate["observed_at"])
            if not self.start <= observed < self.end:
                reasons.append("out_of_window")
        except Reject as exc:
            reasons.append(exc.reason)
        if source and not self.source_record_matches(source["source_id"], candidate["record_id"], "candidate",
                                                     original.raw_digest, candidate["observed_at"]):
            reasons.append("date_or_url_mismatch")
        if candidate["category"] not in self.policy["sampling"]["site_categories"] or not nonempty(candidate["geography"]):
            reasons.append("missing_required_field")
        chain = self.chains.get(candidate["capture_chain_id"])
        if not chain or chain["source_id"] != candidate["source_id"] or chain["record_id"] != candidate["record_id"]:
            reasons.append("missing_source_or_capture")
        if reasons:
            raise Reject(reasons[0], observed_reasons=reasons[1:])
        return source, observed, chain

    def _verify_capture(self, candidate, source, observed, chain):
        last_time = None
        for hop in chain["hops"]:
            captured = utc(hop["captured_at"])
            if (not self.start <= captured < self.end or captured.date() != observed.date()
                    or (last_time is not None and captured < last_time)):
                raise Reject("date_or_url_mismatch")
            last_time = captured
            verified_payload(hop["payload_b64"], hop["payload_sha256"])
        final = chain["hops"][-1]
        if final["mime"] not in {"text/html", "text/plain", "application/xhtml+xml"}:
            raise Reject("missing_or_insufficient_page_evidence")
        if not self.source_record_evidence_matches(source["source_id"], candidate["record_id"], chain):
            raise Reject("missing_or_insufficient_page_evidence")
        return final["payload_sha256"], last_time

    def _verify_corroboration(self, candidate, source, observed, chain, identities, psl):
        final = chain["hops"][-1]
        corroboration = self.corroborations.get(candidate["corroboration_id"])
        corroboration_source = self.sources.get(corroboration["source_id"]) if corroboration else None
        if (not corroboration or not corroboration_source
                or corroboration_source["family"] == source["family"]
                or not nonempty(corroboration["purpose"])):
            raise Reject("missing_independent_corroboration")
        corroboration_date = utc(corroboration["observed_at"])
        if (corroboration_date.date() != observed.date()
                or not self.start <= corroboration_date < self.end):
            raise Reject("missing_independent_corroboration")
        try:
            subject = identify(corroboration["subject_url"], psl)
        except Reject as exc:
            raise Reject("missing_independent_corroboration") from exc
        if (not self.source_record_matches(corroboration_source["source_id"], corroboration["record_id"],
                "corroboration", subject.raw_digest, corroboration["observed_at"])):
            raise Reject("missing_independent_corroboration")
        if subject.keys != identities[-1].keys:
            raise Reject("missing_independent_corroboration")
        try:
            verified_payload(corroboration["payload_b64"], corroboration["payload_sha256"])
        except Reject as exc:
            raise Reject("missing_independent_corroboration") from exc
        if not self.source_record_evidence_matches(corroboration_source["source_id"],
                                                   corroboration["record_id"], corroboration):
            raise Reject("missing_independent_corroboration")
        if corroboration["payload_sha256"] == final["payload_sha256"]:
            raise Reject("missing_independent_corroboration")
        return corroboration["payload_sha256"], corroboration_date

    def verify_evidence(self, candidate, source, observed, chain, identities, psl):
        # Independently check both evidence paths; keep the first fatal reason
        # in pipeline order and record every reason actually observed.
        reasons = []
        try:
            page_sha, capture_time = self._verify_capture(candidate, source, observed, chain)
        except Reject as exc:
            reasons.extend(exc.observed_reasons)
        try:
            corroboration_sha, corroboration_time = self._verify_corroboration(
                candidate, source, observed, chain, identities, psl)
        except Reject as exc:
            reasons.extend(exc.observed_reasons)
        if reasons:
            raise Reject(reasons[0], observed_reasons=reasons[1:])
        return page_sha, corroboration_sha, max(observed, capture_time, corroboration_time)

    def verify_reviews(self, candidate_id, page_sha, corroboration_sha, latest_evidence_time):
        review = self.reviews.get(candidate_id)
        if not review:
            raise Reject("review_not_agreed")
        events = review["events"]
        initial, adjudicators, reviewer_ids = [], [], set()
        for event in events:
            reviewer = identifier(event["reviewer_id"])
            if (reviewer in reviewer_ids or event["role"] not in {"initial", "adjudicator"}
                    or event["decision"] not in self.policy["evidence"]["allowed_decisions"]
                    or not nonempty(event["reason"]) or type(event["unresolved_conflict"]) is not bool):
                raise Reject("review_not_agreed")
            reviewer_ids.add(reviewer)
            if (event["page_sha256"] != page_sha or event["corroboration_sha256"] != corroboration_sha
                    or utc(event["reviewed_at"]) < latest_evidence_time):
                raise Reject("review_not_agreed")
            if event["unresolved_conflict"]:
                raise Reject("conflicting_label")
            if event["role"] == "initial":
                if event["resolution"] is not None:
                    raise Reject("review_not_agreed")
                initial.append(event)
            else:
                adjudicators.append(event)
        if len(initial) != 2:
            raise Reject("review_not_agreed")
        decisions = [event["decision"] for event in initial]
        if decisions == ["VERIFIED_BENIGN", "VERIFIED_BENIGN"]:
            if adjudicators:
                raise Reject("review_not_agreed")
        elif decisions[0] != decisions[1] and len(adjudicators) == 1:
            adjudicator = adjudicators[0]
            if ("VERIFIED_BENIGN" not in decisions or adjudicator["decision"] != "VERIFIED_BENIGN"
                    or not nonempty(adjudicator["resolution"])
                    or utc(adjudicator["reviewed_at"]) < max(utc(e["reviewed_at"]) for e in initial)):
                raise Reject("conflicting_label" if "CONFLICTING" in decisions else "review_not_agreed")
        else:
            raise Reject("conflicting_label" if "CONFLICTING" in decisions else "review_not_agreed")
        return len(initial), len(adjudicators)
