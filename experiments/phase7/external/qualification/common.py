"""Frozen policy, deterministic serialization, and fail-closed local fixture I/O."""
from __future__ import annotations

import base64
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
REPORTS = ROOT / "experiments/phase7/reports"
PREFIX = "m6_issue42_dataset_qualification_contract_v1"
POLICY_SHA256 = "c8a68d2f17514d9b1544bc48dc818413d57a34aa7d326a89a91aa0d50cb965aa"
DOCUMENT_SHA256 = "e639557a36d413044b574b1973defb5d7c70bdf2193396ff78e94072df3cb300"
MODE = "SYNTHETIC_ONLY"
SCHEMA = "issue42-synthetic-v2"
AUDIT_SCHEMA = "issue42-synthetic-audit-v2"
INPUT_NAMES = (
    "sources.json", "candidates.json", "captures.json", "corroborations.json",
    "reviews.json", "historical.json", "holdout.json", "psl.dat",
)
MAX_INPUT_BYTES = 32 * 1024 * 1024
MAX_PAYLOAD_BYTES = 1024 * 1024


class AuditError(ValueError):
    """Integrity/schema/activation error; do not publish any output."""


class NonSyntheticInput(AuditError):
    """Synthetic boundary violation, never ignore as a row rejection."""


class Reject(ValueError):
    """Controlled, non-sensitive row rejection code."""
    def __init__(self, reason: str, *, observed_reasons=()):
        super().__init__(reason)
        self.reason = reason
        self.observed_reasons = list(dict.fromkeys((reason, *observed_reasons)))


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(value: object) -> bytes:
    # UTF-8, LF, deterministic field order; do not admit NaN/Infinity.
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def decode_json(data: bytes):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise AuditError("duplicate JSON key")
            result[k] = v
        return result

    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=pairs,
                          parse_constant=lambda _: (_ for _ in ()).throw(AuditError("non-finite JSON value")))
    except (ValueError, UnicodeError) as exc:
        raise AuditError("invalid JSON input") from exc


def fields(value, expected, reason="invalid fixture schema"):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise AuditError(reason)
    return value


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}", value):
        raise AuditError("invalid canonical identifier")
    return value


def sha_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise AuditError("invalid SHA-256 field")
    return value


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def index_records(records, key, schema):
    if not isinstance(records, list):
        raise AuditError("expected record list")
    output = {}
    for row in records:
        fields(row, schema)
        record_id = identifier(row[key])
        if record_id in output:
            raise AuditError("duplicate record identifier")
        output[record_id] = row
    return output


def utc(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z", value):
        raise Reject("date_or_url_mismatch")
    try:
        date = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as exc:
        raise Reject("date_or_url_mismatch") from exc
    if date.tzinfo != timezone.utc:
        raise Reject("date_or_url_mismatch")
    return date


def synthetic_payload(encoded):
    """Enforce synthetic scope for every supplied payload, including unused records.

    Empty bytes represent missing evidence and are excluded by verified_payload;
    malformed or nonempty unmarked input cannot establish synthetic scope.
    """
    if not isinstance(encoded, str) or len(encoded) > 2 * MAX_PAYLOAD_BYTES:
        raise NonSyntheticInput("invalid synthetic payload encoding or size")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise NonSyntheticInput("invalid synthetic payload encoding") from exc
    if len(raw) > MAX_PAYLOAD_BYTES or base64.b64encode(raw).decode("ascii") != encoded:
        raise NonSyntheticInput("invalid synthetic payload encoding or size")
    if raw and not raw.startswith(b"SYNTHETIC:"):
        raise NonSyntheticInput("payload must be explicitly marked synthetic")
    return raw


def verified_payload(encoded, expected):
    """Check the inert bytes and hash; never parse/render/fetch page content."""
    raw = synthetic_payload(encoded)
    if not raw or digest(raw) != expected or not raw[len(b"SYNTHETIC:"):].strip():
        raise Reject("missing_or_insufficient_page_evidence")
    return raw


def load_policy():
    json_path, md_path = REPORTS / f"{PREFIX}.json", REPORTS / f"{PREFIX}.md"
    raw, md = json_path.read_bytes(), md_path.read_bytes()
    if digest(raw) != POLICY_SHA256 or digest(md) != DOCUMENT_SHA256:
        raise AuditError("frozen v1 specification digest mismatch")
    policy = decode_json(raw)
    if policy["activation"]["status"] != "BLOCKED_UNVERIFIED_PREREQUISITES":
        raise AuditError("synthetic implementation must not activate real qualification")
    return policy


def _read_local(root, name):
    p = root / name
    if p.is_symlink() or not p.is_file() or p.resolve().parent != root:
        raise AuditError("missing, linked or invalid fixture input")
    if p.stat().st_size > MAX_INPUT_BYTES:
        raise AuditError("fixture exceeds size limit")
    with p.open("rb") as stream:
        raw = stream.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise AuditError("fixture exceeds size limit")
    return raw


class FixtureInputs:
    """Hash-lock all eight synthetic input files and the fixture manifest."""
    def __init__(self, directory):
        path = Path(directory)
        if path.is_symlink() or not path.is_dir():
            raise AuditError("fixture directory required; symlinks forbidden")
        self.root = path.resolve()
        self.manifest_raw = _read_local(self.root, "manifest.json")
        manifest = fields(decode_json(self.manifest_raw), ["schema", "mode", "contract_sha256", "files"])
        if manifest["schema"] != SCHEMA or manifest["mode"] != MODE:
            raise NonSyntheticInput("real-data mode is not implemented")
        if manifest["contract_sha256"] != POLICY_SHA256:
            raise AuditError("fixture refers to different contract")
        self.hashes = fields(manifest["files"], INPUT_NAMES)
        self.raw = {}
        for name in INPUT_NAMES:
            buf = _read_local(self.root, name)
            if digest(buf) != sha_id(self.hashes[name]):
                raise AuditError("fixture input hash mismatch")
            self.raw[name] = buf

    def json(self, name):
        return decode_json(self.raw[name])

    def recheck(self):
        if _read_local(self.root, "manifest.json") != self.manifest_raw:
            raise AuditError("fixture manifest changed during audit")
        for name, expected in self.hashes.items():
            if digest(_read_local(self.root, name)) != expected:
                raise AuditError("fixture input changed during audit")
        load_policy()
