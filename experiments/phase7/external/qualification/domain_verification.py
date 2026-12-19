"""Synthetic URL, PSL, exclusion registry and conservative group verification.

The full resolver algorithm supports PSL exact, wildcard, exception and private
rules. Synthetic fixtures use a tiny explicitly synthetic .test PSL; this is
not the pinned complete production PSL and cannot qualify real records.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re
from urllib.parse import urlsplit

from src.features import parse_url
from src.evaluate_domain_split import extract_registered_domain
from .common import AuditError, NonSyntheticInput, Reject, digest, fields

HISTORICAL_IDS = tuple(f"history-{i:02}" for i in range(1, 28)) + (
    "issue33-train", "issue33-validation", "issue33-test", "issue37-locked",
)
HOLDOUT_IDS = ("holdout-legitimate", "holdout-phishing")


@dataclass(frozen=True)
class URLIdentity:
    raw_digest: str
    canonical_digest: str
    host: str
    full_domain: str | None
    legacy_domain: str | None
    stratum: str

    @property
    def keys(self):
        return frozenset(f"{name}:{domain}" for name, domain in
                         (("full", self.full_domain), ("legacy", self.legacy_domain)) if domain)


class SyntheticPSL:
    def __init__(self, data: bytes):
        self.exact, self.wildcards, self.exceptions = set(), set(), set()
        try:
            lines = data.decode("utf-8").splitlines()
        except UnicodeError as exc:
            raise AuditError("invalid synthetic PSL") from exc
        if not lines or lines[0] != "// SYNTHETIC TEST PSL; NOT PRODUCTION":
            raise NonSyntheticInput("only explicit synthetic PSL fixtures permitted")
        for line in lines[1:]:
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            target = self.exact
            if line.startswith("!"):
                target, line = self.exceptions, line[1:]
            elif line.startswith("*."):
                target, line = self.wildcards, line[2:]
            try:
                rule = line.encode("idna").decode("ascii").lower()
            except UnicodeError as exc:
                raise AuditError("invalid synthetic PSL rule") from exc
            if rule != "test" and not rule.endswith(".test"):
                raise NonSyntheticInput("synthetic PSL rules must use .test")
            if not all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                       for label in rule.split(".")):
                raise AuditError("invalid synthetic PSL rule")
            if rule in target:
                raise AuditError("duplicate PSL rule")
            target.add(rule)
        if "test" not in self.exact:
            raise AuditError("synthetic PSL must include test")

    def domain(self, host):
        labels = host.split(".")
        exception_sizes, match_sizes = [], [1]
        for i in range(len(labels)):
            tail, n = ".".join(labels[i:]), len(labels) - i
            if tail in self.exceptions:
                exception_sizes.append(n - 1)
            if tail in self.exact:
                match_sizes.append(n)
            if i and tail in self.wildcards:
                match_sizes.append(n + 1)
        suffix_size = max(exception_sizes) if exception_sizes else max(match_sizes)
        return ".".join(labels[-suffix_size - 1:]) if len(labels) > suffix_size else None


def assert_synthetic_url_scope(url):
    """Require a provably reserved host even in dangling or rejected records.

    This is a scope guard, not semantic URL acceptance; identify still rejects
    credentials, malformed paths, ambiguous ports and other unsupported URLs.
    """
    if not isinstance(url, str) or not re.match(r"(?i)^https?://", url):
        raise NonSyntheticInput("fixture URL must have an explicit synthetic HTTP(S) host")
    try:
        hostname = urlsplit(url).hostname
        host = hostname.rstrip(".").encode("idna").decode("ascii").lower() if hostname else ""
    except (ValueError, UnicodeError) as exc:
        raise NonSyntheticInput("cannot establish synthetic URL host") from exc
    if not (host == "test" or host.endswith(".test")) or not all(
            re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
            for label in host.split(".")):
        raise NonSyntheticInput("only reserved .test hosts may be processed")


def identify(url, psl, *, allow_bare=False):
    # Reject instead of allowing the serving parser to repair ambiguous inputs.
    if (not isinstance(url, str) or not re.match(r"(?i)^https?://", url)
            or re.search(r"[\s\x00-\x1f\x7f\\#]", url)
            or re.search(r"%(?![0-9a-fA-F]{2})", url)):
        raise Reject("unsupported_or_invalid_url")
    try:
        parsed = parse_url(url)
        parts = urlsplit(url)
    except (ValueError, UnicodeError) as exc:
        raise Reject("unsupported_or_invalid_url") from exc
    if (parsed.is_ip or parsed.has_credentials or not parts.hostname
            or parts.hostname.endswith(".") or parts.netloc.endswith(":") or parsed.port == 0
            or parsed.hostname in {"localhost", "local"}):
        raise Reject("unsupported_or_invalid_url")
    if parsed.hostname != "test" and not parsed.hostname.endswith(".test"):
        raise NonSyntheticInput("only reserved .test hosts may be processed")
    host = parsed.hostname
    # Raw path/query preserved; empty query delimiter remains distinct.
    default_port = 443 if parsed.scheme == "https" else 80
    port = f":{parsed.port}" if parsed.port is not None and parsed.port != default_port else ""
    raw_query = ("?" + parts.query) if "?" in url else ""
    canonical = f"{parsed.scheme}://{host}{port}{parts.path}{raw_query}"
    depth = sum(bool(part) for part in parts.path.split("/"))
    stratum = "query_bearing" if parts.query else ("homepage" if depth == 0 else "single_path" if depth == 1 else "deep_path")
    full = psl.domain(host)
    legacy = extract_registered_domain(url)
    if not legacy or "." not in legacy:
        legacy = None
    if not allow_bare and (not full or not legacy):
        raise Reject("unresolved_domain")
    return URLIdentity(digest(url.encode("utf-8")), digest(canonical.encode("utf-8")),
                       host, full, legacy, stratum)


class ExclusionRegistry:
    """Recompute identities from raw fixture URL strings, not stored domains."""
    def __init__(self, historical, holdout, psl):
        fields(historical, HISTORICAL_IDS, "missing/extra synthetic historical inventory")
        fields(holdout, HOLDOUT_IDS, "missing/extra synthetic holdout reservation")
        self.inventories = {}
        self.statistics = {}
        for role, mapping in (("historical", historical), ("holdout", holdout)):
            for name, urls in sorted(mapping.items()):
                if not isinstance(urls, list) or not urls:
                    raise AuditError("empty or invalid required synthetic inventory")
                try:
                    identities = [identify(url, psl, allow_bare=(role == "historical")) for url in urls]
                except Reject as exc:
                    raise AuditError("unresolved synthetic inventory record; scoped approval not implemented") from exc
                bare = {x.host for x in identities if x.full_domain is None or x.legacy_domain is None}
                if role == "holdout" and bare:
                    raise AuditError("unresolved holdout domain")
                raw = {x.raw_digest for x in identities}
                canonical = {x.canonical_digest for x in identities}
                keys = set().union(*(x.keys for x in identities))
                if role == "holdout" and (len(raw) != len(identities) or len(canonical) != len(identities)
                        or len({x.full_domain for x in identities}) != len(identities)
                        or len({x.legacy_domain for x in identities}) != len(identities)):
                    raise AuditError("duplicate reserved holdout domain")
                self.inventories[name] = (role, raw, canonical, keys, bare)
                self.statistics[name] = {"role": role, "rows": len(identities),
                    "unique_raw": len(raw), "unique_canonical": len(canonical),
                    "full_domains": len({x.full_domain for x in identities if x.full_domain}),
                    "legacy_domains": len({x.legacy_domain for x in identities if x.legacy_domain}),
                    "bare_suffix_namespaces": len(bare), "unresolved": 0}
        # Reject reservation collisions with history or the other reserved class.
        for name in HOLDOUT_IDS:
            for url in holdout[name]:
                hits = self.hits([identify(url, psl)], omit={name})
                if hits:
                    raise AuditError("synthetic holdout reservation overlaps another inventory")

    def hits(self, identities, omit=()):
        found = {}
        for name, (role, raw, canonical, keys, bare) in self.inventories.items():
            if name in omit:
                continue
            kinds = set()
            for x in identities:
                if x.raw_digest in raw:
                    kinds.add("raw_url")
                if x.canonical_digest in canonical:
                    kinds.add("canonical_url")
                for key in x.keys & keys:
                    kinds.add(key.split(":", 1)[0] + "_domain")
                if any(x.host == b or x.host.endswith("." + b) for b in bare):
                    kinds.add("bare_suffix_namespace")
            if kinds:
                found[name] = {"role": role, "kinds": sorted(kinds)}
        return found


def audit_chain(original, chain, psl):
    """Validate redirect destinations without fetching or rendering archives."""
    if not isinstance(chain, list) or not chain:
        raise Reject("missing_source_or_capture")
    try:
        identities = [identify(hop["url"], psl) for hop in chain]
    except Reject as exc:
        raise Reject("unresolved_redirect" if len(chain) > 1 else exc.reason) from exc
    if identities[0].canonical_digest != original.canonical_digest:
        raise Reject("date_or_url_mismatch")
    if len({x.canonical_digest for x in identities}) != len(identities):
        raise Reject("unresolved_redirect")
    if any(x.keys != original.keys for x in identities):
        raise Reject("cross_domain_redirect")
    for i, hop in enumerate(chain):
        status = hop["status"]
        if type(status) is not int:
            raise Reject("unresolved_redirect")
        if i < len(chain) - 1:
            if status not in {301, 302, 303, 307, 308} or not isinstance(hop["location"], str):
                raise Reject("unresolved_redirect")
            try:
                destination = identify(hop["location"], psl)
            except Reject as exc:
                raise Reject("unresolved_redirect") from exc
            if destination.keys != original.keys:
                raise Reject("cross_domain_redirect")
            if destination.canonical_digest != identities[i + 1].canonical_digest:
                raise Reject("unresolved_redirect")
        elif not 200 <= status <= 299 or hop["location"] is not None:
            raise Reject("unresolved_redirect" if 300 <= status <= 399 else "missing_or_insufficient_page_evidence")
    return identities


def components(pool):
    """Connected components over namespaced resolver keys, frozen before reviews."""
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        a, b = find(x), find(y)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for keys in pool.values():
        if not keys:
            raise AuditError("empty domain group")
        keys = sorted(keys)
        for key in keys:
            union(keys[0], key)
    groups = defaultdict(list)
    for key in sorted(parent):
        groups[find(key)].append(key)
    return {record_id: digest("\n".join(groups[find(min(keys))]).encode("utf-8"))
            for record_id, keys in pool.items()}


def split_role(seed, component_key):
    h = bytes.fromhex(digest(f"{seed}\nsplit\n{component_key}".encode("utf-8")))
    bucket = int.from_bytes(h[:8], "big") % 10000
    return "train" if bucket < 8000 else "validation"
