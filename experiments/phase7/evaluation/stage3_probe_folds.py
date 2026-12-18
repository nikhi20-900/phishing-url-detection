"""Deterministic, model-free evidence for the M6.5 diagnostic fold partition."""

import hashlib
import json

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def digest_json(value):
    """SHA-256 of compact ASCII JSON (ordered lists, no trailing newline)."""
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def build_probe_folds(labels, groups, *, n_splits=5, random_state=42, min_class_count=1):
    """Return checked splits and reproducible per-fold evidence before any fit.

    Groups must be resolved registered domains in the same row order as labels.
    No reliance on Python assertions (which can be disabled with -O).
    """
    y = np.asarray(labels)
    domains = np.asarray(groups)
    if y.ndim != 1 or domains.ndim != 1 or len(y) != len(domains):
        raise ValueError("Labels and groups must be aligned one-dimensional arrays")
    if set(y.tolist()) != {0, 1}:
        raise ValueError("Expected both labels 0 (phishing) and 1 (legitimate)")
    if any(not isinstance(d, str) or not d.strip() for d in domains):
        raise ValueError("Missing registered domain")
    if min_class_count < 1:
        raise ValueError("min_class_count must be positive")

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(splitter.split(np.zeros((len(y), 1)), y, domains))
    coverage = np.zeros(len(y), dtype=int)
    seen_domains = set()
    evidence = []
    all_indices = set(range(len(y)))
    for fold_index, (train, val) in enumerate(splits):
        t_indices, v_indices = set(train.tolist()), set(val.tolist())
        if (len(t_indices) != len(train) or len(v_indices) != len(val)
                or t_indices & v_indices or t_indices | v_indices != all_indices):
            raise ValueError(f"Invalid row partition in fold {fold_index}")
        train_domains, val_domains = set(domains[train]), set(domains[val])
        overlap = train_domains & val_domains
        if overlap or seen_domains & val_domains:
            raise ValueError(f"Domain leakage in fold {fold_index}")
        seen_domains.update(val_domains)
        coverage[val] += 1

        train_legit = int(np.sum(y[train] == 1))
        train_phish = int(np.sum(y[train] == 0))
        val_legit = int(np.sum(y[val] == 1))
        val_phish = int(np.sum(y[val] == 0))
        if min(train_legit, train_phish, val_legit, val_phish) < min_class_count:
            raise ValueError(f"Insufficient class samples in fold {fold_index}")

        evidence.append({
            "fold_index": fold_index,
            "train_samples": len(train),
            "val_samples": len(val),
            "train_legitimate_count": train_legit,
            "train_phishing_count": train_phish,
            "val_legitimate_count": val_legit,
            "val_phishing_count": val_phish,
            "train_domain_groups_count": len(train_domains),
            "val_domain_groups_count": len(val_domains),
            "domain_leakage": len(overlap),
            "train_row_indices_sha256": digest_json(sorted(t_indices)),
            "val_row_indices_sha256": digest_json(sorted(v_indices)),
            "train_domains_sha256": digest_json(sorted(train_domains)),
            "val_domains_sha256": digest_json(sorted(val_domains)),
        })

    if len(splits) != n_splits or not np.all(coverage == 1) or seen_domains != set(domains):
        raise ValueError("Incomplete or repeated out-of-fold coverage")
    return splits, evidence
