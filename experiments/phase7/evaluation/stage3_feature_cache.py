"""Provenance-checked, optional Parquet cache for Stage 3 URL features."""
import hashlib
import io
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


logger = logging.getLogger(__name__)
CACHE_VERSION = 1


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_or_build_features(
    cache_path: Path, *, source_id, urls, extractor_sha, feature_names, extract
):
    """Reuse a cache only for identical ordered inputs and extractor source."""
    urls = list(urls)
    columns = list(feature_names)
    expected = {
        "cache_version": CACHE_VERSION,
        "source_id": source_id,
        "ordered_urls_sha256": _sha256(
            json.dumps(urls, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        ),
        "extractor_sha256": extractor_sha,
        "columns": columns,
        "row_count": len(urls),
    }
    manifest_path = cache_path.with_suffix(cache_path.suffix + ".json")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or any(
            manifest.get(key) != value for key, value in expected.items()
        ):
            raise ValueError("cache provenance mismatch")
        payload = cache_path.read_bytes()
        if manifest.get("parquet_sha256") != _sha256(payload):
            raise ValueError("cache payload digest mismatch")
        frame = pd.read_parquet(io.BytesIO(payload))
        if list(frame.columns) != columns or len(frame) != len(urls):
            raise ValueError("cache shape mismatch")
        return frame.reset_index(drop=True)
    except FileNotFoundError:
        pass
    except Exception as exc:
        # A cache must never prevent the benchmark from running.
        logger.warning("Ignoring unusable feature cache %s (%s)", cache_path.name, type(exc).__name__)

    frame = pd.DataFrame([extract(url) for url in urls], columns=columns)
    try:
        # Stage both files in the same filesystem. A crash or interleaved write
        # can cause a cache miss, but cannot make mismatched bytes pass the digest.
        with TemporaryDirectory(prefix=".stage3-cache-", dir=cache_path.parent) as temp:
            staged_data = Path(temp) / cache_path.name
            staged_manifest = Path(temp) / manifest_path.name
            frame.to_parquet(staged_data, index=False)
            payload_hash = _sha256(staged_data.read_bytes())
            staged_manifest.write_text(
                json.dumps({**expected, "parquet_sha256": payload_hash}, sort_keys=True),
                encoding="utf-8",
            )
            os.replace(staged_data, cache_path)
            os.replace(staged_manifest, manifest_path)
    except Exception as exc:
        logger.warning("Could not save feature cache %s (%s)", cache_path.name, type(exc).__name__)
    return frame
