"""Stage 3 cache provenance tests with in-memory stand-ins for optional Parquet I/O."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from experiments.phase7.evaluation.stage3_feature_cache import load_or_build_features


class TestFeatureCache(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "features.parquet"
        self.extract = Mock(side_effect=lambda url: {"size": len(url)})
        self.urls = ["https://one.example/", "https://two.example/docs"]

    def load(self, **overrides):
        args = {
            "source_id": "internal_test",
            "urls": self.urls,
            "extractor_sha": "extractor-v1",
            "feature_names": ["size"],
            "extract": self.extract,
        }
        return load_or_build_features(self.path, **{**args, **overrides})

    def fake_parquet(self):
        def write(frame, path, *, index):
            self.assertFalse(index)
            Path(path).write_text(frame.to_json(orient="split"), encoding="utf-8")

        for target, replacement in (
            (patch.object(pd.DataFrame, "to_parquet", new=write), "write"),
            (patch.object(pd, "read_parquet", side_effect=lambda stream: pd.read_json(stream, orient="split")), "read"),
        ):
            mocked = target.start()
            self.addCleanup(target.stop)
            if replacement == "read":
                self.reader = mocked

    def test_matching_provenance_reuses_cache(self):
        self.fake_parquet()
        first = self.load()
        self.extract.reset_mock()
        pd.testing.assert_frame_equal(first, self.load())
        self.extract.assert_not_called()
        self.reader.assert_called_once()

    def test_changed_inputs_rebuild_instead_of_reading_stale_cache(self):
        self.fake_parquet()
        for override in (
            {"source_id": "other"},
            {"urls": list(reversed(self.urls))},
            {"urls": [self.urls[0], "https://other.example/"]},
            {"extractor_sha": "extractor-v2"},
        ):
            with self.subTest(override=override):
                self.load()
                self.extract.reset_mock()
                self.reader.reset_mock()
                frame = self.load(**override)
                self.reader.assert_not_called()
                inputs = override.get("urls", self.urls)
                self.assertEqual(frame["size"].tolist(), list(map(len, inputs)))
                self.assertEqual(self.extract.call_count, len(inputs))

    def test_wrong_payload_or_legacy_cache_rebuilds(self):
        self.fake_parquet()
        manifest = self.path.with_suffix(".parquet.json")
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                self.load()
                self.path.write_bytes(b"not the original payload")
                if legacy:
                    manifest.unlink()
                self.extract.reset_mock()
                self.reader.reset_mock()
                self.load()
                self.reader.assert_not_called()
                self.assertEqual(self.extract.call_count, 2)

    def test_failed_optional_write_still_returns_features(self):
        with patch.object(pd.DataFrame, "to_parquet", side_effect=ImportError("no engine")):
            self.assertEqual(self.load()["size"].tolist(), list(map(len, self.urls)))
        self.assertFalse(self.path.exists())

    @unittest.skipUnless(
        any(importlib.util.find_spec(engine) for engine in ("pyarrow", "fastparquet")),
        "No real Parquet engine installed",
    )
    def test_real_parquet_round_trip(self):
        first = self.load()
        self.assertEqual(self.path.read_bytes()[:4], b"PAR1")
        self.extract.reset_mock()
        pd.testing.assert_frame_equal(first, self.load())
        self.extract.assert_not_called()

        new_urls = list(reversed(self.urls))
        rebuilt = self.load(urls=new_urls)
        self.assertEqual(rebuilt["size"].tolist(), list(map(len, new_urls)))
        self.assertEqual(self.extract.call_count, len(new_urls))
        self.extract.reset_mock()
        self.load(urls=new_urls, extractor_sha="extractor-v2")
        self.assertEqual(self.extract.call_count, len(new_urls))
