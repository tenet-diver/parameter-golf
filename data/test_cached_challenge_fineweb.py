"""Offline checks for the FineWeb cache layout."""

import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class CacheLayoutTest(unittest.TestCase):
    def test_export_root_is_remote_only(self):
        downloader = Path(__file__).resolve().with_name("cached_challenge_fineweb.py")
        hub = SimpleNamespace(hf_hub_download=None)
        for prefix in ("datasets", "runs/april", "runs/april/", ""):
            with self.subTest(prefix=prefix), patch.dict(sys.modules, huggingface_hub=hub):
                with patch.dict(os.environ, MATCHED_FINEWEB_REMOTE_ROOT_PREFIX=prefix):
                    cache = runpy.run_path(str(downloader))

                self.assertEqual(cache["manifest_path"](), downloader.parent / "manifest.json")
                for path in (
                    "datasets/fineweb10B_sp1024/fineweb_train_000000.bin",
                    "tokenizers/sp1024.model",
                    "docs_selected.jsonl",
                ):
                    remote = str(Path(prefix) / path)
                    self.assertEqual(cache["local_path_for_remote"](remote), downloader.parent / path)
