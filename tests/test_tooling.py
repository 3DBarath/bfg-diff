#!/usr/bin/env python3
"""Unit tests for tools/hf_sync.py and tools/eval_external.py."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import eval_external, hf_sync  # noqa: E402


class TestHfSync(unittest.TestCase):
    def test_upload_missing_token_returns_false(self) -> None:
        with tempfile.NamedTemporaryFile() as tmp:
            with patch.dict(os.environ, {}, clear=True):
                ok = hf_sync.upload_artifact(tmp.name, "org/repo", "ckpt.pt", token=None)
                self.assertFalse(ok)

    def test_upload_missing_file_returns_false(self) -> None:
        ok = hf_sync.upload_artifact("/nonexistent/path/ckpt.pt", "org/repo", "ckpt.pt", token="hf_test")
        self.assertFalse(ok)

    def test_upload_success(self) -> None:
        with tempfile.NamedTemporaryFile() as tmp:
            mock_api = MagicMock()
            with patch.object(hf_sync, "HfApi", return_value=mock_api) as api_cls:
                ok = hf_sync.upload_artifact(tmp.name, "org/repo", "ckpt.pt", token="hf_test")
                self.assertTrue(ok)
                api_cls.assert_called_once_with(token="hf_test")
                mock_api.create_repo.assert_called_once()
                mock_api.upload_file.assert_called_once()

    def test_upload_exception_returns_false(self) -> None:
        with tempfile.NamedTemporaryFile() as tmp:
            mock_api = MagicMock()
            mock_api.upload_file.side_effect = RuntimeError("network down")
            with patch.object(hf_sync, "HfApi", return_value=mock_api):
                ok = hf_sync.upload_artifact(tmp.name, "org/repo", "ckpt.pt", token="hf_test")
                self.assertFalse(ok)

    def test_download_missing_token_returns_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.dict(os.environ, {}, clear=True):
                ok = hf_sync.download_artifact("org/repo", "ckpt.pt", tmpdir, token=None)
                self.assertFalse(ok)

    def test_download_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_api = MagicMock()
            with patch.object(hf_sync, "HfApi", return_value=mock_api) as api_cls:
                ok = hf_sync.download_artifact("org/repo", "ckpt.pt", tmpdir, token="hf_test")
                self.assertTrue(ok)
                api_cls.assert_called_once_with(token="hf_test")
                mock_api.hf_hub_download.assert_called_once_with(
                    repo_id="org/repo",
                    filename="ckpt.pt",
                    local_dir=tmpdir,
                    repo_type="model",
                )

    def test_download_exception_returns_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_api = MagicMock()
            mock_api.hf_hub_download.side_effect = RuntimeError("timeout")
            with patch.object(hf_sync, "HfApi", return_value=mock_api):
                ok = hf_sync.download_artifact("org/repo", "ckpt.pt", tmpdir, token="hf_test")
                self.assertFalse(ok)


class _FakeDataset:
    def __init__(self, rows):
        self._rows = rows

    def __len__(self):
        return len(self._rows)

    def select(self, indices):
        return [self._rows[i] for i in indices]


class TestEvalExternal(unittest.TestCase):
    def test_mtbench_extracts_turn1_from_list(self) -> None:
        fake_ds = _FakeDataset([
            {"turns": ["Turn 1 A", "Turn 2 A"]},
            {"prompt": ["Turn 1 B", "Turn 2 B"]},
        ])
        fake_datasets_mod = MagicMock(load_dataset=MagicMock(return_value=fake_ds))
        with patch.dict(sys.modules, {"datasets": fake_datasets_mod}):
            prompts = eval_external.load_suite_prompts("mtbench", 2)
        self.assertEqual(prompts, ["Turn 1 A", "Turn 1 B"])

    def test_mtbench_fallback_to_alpaca_eval(self) -> None:
        alpaca_ds = _FakeDataset([{"instruction": "Fallback prompt 1"}])

        def _fake_load(name, *args, **kwargs):
            if name == "HuggingFaceH4/mt_bench_prompts":
                raise RuntimeError("offline")
            return alpaca_ds

        fake_datasets_mod = MagicMock(load_dataset=MagicMock(side_effect=_fake_load))
        with patch.dict(sys.modules, {"datasets": fake_datasets_mod}):
            prompts = eval_external.load_suite_prompts("mtbench", 1)
        self.assertEqual(prompts, ["Fallback prompt 1"])

    def test_percentile_and_summary_metrics(self) -> None:
        self.assertEqual(eval_external.percentile([], 50), 0.0)
        self.assertEqual(eval_external.percentile([10.0, 20.0, 30.0, 40.0], 50), 30.0)
        self.assertEqual(eval_external.percentile([10.0, 20.0, 30.0, 40.0], 99), 40.0)


if __name__ == "__main__":
    unittest.main()
