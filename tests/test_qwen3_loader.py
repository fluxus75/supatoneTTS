"""Tests for local Qwen3 loader."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType
from typing import Any

from assets.qwen3.loader import LocalQwen3TTSLoader


def _write_config(target: Path) -> None:
    (target / "config.json").write_text(
        json.dumps({"model_type": "qwen3_tts"}), encoding="utf-8"
    )


def test_load_config_reads_model_type(tmp_path: Path) -> None:
    """Local loader reads config.json into Qwen3TTSConfig."""
    _write_config(tmp_path)

    loader = LocalQwen3TTSLoader(tmp_path)
    config = loader.load_config()

    assert config.model_type == "qwen3_tts"


def test_load_model_uses_local_pretrained(tmp_path: Path, monkeypatch: Any) -> None:
    """Local loader uses local-only pretrained loading."""
    _write_config(tmp_path)

    dummy_module = ModuleType("assets.qwen3.modeling")

    class DummyModel:
        def __init__(self, path: str, local_files_only: bool) -> None:
            self.path = path
            self.local_files_only = local_files_only
            self.device: str | None = None

        @classmethod
        def from_pretrained(cls, path: str, local_files_only: bool = False) -> "DummyModel":
            return cls(path, local_files_only)

        def to(self, device: str) -> "DummyModel":
            self.device = device
            return self

    dummy_module.Qwen3TTSForConditionalGeneration = DummyModel
    monkeypatch.setitem(
        __import__("sys").modules,
        "assets.qwen3.modeling",
        dummy_module,
    )

    loader = LocalQwen3TTSLoader(tmp_path)
    model = loader.load_model(device="cpu")

    assert isinstance(model, DummyModel)
    assert model.device == "cpu"
    assert model.local_files_only is True
