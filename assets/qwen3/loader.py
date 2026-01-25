"""Local-only loader for Qwen3-TTS model (no HuggingFace calls)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class LocalQwen3TTSLoader:
    """Load Qwen3-TTS model from local filesystem (completely offline)."""

    def __init__(self, local_weights_path: Path | str) -> None:
        self.weights_path = Path(local_weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(
                "Model weights not found at "
                f"{self.weights_path}. Download with: python scripts/setup_qwen3.py"
            )

    def load_config(self) -> Any:
        """Load model configuration from local JSON."""
        config_file = self.weights_path / "config.json"
        if not config_file.exists():
            raise FileNotFoundError(f"config.json not found at {config_file}")

        with config_file.open("r", encoding="utf-8") as handle:
            config_dict = json.load(handle)

        from .configuration import Qwen3TTSConfig

        return Qwen3TTSConfig(**config_dict)

    def load_model(self, device: str = "cpu") -> Any:
        """Load model from local weights."""
        from .modeling import Qwen3TTSForConditionalGeneration

        model = Qwen3TTSForConditionalGeneration.from_pretrained(
            str(self.weights_path),
            local_files_only=True,
        )
        model = model.to(device)
        return model

    def load_tokenizer(self) -> Any:
        """Load tokenizer from local files."""
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(
            str(self.weights_path),
            local_files_only=True,
            trust_remote_code=False,
            fix_mistral_regex=True,
        )

    def load_processor(self) -> Any:
        """Load processor from local config and tokenizer."""
        from .processing import Qwen3TTSProcessor

        tokenizer = self.load_tokenizer()
        return Qwen3TTSProcessor(tokenizer=tokenizer)
