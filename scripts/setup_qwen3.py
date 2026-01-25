#!/usr/bin/env python3
"""Setup Qwen3-TTS weights for offline loading."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
WEIGHTS_DIR = Path("assets/qwen3_weights/12hz-base")


def main() -> int:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=MODEL_ID,
        repo_type="model",
        local_dir=str(WEIGHTS_DIR),
        cache_dir=".hf_cache",
    )

    print(f"Qwen3 weights ready at {WEIGHTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
