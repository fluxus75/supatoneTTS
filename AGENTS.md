# Project Instructions for Codex

## Quick Context (Must Read)
- .shared/PROJECT_CONTEXT.md
- .shared/ARCHITECTURE_DECISIONS.md
- .shared/CODING_RULES.md
- docs/CODEMAPS/

## Project Overview
**supatoneTTS** - Python FastAPI 기반 TTS(Text-to-Speech) API 서비스
- ONNX Runtime을 사용한 로컬 TTS 합성
- 다국어 지원 (ko, en, es, pt, fr)
- 6개 음성 스타일 (M1-M3, F1-F3)
- 동기/비동기 합성 지원

## Build & Test Commands

```bash
# Install all dependencies
uv sync

# Install with dev dependencies
uv sync --all-extras

# Install with Qwen3 GPU model support
uv sync --extra qwen3 --extra dev

# Run server
python run.py

# Run server with reload (dev mode)
python run.py --reload

# Run tests
uv run pytest

# Run specific test
uv run pytest tests/test_api.py -v

# Lint check
uv run ruff check src/
```

## Definition of Done (DOD)
A task is DONE when:
1. `ruff check src/` passes (no errors)
2. `pytest` passes (all tests green)
3. Changes are shown with `/diff`
4. Self-review is completed with `/review`
5. Scope is limited to the requested change
6. New functionality has corresponding tests

## Guardrails (Forbidden)
- Never commit secrets, API keys, credentials
- Never modify unrelated files (no scope creep)
- Never skip tests for business logic changes
- Keep files focused (prefer <300 LOC per file)
- Avoid generic `except:` - use specific exceptions
- Never use mutable default arguments

## Python Coding Standards
```python
# Type hints required
def synthesize(text: str, voice: str = "F1") -> bytes:
    ...

# Pydantic for validation
class SynthesizeRequest(BaseModel):
    text: str = Field(..., max_length=5000)
    voice: str = Field(default="F1")

# Async/await for I/O
async def process_request(request: SynthesizeRequest) -> Response:
    ...
```

## Project Structure
```
src/
├── api/           # FastAPI endpoints
├── model/         # ONNX model management
├── tts/           # TTS synthesis engine
├── services/      # Background services
└── utils/         # Utility modules
tests/             # Pytest test suite
spec_doc/          # Planning documents
docs/CODEMAPS/     # Architecture documentation
```

## How to Work (Session Routine)
1. Pin key files with `/mention <path>`
2. Implement in small steps
3. Use `/diff` frequently
4. Run `pytest` and `ruff check src/`
5. Finish with `/review`
6. If context gets large, run `/compact`

## Available CLI Slash Commands (reference)
- /mention, /diff, /review, /compact, /init, /mcp, /new, /resume, /fork

## Architecture Decisions
아키텍처 관련 결정은 Claude Code (Architecture Authority)에 위임:
- 새로운 의존성 추가
- API 스키마 변경
- 모델 로딩 전략 변경
- 에러 처리 패턴 변경
