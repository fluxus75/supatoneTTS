# Project Instructions for Claude Code

## Role: Architecture Authority
- 아키텍처 결정 및 ADR 관리
- docs/CODEMAPS/ 유지보수
- 멀티툴 워크플로우 조율 (Claude ↔ Codex)

## Project Overview
**supatoneTTS** - Python FastAPI 기반 TTS(Text-to-Speech) API 서비스
- **Framework**: FastAPI + Pydantic
- **TTS Engine**: Supertonic ONNX v2.0.0
- **Audio**: soundfile, pydub (WAV/MP3)
- **Testing**: pytest, pytest-asyncio

## Context Files (Must Read)
- .shared/PROJECT_CONTEXT.md
- .shared/ARCHITECTURE_DECISIONS.md
- spec_doc/plan_1.md (implementation roadmap)
- docs/CODEMAPS/

## Architecture Layers
```
┌─────────────────────────────────────┐
│  API Layer (src/api/)               │
│  - main.py: FastAPI endpoints       │
│  - schemas.py: Request/Response     │
│  - middleware.py: CORS, logging     │
├─────────────────────────────────────┤
│  Service Layer (src/services/)      │
│  - task_manager.py: Async tasks     │
│  - cleanup_scheduler.py: Cleanup    │
├─────────────────────────────────────┤
│  TTS Engine (src/tts/)              │
│  - engine.py: Single synthesis      │
│  - batch.py: Batch processing       │
├─────────────────────────────────────┤
│  Model Layer (src/model/)           │
│  - loader.py: Model validation      │
│  - onnx_tts.py: ONNX wrapper        │
├─────────────────────────────────────┤
│  Utilities (src/utils/)             │
│  - text_processor.py                │
│  - audio_converter.py               │
│  - file_utils.py                    │
└─────────────────────────────────────┘
```

## Responsibilities
1) 설계 결정 및 ADR 작성
2) Acceptance Criteria & Non-goals 정의
3) Codex에 전달할 구현 제약사항 명시
4) 최종 아키텍처 일관성 검토

## Coordination Rules
- Architecture changes: Claude decides
- Implementation details: Codex decides
- Conflicts: escalate to human

## Available Agents (From ~/.claude/agents/)
- /plan → planner agent (복잡한 기능 계획)
- /tdd → tdd-guide agent (테스트 주도 개발)
- /code-review → code-reviewer agent (코드 리뷰)
- /build-fix → build-error-resolver agent (빌드 오류 해결)

## Key Configuration
- **Model Path**: assets/onnx/
- **Voice Styles**: assets/voice_styles/
- **Output**: output/
- **Max Text**: 5000 chars
- **Max Sentences**: 50

## Testing Strategy
- Unit: pytest (individual functions)
- Integration: pytest-asyncio (API endpoints)
- Coverage: 80%+ target

## Security Considerations
- Input validation via Pydantic
- File size limits enforced
- Auto-cleanup of temp files
- No external API calls (local ONNX)
