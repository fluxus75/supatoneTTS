# Supertonic-2 TTS 서비스 개발 계획

## 개요

로컬에서 완전히 동작하는 경량 TTS 서비스. Supertonic-2 ONNX 모델 기반.

**목표**: 가볍고 빠른 웹 기반 TTS 생성 서비스

> **Note (2026-01-24)**: 프로젝트가 `uv` 패키지 매니저로 완전 마이그레이션되었습니다.
>
> 설치 방법:
> - 기본: `uv sync`
> - 개발 도구 포함: `uv sync --all-extras`
> - Qwen3 GPU 지원: `uv sync --extra qwen3`

---

## 요구사항 요약

| 항목 | 설명 |
|------|------|
| 실행 환경 | 완전 로컬 (인터넷 불필요) |
| 입력 방식 | 웹 UI 텍스트 입력 / 텍스트 파일 업로드 |
| 처리 방식 | 여러 문장 → 개별 TTS 순차 생성 / 연결 문장 → 단일 TTS |
| 출력 | 다중 파일 일괄 다운로드 (ZIP) |
| 포맷 | WAV, MP3 선택 |
| 비트레이트 | 128k, 192k, 320k (MP3) |
| 음성 | 6종 (M1-M3, F1-F3) |
| 언어 | en, ko, es, pt, fr |

---

## 기술 스택

### 백엔드 (Python)
- **FastAPI**: 경량 REST API
- **ONNX Runtime**: 모델 추론 (CPU 최적화)
- **pydub + ffmpeg**: MP3 변환
- **soundfile**: WAV 처리
- **Pydantic**: 입력 검증 및 설정 관리

### 프론트엔드
- **Vanilla JS + HTML/CSS**: 의존성 최소화
- 별도 빌드 과정 없음

### 구조 (현재 상태)
```
supatoneTTS/
├── assets/                   # ✅ 구성됨
│   ├── onnx/                 # ONNX 모델 파일들
│   │   ├── duration_predictor.onnx
│   │   ├── text_encoder.onnx
│   │   ├── vector_estimator.onnx
│   │   ├── vocoder.onnx
│   │   ├── tts.json
│   │   └── unicode_indexer.json
│   └── voice_styles/         # 음성 스타일 JSON (F1-F5, M1-M5)
├── src/                      # ✅ Phase 0-5 완료
│   ├── __init__.py
│   ├── config.py             # ✅ 중앙 설정 관리
│   ├── exceptions.py         # ✅ 커스텀 예외 정의
│   ├── model/
│   │   ├── __init__.py       # ✅ exports
│   │   ├── loader.py         # ✅ ModelLoader (singleton)
│   │   └── onnx_tts.py       # ✅ v2.0.0 직접 ONNX 추론
│   ├── tts/
│   │   ├── __init__.py       # ✅ exports
│   │   └── engine.py         # ✅ TTSEngine
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py           # ✅ FastAPI 앱
│   │   ├── schemas.py        # ✅ Pydantic 스키마
│   │   └── middleware.py     # ✅ CORS, 요청 ID
│   ├── services/
│   │   ├── __init__.py
│   │   ├── cleanup_scheduler.py # ✅ 주기적 정리 스케줄러 (Phase 6)
│   │   └── task_manager.py   # ✅ Task 상태 관리 (정리/제한 포함)
│   └── utils/
│       ├── __init__.py
│       ├── text_processor.py # ✅ 텍스트 분리
│       ├── audio_converter.py # ✅ WAV/MP3 변환
│       └── file_utils.py     # ✅ ZIP, base64
├── scripts/                  # ✅ 추가됨
│   └── cli_test.py           # ✅ CLI 테스트 도구
├── static/                   # ✅ Phase 5 완료
│   ├── index.html            # ✅ 웹 UI (한국어)
│   ├── styles.css            # ✅ 반응형 스타일
│   └── app.js                # ✅ 상태관리, API 연동
├── tests/                    # ✅ Phase 0-6 완료
│   ├── __init__.py
│   ├── conftest.py           # ✅ 테스트 픽스처
│   ├── test_model_loader.py  # ✅ 24개 테스트
│   ├── test_tts_engine.py    # ✅ 25개 테스트
│   └── test_task_manager.py  # ✅ 12개 테스트
├── output/                   # ✅ 생성된 오디오
├── pyproject.toml            # ✅ 프로젝트 설정
└── .venv/                    # ✅ 가상환경 (uv)
```

---

## 핵심 기능 설계

### 1. 텍스트 처리 모드

| 모드 | 입력 | 출력 |
|------|------|------|
| 단일 문장 | "안녕하세요" | 1개 오디오 |
| 다중 문장 (분리) | "안녕하세요.\n반갑습니다." | 2개 오디오 |
| 연결 문장 | "안녕하세요, 반갑습니다." | 1개 오디오 |
| 파일 업로드 | text 파일 (줄바꿈 구분) | N개 오디오 |

**분리 기준**: 줄바꿈(`\n`) 또는 빈 줄

### 2. API 엔드포인트

```
POST /api/synthesize
  - text: string (단일/다중 문장, max 5000자)
  - voice: M1|M2|M3|F1|F2|F3
  - language: en|ko|es|pt|fr
  - format: wav|mp3
  - bitrate: 128|192|320 (MP3만, integer)
  - speed: 0.5~2.0 (float)
  - pitch_shift: -12~+12 (integer)
  - total_steps: 2~10 (integer)
  - split_sentences: boolean

POST /api/synthesize/file
  - file: .txt 파일 업로드 (max 100KB)
  - (나머지 동일)

GET /api/voices
GET /api/languages
GET /api/formats
GET /api/status/{task_id}     # Task 상태 조회 (진행률 포함)
GET /api/download/{task_id}
GET /api/download/{task_id}/zip
GET /api/health               # 상세 헬스체크
```

### 3. Sync/Async 전략

| 조건 | 처리 방식 | 응답 |
|------|----------|------|
| 짧은 텍스트 (≤100자, 단일 문장) | **동기** | 즉시 audio_base64 반환 |
| 긴 텍스트 (>100자) 또는 다중 문장 | **비동기** | task_id 반환, 클라이언트가 polling |
| 파일 업로드 | **비동기** | task_id 반환, 클라이언트가 polling |

**동기 응답 (짧은 요청):**
```json
{
  "mode": "sync",
  "audio_base64": "UklGRi4A...",
  "format": "wav",
  "duration": 1.2
}
```

**비동기 응답 (긴 요청):**
```json
{
  "mode": "async",
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "processing",
  "message": "Task created. Poll /api/status/{task_id} for progress."
}
```

### 4. Task 상태 조회

```
GET /api/status/{task_id}
```

```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "processing|completed|failed",
  "progress": 0.75,
  "current_sentence": 3,
  "total_sentences": 4,
  "files": [
    {"id": "1", "text": "안녕하세요", "duration": 1.2, "filename": "001.wav"},
    {"id": "2", "text": "반갑습니다", "duration": 1.1, "filename": "002.wav"}
  ],
  "total_duration": 2.3,
  "created_at": "2026-01-22T10:30:00Z",
  "error": null
}
```

### 5. 입력 검증 스키마 (Pydantic)

```python
from pydantic import BaseModel, Field
from typing import Literal

class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    voice: Literal["M1", "M2", "M3", "F1", "F2", "F3"]
    language: Literal["en", "ko", "es", "pt", "fr"]
    format: Literal["wav", "mp3"] = "wav"
    bitrate: Literal[128, 192, 320] = 192
    speed: float = Field(1.05, ge=0.5, le=2.0)
    pitch_shift: int = Field(0, ge=-12, le=12)
    total_steps: int = Field(2, ge=2, le=10)
    split_sentences: bool = True

---

## 개발 완료 현황 (Phase 6 반영)

- Phase 0-5: ✅ 완료
- Phase 6: ✅ 완료 (성능/리소스 최적화)
  - 주기적 정리 스케줄러 추가 (`src/services/cleanup_scheduler.py`)
  - Task 메모리 제한 및 완료 Task 정리 + 파일 연관 정리 (`src/services/task_manager.py`)
  - 다국어 워밍업 적용 (기본: en, ko) (`src/model/loader.py`)
  - Graceful shutdown에서 스케줄러 중지 + 선택적 파일 정리 (`src/api/main.py`)
  - 설정값 추가 (`src/config.py`)
    - `temp_file_max_age_hours` (기존)
    - `cleanup_interval_minutes` (신규)
    - `max_tasks` (신규)
    - `cleanup_on_shutdown` (신규)
  - 비동기 결과 파일 추적 저장 (output_files) 및 ZIP/단일 파일 정리 지원
  - Task 완료 시 request_data 해제 (메모리 사용량 절감)
  - 테스트 보강: TaskManager 완료/정리 동작 업데이트 (`tests/test_task_manager.py`)
- 테스트 수정 완료: v2.0.0 API 변경 대응
  - `tests/test_model_loader.py` mock 대상 업데이트
  - `tests/test_tts_engine.py` 호출/반환값 mock 업데이트

**Phase 6 환경 변수 예시:**
```bash
TTS_CLEANUP_INTERVAL_MINUTES=15
TTS_MAX_TASKS=500
TTS_CLEANUP_ON_SHUTDOWN=true
```

### 6. 에러 응답 형식

```json
{
  "success": false,
  "error": {
    "code": "INVALID_VOICE",
    "message": "Voice style 'M7' is not supported",
    "details": {
      "valid_voices": ["M1", "M2", "M3", "F1", "F2", "F3"],
      "provided": "M7"
    }
  }
}
```

**에러 코드:**
| 코드 | HTTP 상태 | 설명 |
|------|----------|------|
| INVALID_VOICE | 400 | 지원하지 않는 음성 |
| INVALID_LANGUAGE | 400 | 지원하지 않는 언어 |
| TEXT_TOO_LONG | 400 | 텍스트 길이 초과 |
| FILE_TOO_LARGE | 400 | 파일 크기 초과 |
| TASK_NOT_FOUND | 404 | Task ID 없음 |
| MODEL_ERROR | 500 | 모델 추론 실패 |
| CONVERSION_ERROR | 500 | 오디오 변환 실패 |

### 7. Supertonic 제어 파라미터

| 파라미터 | 설명 | 기본값 | 범위 |
|----------|------|--------|------|
| speed | 음성 속도 | 1.05 | 0.5~2.0 |
| total_steps | 디노이징 단계 (품질) | 5 | 2~15 |

**supertonic 패키지 API (Phase 1에서 검증됨):**
```python
from supertonic import TTS

# TTS 인스턴스 생성
tts = TTS(model_dir="assets", auto_download=False)

# 속성
tts.sample_rate      # 44100 Hz
tts.voice_style_names  # ['F1', 'F2', ..., 'M5']

# 음성 스타일 로드
style = tts.get_voice_style("F1")

# 합성 (반환: audio shape (1, samples), timestamps)
audio, timestamps = tts.synthesize(
    text="안녕하세요",
    voice_style=style,
    total_steps=5,      # 2-15 (품질)
    speed=1.0,          # 0.5-2.0
    max_chunk_length=300,
    silence_duration=0.3,
)

# 파일 저장
tts.save_audio(audio, "output.wav")
```

**주의사항:**
- `model_dir`은 `onnx/` 서브디렉토리를 포함하는 상위 디렉토리여야 함
- 오디오 출력: float32, shape (1, samples), 44100Hz
- pitch_shift는 supertonic 1.0.0에서 지원하지 않음

---

## 개발 단계

### Phase 0: 아키텍처 설정 (0.5일) ✅ 완료

**목표**: 견고한 기반 구조 확립

- [x] 프로젝트 디렉토리 구조 생성 (`__init__.py` 포함)
- [x] `src/config.py` 구현 (Pydantic Settings)
- [x] `src/exceptions.py` 커스텀 예외 정의
- [x] `src/api/schemas.py` 요청/응답 스키마 정의
- [x] `src/services/task_manager.py` 스켈레톤 구현
- [x] 로깅 설정 구성
- [x] `tests/conftest.py` 테스트 픽스처 설정

```python
# src/config.py (실제 구현)
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # model_path는 onnx/ 서브디렉토리를 포함하는 상위 디렉토리
    model_path: Path = Path("assets")
    voice_styles_path: Path = Path("assets/voice_styles")
    output_dir: Path = Path("output")
    max_text_length: int = 5000
    max_sentences: int = 50
    max_file_size_kb: int = 100
    server_host: str = "127.0.0.1"
    server_port: int = 8000
    temp_file_max_age_hours: int = 1

    model_config = SettingsConfigDict(env_prefix="TTS_")

    @property
    def available_voices(self) -> list[str]:
        """음성 스타일 목록 반환"""
        return sorted(p.stem for p in self.voice_styles_path.glob("*.json"))
```

### Phase 1: 코어 엔진 (1일) ✅ 완료

**목표**: 기본 TTS 생성 동작

- [x] 모델 로더 구현 (`src/model/loader.py` - supertonic 패키지 사용)
- [x] TTS 엔진 구현 (`src/tts/engine.py` - 단일 문장)
- [x] 시작 시 검증 (모델 파일, ffmpeg 존재 확인)
- [x] 모델 워밍업 구현
- [x] CLI 테스트 (`scripts/cli_test.py`)
- [x] 단위 테스트 작성 (49개 테스트)

**구현 결정사항:**
- ONNX Runtime 직접 사용 대신 **supertonic pip 패키지** 사용
- 간단한 API, 공식 지원, 안정적
- 모델 로딩/워밍업 자동 처리

**구현된 클래스:**
```python
# ModelLoader (Singleton) - src/model/loader.py
loader = get_model_loader()
validation = loader.validate_system()  # SystemValidation 반환
loader.load(auto_download=False)
loader.warm_up()  # 워밍업 수행, duration 반환

# TTSEngine - src/tts/engine.py
engine = get_tts_engine()
result = engine.synthesize("Hello", SynthesisOptions(voice="F1", speed=1.0))
# SynthesisResult(audio_data, sample_rate=44100, duration_seconds, file_path)
```

**CLI 사용 예:**
```bash
# 시스템 검증만
python scripts/cli_test.py --validate-only

# 전체 합성
python scripts/cli_test.py "안녕하세요" -v F1 -s 1.0 -q 5
```

### Phase 2: 텍스트 처리 (0.5일) ✅ 완료

**목표**: 다중 문장 처리

- [x] 텍스트 분리 로직 (줄바꿈 기준) - `TextProcessor`
- [x] 연결 문장 감지 로직 - `ProcessedText.is_single`
- [x] 배치 처리 구현 - `BatchSynthesizer`

**TDD로 구현 (116개 테스트 통과):**
- `src/utils/text_processor.py` - 텍스트 정규화, 문장 분리, 검증
- `src/tts/batch.py` - 배치 합성, 진행률 콜백

**구현된 클래스:**
```python
# TextProcessor - 텍스트 처리
processor = get_text_processor()
result = processor.process("Hello\nWorld", split=True)
# ProcessedText(sentences=("Hello", "World"), is_single=False)

# BatchSynthesizer - 배치 합성
synthesizer = get_batch_synthesizer()
batch_result = synthesizer.synthesize_text(
    text="Hello\nWorld",
    options=SynthesisOptions(voice="F1"),
    progress_callback=lambda p: print(f"{p.percentage}%"),
)
# BatchResult(results=(...), total_duration=2.5)
```

**CLI 사용 예:**
```bash
# 다중 문장 합성 (줄바꿈 분리)
python scripts/cli_test.py "안녕하세요\n반갑습니다" --split
```

### Phase 3: 오디오 변환 (0.5일) ✅ 완료

**목표**: MP3 변환 + 비트레이트 옵션

- [x] ffmpeg/pydub 통합
- [x] WAV → MP3 변환
- [x] 비트레이트 옵션 (128k, 192k, 320k)

**TDD로 구현 (142개 테스트 통과):**
- `src/utils/audio_converter.py` - WAV/MP3 변환, 비트레이트 옵션
- `tests/test_audio_converter.py` - 26개 테스트

**구현된 클래스:**
```python
# AudioConverter - 오디오 변환
converter = get_audio_converter()
result = converter.convert(
    audio_data=np.array(...),
    sample_rate=44100,
    output_path=Path("output.mp3"),
    options=ConversionOptions(format=AudioFormat.MP3, bitrate=192),
)
# ConversionResult(file_path, format, bitrate, file_size_bytes)

# 파일 변환
result = converter.convert_file(
    input_path=Path("input.wav"),
    output_path=Path("output.mp3"),
    options=ConversionOptions(format=AudioFormat.MP3, bitrate=320),
)

# ffmpeg 검증
AudioConverter.validate_ffmpeg()  # True/False
```

### Phase 4: API 서버 (1일) ✅ 완료

**목표**: REST API 완성

- [x] FastAPI 앱 설정 (CORS, 미들웨어)
- [x] /synthesize 엔드포인트 (Sync/Async 분기)
- [x] /synthesize/file 엔드포인트 (파일 업로드)
- [x] /status/{task_id} 엔드포인트 (진행 상태)
- [x] 다운로드 엔드포인트 (단일/ZIP)
- [x] /health 상세 헬스체크
- [x] 요청 ID 미들웨어
- [x] API 테스트 작성

**TDD로 구현 (174개 테스트 통과):**
- `src/api/schemas.py` - 스키마 업데이트 (bitrate, total_steps, split_sentences)
- `src/utils/file_utils.py` - ZIP 생성, base64 인코딩
- `src/api/middleware.py` - CORS, 요청 ID 미들웨어
- `src/api/main.py` - FastAPI 앱, 10개 엔드포인트
- `run.py` - 서버 진입점
- `tests/test_file_utils.py` - 17개 테스트
- `tests/test_api.py` - 15개 API 통합 테스트

**구현된 엔드포인트:**
```
POST /api/synthesize        # Sync/Async 분기 (100자 기준)
POST /api/synthesize/file   # 파일 업로드 (항상 async)
GET  /api/status/{task_id}  # Task 상태 조회
GET  /api/download/{task_id}     # 단일 파일 다운로드
GET  /api/download/{task_id}/zip # ZIP 다운로드
GET  /api/voices            # 음성 목록
GET  /api/languages         # 언어 목록
GET  /api/formats           # 포맷 목록
GET  /api/health            # 헬스체크
GET  /                      # 정적 파일 (static/)
```

**Sync/Async 분기 로직:**
- 동기 (≤100자 AND 단일 문장): audio_base64 즉시 반환
- 비동기 (>100자 OR 다중 문장): task_id 반환, polling

**서버 실행:**
```bash
python run.py
# http://localhost:8000
# http://localhost:8000/docs (API 문서)
```

### Phase 5: 웹 UI (1일) ✅ 완료

**목표**: 사용 가능한 웹 인터페이스

- [x] 텍스트 입력 영역 (5000자 제한, 글자 수 카운터)
- [x] 파일 업로드 버튼 (.txt)
- [x] 옵션 선택 (음성, 언어, 포맷, 비트레이트, 속도, 품질)
- [x] 생성 결과 목록
- [x] 개별 다운로드 / 전체 ZIP 다운로드
- [x] 오디오 미리듣기 (play/pause)

**추가 구현:**
- [x] TTS 엔진 v2.0.0 업그레이드 (직접 ONNX 추론)
- [x] 한국어 발음 품질 문제 해결 (supertonic v1.0.0 버그)
- [x] 언어별 기본 속도 설정 (영어: 1.05)
- [x] Dead code 정리

**구현된 파일:**
```
static/
├── index.html    # 158줄 - 시맨틱 HTML, 한국어 라벨
├── styles.css    # 665줄 - CSS 변수, 반응형 그리드
└── app.js        # 870줄 - 상태관리, API Client, PollingManager
```

**JavaScript 모듈:**
- `API` - fetch 래퍼, 에러 처리
- `PollingManager` - 비동기 작업 폴링 (1초 간격)
- `AudioPlayer` - 오디오 재생/일시정지
- `Toast` - 알림 메시지

### Phase 6: 최적화 (0.5일)

**목표**: 성능 개선

- [ ] 모델 워밍업 (서버 시작 시)
- [ ] 메모리 효율화
- [ ] 임시 파일 자동 정리

---

## 웹 UI 설계

```
┌─────────────────────────────────────────────────────────┐
│  Supertonic TTS                                         │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │ 텍스트 입력                                      │   │
│  │ (여러 줄 입력 시 줄바꿈으로 문장 분리)           │   │
│  │                                                  │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
│  [파일 업로드 (.txt)]                                   │
│                                                         │
│  ─────────────────────────────────────────────────────  │
│  옵션                                                   │
│  ─────────────────────────────────────────────────────  │
│                                                         │
│  음성: [M1 ▼]  언어: [한국어 ▼]  포맷: [WAV ▼]         │
│                                                         │
│  비트레이트: [192k ▼]  속도: [1.0 ───●─── 2.0]         │
│                                                         │
│  품질(steps): [2 ▼]  문장 분리: [✓]                    │
│                                                         │
│  [생성하기]                                             │
│                                                         │
│  ─────────────────────────────────────────────────────  │
│  결과                                         [전체 ZIP] │
│  ─────────────────────────────────────────────────────  │
│  │ 001 │ "안녕하세요"     │ 1.2s │ ▶ │ [다운로드] │   │
│  │ 002 │ "반갑습니다"     │ 1.1s │ ▶ │ [다운로드] │   │
│  └─────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────┘
```

---

## 의존성

**현재 설치된 패키지** (uv 관리):
```txt
# pyproject.toml - 주요 의존성
supertonic==1.0.0      # TTS 엔진 (onnxruntime 포함)
fastapi                # REST API
uvicorn                # ASGI 서버
pydantic-settings      # 설정 관리
soundfile              # WAV 처리

# 테스트
pytest
pytest-asyncio
httpx
```

**supertonic 패키지가 포함하는 의존성:**
- onnxruntime (CPU)
- numpy
- soundfile
- huggingface-hub

**시스템 요구사항**:
- Python 3.11+
- ffmpeg (MP3 변환용)

---

## 실행 방법

```bash
# 의존성 설치
pip install -r requirements.txt

# ffmpeg 설치 (Ubuntu)
sudo apt install ffmpeg

# 모델 다운로드
git lfs install
git clone https://huggingface.co/Supertone/supertonic-2 assets/

# 서버 실행
python run.py

# 브라우저에서 접속
# http://localhost:8000
```

---

## 성능 목표

| 항목 | 목표 |
|------|------|
| 서버 시작 | < 5초 |
| 단일 문장 생성 (50자) | < 2초 |
| 메모리 사용 | < 2GB |
| 동시 요청 | 1개 (순차 처리) |

---

## 제약사항

- GPU 미사용 (CPU 전용으로 경량화)
- 동시 처리 미지원 (순차 처리로 단순화)
- 인증/사용자 관리 없음 (로컬 전용)

---

## 보안 고려사항 (로컬 전용이라도 필요)

| 위험 | 심각도 | 대응 |
|------|--------|------|
| **Path Traversal** | HIGH | task_id는 UUID만 사용, 경로 직접 구성 금지 |
| **파일 업로드 공격** | MEDIUM | 파일명 검증, 안전한 임시 디렉토리 사용 |
| **자가 DoS** | MEDIUM | 텍스트 길이(5000자), 파일 크기(100KB), 문장 수(50개) 제한 |
| **제어 문자 주입** | LOW | 텍스트 전처리 시 제어 문자 제거 |

**Task ID 보안 패턴:**
```python
import uuid
from pathlib import Path

# task_id -> 파일 경로 매핑 (메모리)
task_mapping: dict[str, Path] = {}

def create_task() -> str:
    task_id = str(uuid.uuid4())
    # 매핑에만 저장, task_id로 경로 구성 절대 금지
    return task_id

def get_file_path(task_id: str) -> Path | None:
    # UUID 형식 검증
    uuid.UUID(task_id)  # 유효하지 않으면 예외
    return task_mapping.get(task_id)
```

---

## 로깅 전략

```python
import logging

# 기본 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - [%(request_id)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('logs/tts.log')
    ]
)

logger = logging.getLogger(__name__)
```

**로깅 수준:**
| 수준 | 내용 |
|------|------|
| INFO | 요청 시작/완료, Task 생성 |
| WARNING | 긴 텍스트, 높은 메모리 사용 |
| ERROR | 모델 오류, 변환 실패 |
| DEBUG | 상세 처리 과정 (개발용) |

---

## 시작 검증

서버 시작 시 필수 확인 항목:

```python
@app.on_event("startup")
async def startup():
    # 1. 모델 파일 존재 확인
    if not Path(settings.model_path).exists():
        raise RuntimeError(f"Model not found: {settings.model_path}")

    # 2. 음성 스타일 파일 확인
    for voice in ["M1", "M2", "M3", "F1", "F2", "F3"]:
        style_file = Path(settings.voice_styles_path) / f"{voice}.json"
        if not style_file.exists():
            raise RuntimeError(f"Voice style not found: {style_file}")

    # 3. ffmpeg 확인
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found in PATH. Install: sudo apt install ffmpeg")

    # 4. 출력 디렉토리 생성
    Path(settings.output_dir).mkdir(exist_ok=True)

    # 5. 모델 로드 및 워밍업
    engine.load()
    engine.warm_up()
    logger.info("Server started successfully")
```

---

## Graceful Shutdown

```python
@app.on_event("shutdown")
async def shutdown():
    # 현재 처리 중인 Task 완료 대기
    await task_manager.wait_current_task()

    # 임시 파일 정리
    cleanup_temp_files(settings.output_dir)

    # 모델 리소스 해제
    engine.unload()
    logger.info("Server shutdown complete")
```

---

## 임시 파일 관리

```python
from datetime import datetime, timedelta
from pathlib import Path

def cleanup_old_files(output_dir: Path, max_age_hours: int = 1):
    """오래된 임시 파일 자동 삭제"""
    cutoff = datetime.now() - timedelta(hours=max_age_hours)
    for file in output_dir.glob("*"):
        if file.is_file() and file.stat().st_mtime < cutoff.timestamp():
            file.unlink()
            logger.info(f"Cleaned up old file: {file}")

# 주기적 실행 (1시간마다)
from apscheduler.schedulers.background import BackgroundScheduler

scheduler = BackgroundScheduler()
scheduler.add_job(
    cleanup_old_files,
    'interval',
    hours=1,
    args=[Path(settings.output_dir), settings.temp_file_max_age_hours]
)
scheduler.start()
```

---

## 파일 목록

| 파일 | 설명 | 상태 |
|------|------|------|
| `run.py` | 서버 실행 진입점 | ✅ 완료 |
| `src/config.py` | 중앙 설정 관리 (Pydantic Settings) | ✅ 완료 |
| `src/exceptions.py` | 커스텀 예외 정의 | ✅ 완료 |
| `src/model/loader.py` | 모델 로더 (supertonic 패키지 래퍼) | ✅ 완료 |
| `src/tts/engine.py` | TTS 합성 엔진 | ✅ 완료 |
| `src/api/main.py` | FastAPI 앱 및 라우터 (10개 엔드포인트) | ✅ 완료 |
| `src/api/schemas.py` | Pydantic 요청/응답 스키마 | ✅ 완료 |
| `src/api/middleware.py` | CORS, 로깅, 요청 ID 미들웨어 | ✅ 완료 |
| `src/services/task_manager.py` | Task 상태 관리 | ✅ 완료 |
| `src/utils/text_processor.py` | 텍스트 분리/정규화 | ✅ 완료 |
| `src/tts/batch.py` | 배치 합성, 진행률 추적 | ✅ 완료 |
| `src/utils/audio_converter.py` | 포맷 변환 (WAV/MP3) | ✅ 완료 |
| `src/utils/file_utils.py` | 파일 정리, ZIP 생성, base64 | ✅ 완료 |
| `src/model/onnx_tts.py` | v2.0.0 직접 ONNX 추론 모듈 | ✅ 완료 |
| `scripts/cli_test.py` | CLI 테스트 도구 (배치 지원) | ✅ 완료 |
| `static/index.html` | 웹 UI (HTML, 한국어) | ✅ 완료 |
| `static/styles.css` | 웹 UI (CSS, 반응형) | ✅ 완료 |
| `static/app.js` | 웹 UI (JavaScript, 상태관리) | ✅ 완료 |
| `tests/conftest.py` | 테스트 픽스처 | ✅ 완료 |
| `tests/test_model_loader.py` | 모델 로더 테스트 (24개) | ✅ 완료 |
| `tests/test_tts_engine.py` | TTS 엔진 테스트 (25개) | ✅ 완료 |
| `tests/test_task_manager.py` | Task 매니저 테스트 (12개) | ✅ 완료 |
| `tests/test_text_processor.py` | 텍스트 처리 테스트 (32개) | ✅ 완료 |
| `tests/test_batch_synthesizer.py` | 배치 합성 테스트 (23개) | ✅ 완료 |
| `tests/test_audio_converter.py` | 오디오 변환 테스트 (26개) | ✅ 완료 |
| `tests/test_file_utils.py` | 파일 유틸리티 테스트 (17개) | ✅ 완료 |
| `tests/test_api.py` | API 통합 테스트 (15개) | ✅ 완료 |

---

## 다음 단계

1. ~~**완료**: Phase 0 아키텍처 설정~~ ✅
2. ~~**완료**: 모델 확보 (assets/onnx, assets/voice_styles)~~ ✅
3. ~~**완료**: Phase 1 기본 TTS 생성 검증~~ ✅
4. ~~**완료**: Phase 2 텍스트 처리 (다중 문장 분리, 배치 처리)~~ ✅
5. ~~**완료**: Phase 3 오디오 변환 (MP3 변환, 비트레이트 옵션)~~ ✅
6. ~~**완료**: Phase 4 API 서버 (FastAPI, 10개 엔드포인트)~~ ✅
7. ~~**완료**: Phase 5 웹 UI (HTML/CSS/JS, v2.0.0 엔진 업그레이드)~~ ✅
8. ~~**완료**: Phase 6 최적화 (워밍업, 메모리, 임시 파일 정리)~~ ✅

---

**작성일**: 2026-01-24
**버전**: 1.7
**변경사항**:
- v1.1: 아키텍처 검토 결과 반영 (Phase 0 추가, Sync/Async 전략, 보안, 로깅)
- v1.2: Phase 0, Phase 1 구현 완료 (supertonic 패키지 사용, 61개 테스트 통과)
- v1.3: Phase 2 구현 완료 (TextProcessor, BatchSynthesizer, TDD 116개 테스트)
- v1.4: Phase 3 구현 완료 (AudioConverter, WAV/MP3 변환, 비트레이트 옵션, TDD 142개 테스트)
- v1.5: Phase 4 구현 완료 (FastAPI 앱, 10개 엔드포인트, Sync/Async 분기, TDD 174개 테스트)
- v1.6: Phase 5 구현 완료 (웹 UI, TTS 엔진 v2.0.0 업그레이드, 한국어 발음 품질 수정, dead code 정리)
- v1.7: Phase 6 구현 완료 (정리 스케줄러, 메모리/파일 정리, 다국어 워밍업, graceful shutdown, 설정 확장)
