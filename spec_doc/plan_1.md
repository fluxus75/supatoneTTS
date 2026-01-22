# Supertonic-2 TTS 서비스 개발 계획

## 개요

로컬에서 완전히 동작하는 경량 TTS 서비스. Supertonic-2 ONNX 모델 기반.

**목표**: 가볍고 빠른 웹 기반 TTS 생성 서비스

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

### 구조
```
supatoneTTS/
├── assets/
│   ├── onnx/                 # ONNX 모델
│   └── voice_styles/         # 음성 스타일 JSON (M1-F3)
├── src/
│   ├── __init__.py
│   ├── config.py             # 중앙 설정 관리
│   ├── exceptions.py         # 커스텀 예외 정의
│   ├── model/
│   │   ├── __init__.py
│   │   └── loader.py         # 모델 로더
│   ├── tts/
│   │   ├── __init__.py
│   │   └── engine.py         # TTS 엔진
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py           # FastAPI 앱
│   │   ├── schemas.py        # Pydantic 요청/응답 스키마
│   │   └── middleware.py     # CORS, 로깅, 요청 ID
│   ├── services/
│   │   ├── __init__.py
│   │   └── task_manager.py   # Task 상태 관리
│   └── utils/
│       ├── __init__.py
│       ├── text_processor.py # 텍스트 분리/처리
│       ├── audio_converter.py # 포맷 변환
│       └── file_utils.py     # 파일 정리, ZIP 생성
├── static/
│   ├── index.html            # 웹 UI
│   ├── styles.css            # 스타일시트
│   └── app.js                # 프론트엔드 로직
├── tests/
│   ├── __init__.py
│   ├── conftest.py           # 테스트 픽스처
│   ├── test_text_processor.py
│   ├── test_audio_converter.py
│   ├── test_api.py
│   └── test_tts_engine.py
├── output/                   # 생성된 오디오 (임시)
├── .env.example              # 환경변수 예시
├── requirements.txt
└── run.py                    # 실행 스크립트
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
| total_steps | 디노이징 단계 (품질) | 2 | 2~10 |
| pitch_shift | 피치 조절 | 0 | -12~+12 |

---

## 개발 단계

### Phase 0: 아키텍처 설정 (0.5일)

**목표**: 견고한 기반 구조 확립

- [ ] 프로젝트 디렉토리 구조 생성 (`__init__.py` 포함)
- [ ] `src/config.py` 구현 (Pydantic Settings)
- [ ] `src/exceptions.py` 커스텀 예외 정의
- [ ] `src/api/schemas.py` 요청/응답 스키마 정의
- [ ] `src/services/task_manager.py` 스켈레톤 구현
- [ ] 로깅 설정 구성
- [ ] `tests/conftest.py` 테스트 픽스처 설정

```python
# src/config.py 예시
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    model_path: str = "assets/onnx"
    voice_styles_path: str = "assets/voice_styles"
    output_dir: str = "output"
    max_text_length: int = 5000
    max_sentences: int = 50
    max_file_size_kb: int = 100
    server_host: str = "127.0.0.1"
    server_port: int = 8000
    temp_file_max_age_hours: int = 1

    class Config:
        env_prefix = "TTS_"
```

### Phase 1: 코어 엔진 (1일)

**목표**: 기본 TTS 생성 동작

- [ ] ONNX 모델 로더 구현
- [ ] TTS 엔진 구현 (단일 문장)
- [ ] 시작 시 검증 (모델 파일, ffmpeg 존재 확인)
- [ ] 모델 워밍업 구현
- [ ] CLI 테스트
- [ ] 단위 테스트 작성

```python
# 목표 코드
engine = SupertonicEngine()
audio = engine.synthesize("Hello", voice="M1", lang="en")
```

### Phase 2: 텍스트 처리 (0.5일)

**목표**: 다중 문장 처리

- [ ] 텍스트 분리 로직 (줄바꿈 기준)
- [ ] 연결 문장 감지 로직
- [ ] 배치 처리 구현

### Phase 3: 오디오 변환 (0.5일)

**목표**: MP3 변환 + 비트레이트 옵션

- [ ] ffmpeg/pydub 통합
- [ ] WAV → MP3 변환
- [ ] 비트레이트 옵션 (128k, 192k, 320k)

### Phase 4: API 서버 (1일)

**목표**: REST API 완성

- [ ] FastAPI 앱 설정 (CORS, 미들웨어)
- [ ] /synthesize 엔드포인트 (Sync/Async 분기)
- [ ] /synthesize/file 엔드포인트 (파일 업로드)
- [ ] /status/{task_id} 엔드포인트 (진행 상태)
- [ ] 다운로드 엔드포인트 (단일/ZIP)
- [ ] /health 상세 헬스체크
- [ ] 요청 ID 미들웨어
- [ ] API 테스트 작성

### Phase 5: 웹 UI (1일)

**목표**: 사용 가능한 웹 인터페이스

- [ ] 텍스트 입력 영역
- [ ] 파일 업로드 버튼
- [ ] 옵션 선택 (음성, 언어, 포맷, 비트레이트, 속도)
- [ ] 생성 결과 목록
- [ ] 개별 다운로드 / 전체 ZIP 다운로드
- [ ] 오디오 미리듣기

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

```txt
# requirements.txt
fastapi==0.104.1
uvicorn==0.24.0
python-multipart==0.0.6
onnxruntime==1.17.0
soundfile==0.12.1
numpy==1.24.0
pydub==0.25.1
aiofiles==23.2.1
pydantic-settings==2.1.0
apscheduler==3.10.4

# 테스트
pytest==7.4.3
pytest-asyncio==0.21.1
httpx==0.25.2
```

**시스템 요구사항**:
- Python 3.10+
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

| 파일 | 설명 |
|------|------|
| `run.py` | 서버 실행 진입점 |
| `src/config.py` | 중앙 설정 관리 (Pydantic Settings) |
| `src/exceptions.py` | 커스텀 예외 정의 |
| `src/model/loader.py` | ONNX 모델 로더 |
| `src/tts/engine.py` | TTS 합성 엔진 |
| `src/api/main.py` | FastAPI 앱 및 라우터 |
| `src/api/schemas.py` | Pydantic 요청/응답 스키마 |
| `src/api/middleware.py` | CORS, 로깅, 요청 ID 미들웨어 |
| `src/services/task_manager.py` | Task 상태 관리 |
| `src/utils/text_processor.py` | 텍스트 분리/정규화 |
| `src/utils/audio_converter.py` | 포맷 변환 |
| `src/utils/file_utils.py` | 파일 정리, ZIP 생성 |
| `static/index.html` | 웹 UI (HTML) |
| `static/styles.css` | 웹 UI (CSS) |
| `static/app.js` | 웹 UI (JavaScript) |
| `tests/conftest.py` | 테스트 픽스처 |
| `tests/test_*.py` | 단위/통합 테스트 |

---

## 다음 단계

1. **즉시**: Phase 0 아키텍처 설정 시작
2. **모델 확보**: Hugging Face에서 supertonic-2 다운로드
3. **Phase 1**: 기본 TTS 생성 검증 (시작 검증, 워밍업 포함)
4. **테스트**: 각 Phase 완료 시 단위 테스트 작성

---

**작성일**: 2026-01-22
**버전**: 1.1
**변경사항**: 아키텍처 검토 결과 반영 (Phase 0 추가, Sync/Async 전략, 보안, 로깅)
