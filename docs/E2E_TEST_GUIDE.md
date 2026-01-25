# E2E 테스트 가이드

**Version:** 2.1.0 (Multi-Model Support)
**Last Updated:** 2026-01-24

## 목차

1. [사전 준비](#사전-준비)
2. [서버 실행](#서버-실행)
3. [웹 UI 테스트](#웹-ui-테스트)
4. [API 테스트](#api-테스트)
5. [모델별 테스트](#모델별-테스트)
6. [에러 케이스 테스트](#에러-케이스-테스트)
7. [체크리스트](#체크리스트)

---

## 사전 준비

### 1. 의존성 설치

```bash
# 기본 의존성
uv sync

# Qwen3 GPU 모델 지원 포함
uv sync --extra qwen3

# 모든 의존성 포함 (개발 + Qwen3)
uv sync --all-extras
```

### 1.1 Qwen3 로컬 모델 준비 (선택)

Qwen3는 가중치 파일(약 2.4GB)이 필요합니다. 아래 스크립트를 1회 실행하면
`assets/qwen3_weights/12hz-base`에 내려받아 오프라인 로드가 가능합니다.

```bash
uv run python scripts/setup_qwen3.py
```

### 2. 모델 파일 확인

```bash
# Supertonic ONNX 모델
ls assets/onnx/
# 예상 출력: duration_predictor.onnx, text_encoder.onnx,
#          vector_estimator.onnx, vocoder.onnx, tts.json, unicode_indexer.json

# 음성 스타일
ls assets/voice_styles/
# 예상 출력: F1.json, F2.json, F3.json, M1.json, M2.json, M3.json
```

### 3. FFmpeg 확인 (MP3 변환용)

```bash
ffmpeg -version
# FFmpeg 버전 정보 출력되면 OK
```

### 3.1 SoX 설치 (Qwen3 오디오 처리용)

SoX(Sound eXchange)는 Qwen3 모델의 오디오 정규화에 필요한 시스템 바이너리입니다.

**Linux (Ubuntu/Debian)**:
```bash
sudo apt-get update
sudo apt-get install sox libsox-fmt-all
sox --version
```

**macOS**:
```bash
brew install sox
sox --version
```

**Windows** (WSL 또는 Git Bash에서):
```bash
# WSL 사용 시 (Ubuntu/Debian)
sudo apt-get update
sudo apt-get install sox libsox-fmt-all

# 또는 Windows 네이티브: http://sox.sourceforge.net/
```

---

## 서버 실행

### 기본 실행

```bash
# 프로젝트 루트에서
uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
```

### 환경 변수로 설정 변경

```bash
# 기본 모델 변경
TTS_DEFAULT_MODEL=qwen3 uvicorn src.api.main:app --reload

# GPU 강제 비활성화
TTS_FORCE_CPU=true uvicorn src.api.main:app --reload

# 로그 레벨 변경
TTS_LOG_LEVEL=DEBUG uvicorn src.api.main:app --reload
```

### 서버 상태 확인

```bash
curl http://localhost:8000/api/health
```

**예상 응답:**
```json
{
  "status": "healthy",
  "version": "0.1.0",
  "model_loaded": true,
  "available_voices": ["F1", "F2", "F3", "M1", "M2", "M3"]
}
```

---

## 웹 UI 테스트

브라우저에서 http://localhost:8000 접속

### 테스트 시나리오

#### 1. 기본 합성 테스트

| 단계 | 동작 | 예상 결과 |
|------|------|----------|
| 1 | 페이지 로드 | 상태 표시등 녹색, "정상" 표시 |
| 2 | 텍스트 입력: "안녕하세요" | 글자 수 카운터 5/5000 |
| 3 | "생성하기" 클릭 | 로딩 스피너 표시 |
| 4 | 완료 대기 | 결과 섹션에 재생/다운로드 버튼 |
| 5 | 재생 버튼 클릭 | 오디오 재생 |
| 6 | 다운로드 버튼 클릭 | WAV 파일 다운로드 |

#### 2. 모델 선택 테스트

| 단계 | 동작 | 예상 결과 |
|------|------|----------|
| 1 | 모델 드롭다운 확인 | "Supertonic (CPU, 경량)" 선택됨 |
| 2 | 힌트 텍스트 확인 | "CPU 기반 빠른 합성" |
| 3 | 음성 드롭다운 확인 | F1, F2, F3, M1, M2, M3 |
| 4 | 언어 드롭다운 확인 | 한국어, 영어, 스페인어, 포르투갈어, 프랑스어 |

#### 3. 모델 변경 테스트 (Qwen3 설치 시)

| 단계 | 동작 | 예상 결과 |
|------|------|----------|
| 1 | 모델을 "Qwen3-TTS" 선택 | 힌트 "GPU 기반 고품질 합성" |
| 2 | 음성 드롭다운 확인 | Qwen3 빌트인 음성 목록 |
| 3 | 언어 드롭다운 확인 | 10개 언어 (중국어, 일본어 등 추가) |
| 4 | Qwen3 옵션 섹션 | 레퍼런스 오디오/텍스트/설명 필드 표시 |

#### 4. 옵션 테스트

| 옵션 | 테스트 동작 | 예상 결과 |
|------|------------|----------|
| 음성 | M1 선택 후 합성 | 남성 음성 출력 |
| 언어 | English 선택, "Hello" 입력 | 영어 음성 출력 |
| 포맷 | MP3 선택 | MP3 파일 다운로드 |
| 속도 | 1.5x 설정 | 빠른 음성 출력 |
| 품질 | 10 (고품질) 설정 | 더 선명한 음성 (시간 증가) |

#### 5. 긴 텍스트 테스트 (비동기)

| 단계 | 동작 | 예상 결과 |
|------|------|----------|
| 1 | 100자 이상 텍스트 입력 | - |
| 2 | 문장 분리 체크 확인 | 체크됨 |
| 3 | "생성하기" 클릭 | 진행률 표시 (0% → 100%) |
| 4 | 완료 대기 | "전체 ZIP" 버튼 표시 (여러 문장 시) |

#### 6. 파일 업로드 테스트

| 단계 | 동작 | 예상 결과 |
|------|------|----------|
| 1 | "파일 업로드" 클릭 | 파일 선택 다이얼로그 |
| 2 | .txt 파일 선택 | 파일명 표시 |
| 3 | "생성하기" 클릭 | 비동기 처리, 진행률 표시 |

---

## API 테스트

### 1. 메타데이터 API

```bash
# 모델 목록
curl http://localhost:8000/api/models | jq

# 음성 목록 (기본 모델)
curl http://localhost:8000/api/voices | jq

# 음성 목록 (모델 지정)
curl "http://localhost:8000/api/voices?model=supertonic" | jq

# 언어 목록
curl http://localhost:8000/api/languages | jq

# 포맷 목록
curl http://localhost:8000/api/formats | jq
```

**예상 응답 (GET /api/models):**
```json
{
  "models": [
    {
      "model": "supertonic",
      "loaded": true,
      "requires_gpu": false,
      "supported_languages": ["en", "ko", "es", "pt", "fr"],
      "supported_voices": ["F1", "F2", "F3", "M1", "M2", "M3"],
      "supports_voice_cloning": false,
      "sample_rate": 44100
    }
  ],
  "active_model": "supertonic",
  "default_model": "supertonic"
}
```

### 2. 동기 합성 (짧은 텍스트)

```bash
curl -X POST http://localhost:8000/api/synthesize \
  -H "Content-Type: application/json" \
  -d '{
    "text": "안녕하세요",
    "voice": "F1",
    "language": "ko",
    "format": "wav"
  }' | jq
```

**예상 응답:**
```json
{
  "mode": "sync",
  "audio_base64": "UklGRv...(base64 데이터)...",
  "duration_seconds": 1.23,
  "format": "wav"
}
```

### 3. 비동기 합성 (긴 텍스트)

```bash
# 요청
curl -X POST http://localhost:8000/api/synthesize \
  -H "Content-Type: application/json" \
  -d '{
    "text": "첫 번째 문장입니다.\n두 번째 문장입니다.\n세 번째 문장입니다.",
    "voice": "F1",
    "language": "ko",
    "split_sentences": true
  }' | jq

# 예상 응답
# {
#   "mode": "async",
#   "task_id": "abc123-...",
#   "status": "pending",
#   "message": "Task submitted successfully"
# }

# 상태 확인 (task_id 사용)
curl http://localhost:8000/api/status/abc123-... | jq

# 다운로드 (완료 후)
curl -O http://localhost:8000/api/download/abc123-...
```

### 4. 모델 선택 합성

```bash
# Supertonic 모델 명시
curl -X POST http://localhost:8000/api/synthesize \
  -H "Content-Type: application/json" \
  -d '{
    "model": "supertonic",
    "text": "Hello world",
    "voice": "F1",
    "language": "en"
  }' | jq
```

### 5. 모델 로드/언로드

```bash
# 모델 로드
curl -X POST http://localhost:8000/api/models/supertonic/load | jq

# 모델 언로드
curl -X POST http://localhost:8000/api/models/supertonic/unload | jq
```

### 6. MP3 포맷 테스트

```bash
curl -X POST http://localhost:8000/api/synthesize \
  -H "Content-Type: application/json" \
  -d '{
    "text": "MP3 테스트",
    "format": "mp3",
    "bitrate": 320
  }' | jq '.format'
# 예상: "mp3"
```

### 7. Base64 디코딩 & 재생

```bash
# 응답에서 audio_base64 추출하여 파일로 저장
curl -X POST http://localhost:8000/api/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "테스트"}' \
  | jq -r '.audio_base64' \
  | base64 -d > output.wav

# 재생 (Linux)
aplay output.wav

# 재생 (macOS)
afplay output.wav
```

---

## 모델별 테스트

### Supertonic (기본)

| 테스트 | 명령어 | 예상 결과 |
|--------|--------|----------|
| 한국어 | `{"text": "안녕하세요", "language": "ko"}` | 한국어 음성 |
| 영어 | `{"text": "Hello", "language": "en"}` | 영어 음성 |
| 스페인어 | `{"text": "Hola", "language": "es"}` | 스페인어 음성 |
| 포르투갈어 | `{"text": "Olá", "language": "pt"}` | 포르투갈어 음성 |
| 프랑스어 | `{"text": "Bonjour", "language": "fr"}` | 프랑스어 음성 |

### Qwen3 (GPU, 선택적)

사전 조건:
- `uv sync --extra qwen3` 설치
- `python scripts/setup_qwen3.py` 실행 (모델 가중치 다운로드)
- SoX 바이너리 설치 (위 섹션 참조)

**주의**: Qwen3-TTS-12Hz-0.6B-Base 모델은 **builtin 음성을 지원하지 않습니다**.
음성 클로닝(reference_audio 제공) 모드만 사용 가능합니다.

#### 음성 클로닝 사용 예시

```bash
# 1. 먼저 참조 오디오 파일 준비 (example_voice.wav)
# 2. 그 오디오를 base64로 인코딩하여 전송

curl -X POST http://localhost:8000/api/synthesize \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3",
    "text": "원하는 텍스트",
    "language": "ko",
    "voice_clone": {
      "reference_audio": "base64_encoded_audio_data",
      "reference_text": "참조 오디오의 텍스트"
    }
  }' | jq
```

#### 모델 제한사항

| 항목 | Supertonic | Qwen3 (0.6B) |
|------|-----------|-------------|
| Builtin 음성 | ✅ 6개 (F1-F3, M1-M3) | ❌ 없음 |
| 음성 클로닝 | ❌ 미지원 | ✅ 지원 |
| 지원 언어 | 5개 | 10개 |

**대안**: 더 큰 Qwen3 모델이나 Supertonic 모델 사용

---

## 에러 케이스 테스트

### 1. 빈 텍스트

```bash
curl -X POST http://localhost:8000/api/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": ""}'
# 예상: 400 Bad Request
```

### 2. 너무 긴 텍스트

```bash
# 5000자 초과
curl -X POST http://localhost:8000/api/synthesize \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"$(python3 -c "print('가' * 5001)")\"}"
# 예상: 400 Bad Request, TextTooLongError
```

### 3. 잘못된 음성

```bash
curl -X POST http://localhost:8000/api/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "테스트", "voice": "INVALID"}'
# 예상: 400 Bad Request, InvalidVoiceError
```

### 4. 잘못된 언어

```bash
curl -X POST http://localhost:8000/api/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "테스트", "language": "xx"}'
# 예상: 400 Bad Request, InvalidLanguageError
```

### 5. 잘못된 모델

```bash
curl -X POST http://localhost:8000/api/synthesize \
  -H "Content-Type: application/json" \
  -d '{"text": "테스트", "model": "invalid"}'
# 예상: 422 Unprocessable Entity
```

### 6. 존재하지 않는 태스크

```bash
curl http://localhost:8000/api/status/nonexistent-task-id
# 예상: 404 Not Found
```

---

## 체크리스트

### 서버 시작

- [ ] 서버 정상 시작
- [ ] Health check 응답 정상
- [ ] 기본 모델 자동 로드

### 웹 UI

- [ ] 페이지 로드 정상
- [ ] 상태 표시등 동작
- [ ] 모델 선택 드롭다운
- [ ] 음성/언어 동적 업데이트
- [ ] 텍스트 입력 & 글자 수
- [ ] 옵션 조정 (속도, 품질, 포맷)
- [ ] 동기 합성 (짧은 텍스트)
- [ ] 비동기 합성 (긴 텍스트)
- [ ] 진행률 표시
- [ ] 오디오 재생
- [ ] 파일 다운로드
- [ ] 파일 업로드

### API

- [ ] GET /api/health
- [ ] GET /api/models
- [ ] GET /api/voices
- [ ] GET /api/voices?model=X
- [ ] GET /api/languages
- [ ] GET /api/languages?model=X
- [ ] GET /api/formats
- [ ] POST /api/synthesize (sync)
- [ ] POST /api/synthesize (async)
- [ ] POST /api/synthesize/file
- [ ] GET /api/status/{task_id}
- [ ] GET /api/download/{task_id}
- [ ] POST /api/models/{model}/load
- [ ] POST /api/models/{model}/unload

### 모델

- [ ] Supertonic 합성 정상
- [ ] 모든 음성 스타일 동작 (F1-F3, M1-M3)
- [ ] 모든 지원 언어 동작
- [ ] (선택) Qwen3 합성 정상
- [ ] (선택) Qwen3 추가 언어 동작

### 오디오 포맷

- [ ] WAV 출력 정상
- [ ] MP3 출력 정상 (FFmpeg 필요)
- [ ] MP3 비트레이트 옵션 동작

### 에러 처리

- [ ] 빈 텍스트 에러
- [ ] 긴 텍스트 에러
- [ ] 잘못된 음성 에러
- [ ] 잘못된 언어 에러
- [ ] 잘못된 모델 에러

---

## 문제 해결

### 서버 시작 실패

```bash
# 포트 사용 중
lsof -i :8000
kill -9 <PID>

# 모델 파일 없음
ls assets/onnx/  # 파일 확인
```

### MP3 변환 실패

```bash
# FFmpeg 설치 확인
which ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg
```

### Qwen3 로드 실패

**"No module named 'sox'" 에러**:
```bash
# SoX 바이너리 설치 필요 (Python 패키지 아님)
# Linux:
sudo apt-get install sox libsox-fmt-all

# macOS:
brew install sox

# 설치 확인:
sox --version
```

**CUDA 관련 에러**:
```bash
# CUDA 확인
python3 -c "import torch; print(torch.cuda.is_available())"

# CPU 모드 강제
TTS_FORCE_CPU=true uvicorn src.api.main:app --reload
```

**Invalid voice 에러**:
```bash
# 음성 이름은 대소문자 구분 필수
# 사용 가능: Ryan, Lucy, Sarah, Oliver, Emma, Alex, Bella, Charlie, Diana, Eric
# RYAN, ryan 등은 자동 정규화됨
```

### 메모리 부족

```bash
# Exclusive 모드 확인 (기본 활성화)
# 한 번에 하나의 모델만 로드됨

# 수동으로 모델 언로드
curl -X POST http://localhost:8000/api/models/qwen3/unload
```
