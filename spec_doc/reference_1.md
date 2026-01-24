# Supertonic-2 TTS 서비스 개발 참조 문서

## 개요

이 문서는 Supertonic-2 모델을 사용하여 사용자가 원하는 문장을 6가지 음성 중 선택하여 생성하는 TTS 서비스를 개발하기 위한 참조 가이드입니다.

**현재 상태**: 개발 계획 단계 (실제 개발 전)
**마지막 업데이트**: 2026년 1월 22일

---

## 목차

1. [프로젝트 개요](#프로젝트-개요)
2. [기술 스택](#기술-스택)
3. [핵심 구성 요소](#핵심-구성-요소)
4. [음성 스타일 (Voice Styles)](#음성-스타일-voice-styles)
5. [개발 단계별 구현 계획](#개발-단계별-구현-계획)
6. [API 설계](#api-설계)
7. [코드 예제](#코드-예제)
8. [배포 고려사항](#배포-고려사항)
9. [라이선스 및 규정 준수](#라이선스-및-규정-준수)
10. [참고 자료](#참고-자료)

---

## 프로젝트 개요

### 서비스 목표

- 사용자가 텍스트 입력
- 6가지 음성 스타일 중 선택 (남성 3종: M1-M3, 여성 3종: F1-F3)
- 선택한 음성으로 TTS 생성
- 생성된 음성 파일(WAV) 반환

### 주요 특징

| 항목         | 상세                                             |
| ---------- | ---------------------------------------------- |
| **모델**     | Supertonic-2 (ONNX Runtime)                    |
| **라이선스**   | Open RAIL-M                                    |
| **음성 선택지** | 6가지 (M1, M2, M3, F1, F2, F3)                   |
| **지원 언어**  | 영어(en), 한국어(ko), 스페인어(es), 포르투갈어(pt), 프랑스어(fr) |
| **출력 형식**  | WAV (16-bit, 샘플레이트 24kHz)                      |
| **추론 속도**  | M4 Pro CPU 기준 ~1,048 chars/sec (기본 2-step 설정)  |

---

## 기술 스택

### 백엔드

- **Python 3.8+**: 주요 개발 언어
- **ONNX Runtime**: 모델 추론 엔진
- **FastAPI 또는 Flask**: REST API 프레임워크
- **Soundfile (librosa)**: 오디오 처리 라이브러리

### 모델 및 자산

- **Supertone/supertonic-2** (Hugging Face Hub)
  - ONNX 모델 파일들
  - 음성 스타일 JSON 파일 (6개)
  - 토크나이저 및 설정 파일

### 선택사항 (추천)

- **Docker**: 컨테이너화 및 배포
- **PostgreSQL 또는 SQLite**: 사용자 요청 로그 저장
- **Redis**: 대기열 관리 및 캐싱
- **AWS S3 또는 GCP Cloud Storage**: 생성된 오디오 저장

---

## 핵심 구성 요소

### 1. 모델 로더 (Model Loader)
```
목적: ONNX 모델과 음성 스타일 초기화
위치: /src/model/supertonic_loader.py
```

**주요 기능**:
- ONNX 모델 로드
- 음성 스타일 JSON 파일 파싱
- 언어 설정 초기화

### 2. TTS 엔진 (TTS Engine)
```
목적: 텍스트를 음성으로 변환
위치: /src/tts/supertonic_engine.py
```

**주요 기능**:
- 텍스트 전처리 (정규화, 특수문자 처리)
- 추론 (inference)
- 오디오 생성 및 후처리

### 3. API 서버 (API Server)
```
목적: HTTP 요청 처리 및 응답
위치: /src/api/main.py
```

**주요 엔드포인트**:
- `POST /synthesize`: TTS 생성 요청
- `GET /voices`: 사용 가능한 음성 목록
- `GET /languages`: 지원 언어 목록
- `GET /status`: 서버 상태 확인

### 4. 데이터베이스 (Database)
```
목적: 사용자 요청 이력 저장
위치: /src/database/models.py
```

**저장 정보**:
- 사용자 정보
- 요청 텍스트 및 음성 선택
- 생성된 파일 경로
- 생성 시간 및 상태

---

## 음성 스타일 (Voice Styles)

### 사용 가능한 6가지 음성

#### 남성 음성 (Male Voices)

| 코드 | 파일 경로 | 특징 |
|------|---------|------|
| M1 | `assets/voice_styles/M1.json` | 표준 남성 음성 (기본) |
| M2 | `assets/voice_styles/M2.json` | 더 낮은 음역의 남성 음성 |
| M3 | `assets/voice_styles/M3.json` | 더 높은 음역의 남성 음성 |

#### 여성 음성 (Female Voices)

| 코드 | 파일 경로 | 특징 |
|------|---------|------|
| F1 | `assets/voice_styles/F1.json` | 표준 여성 음성 |
| F2 | `assets/voice_styles/F2.json` | 더 낮은 음역의 여성 음성 |
| F3 | `assets/voice_styles/F3.json` | 더 높은 음역의 여성 음성 |

### 음성 스타일 JSON 구조

각 `*.json` 파일은 다음과 같은 구조:
```json
{
  "speaker_id": 0,
  "pitch": 1.0,
  "style_vector": [...],
  "metadata": {
    "name": "M1",
    "gender": "male",
    "language": "multilingual"
  }
}
```

### 음성 선택 전략

프론트엔드에서 사용자가 다음과 같이 선택:
```
┌─────────────────────────────────┐
│  선택 가능한 음성               │
├─────────────────────────────────┤
│ ○ M1 - Standard Male            │
│ ○ M2 - Deep Male                │
│ ○ M3 - High Male                │
│ ○ F1 - Standard Female          │
│ ○ F2 - Deep Female              │
│ ○ F3 - High Female              │
└─────────────────────────────────┘
```

---

## 개발 단계별 구현 계획

### Phase 1: 기초 개발 (1-2주)

#### 1.1 프로젝트 구조 설정
```
supertonic-tts-service/
├── assets/
│   ├── onnx/                    # ONNX 모델 파일들
│   └── voice_styles/            # 음성 스타일 JSON
├── src/
│   ├── __init__.py
│   ├── model/
│   │   ├── __init__.py
│   │   └── loader.py            # 모델 로더
│   ├── tts/
│   │   ├── __init__.py
│   │   └── engine.py            # TTS 엔진
│   ├── api/
│   │   ├── __init__.py
│   │   └── main.py              # FastAPI 앱
│   ├── database/
│   │   ├── __init__.py
│   │   └── models.py            # DB 스키마
│   └── utils/
│       ├── __init__.py
│       └── helpers.py           # 유틸리티 함수
├── tests/
│   ├── __init__.py
│   ├── test_model.py
│   ├── test_api.py
│   └── test_tts.py
├── requirements.txt
├── docker-compose.yml
├── Dockerfile
└── README.md
```

#### 1.2 의존성 설치
```bash
# requirements.txt
fastapi==0.104.1
uvicorn==0.24.0
python-multipart==0.0.6
onnxruntime==1.17.0
soundfile==0.12.1
numpy==1.24.3
torch==2.0.1  # (필요시)
pydantic==2.4.2
sqlalchemy==2.0.23
```

#### 1.3 모델 다운로드
```bash
# 모델 다운로드 스크립트
git lfs install
git clone https://huggingface.co/Supertone/supertonic-2 assets/
```

### Phase 2: 모델 통합 (1주)

#### 2.1 모델 로더 구현
```python
# src/model/loader.py
import json
from pathlib import Path
import onnxruntime as ort

class SupertonicModelLoader:
    def __init__(self, onnx_dir: str):
        self.onnx_dir = Path(onnx_dir)
        self.session = None
        self.voice_styles = {}
        
    def load_model(self, use_gpu: bool = False):
        """ONNX 모델 로드"""
        model_path = self.onnx_dir / "model.onnx"
        providers = ['CUDAExecutionProvider'] if use_gpu else ['CPUExecutionProvider']
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        
    def load_voice_styles(self, voice_dir: str = "assets/voice_styles"):
        """음성 스타일 JSON 로드"""
        voice_path = Path(voice_dir)
        for json_file in voice_path.glob("*.json"):
            voice_name = json_file.stem
            with open(json_file) as f:
                self.voice_styles[voice_name] = json.load(f)
```

#### 2.2 TTS 엔진 구현
```python
# src/tts/engine.py
import numpy as np
import soundfile as sf
from typing import Tuple

class SupertonicTTSEngine:
    def __init__(self, model_loader):
        self.model = model_loader
        self.sample_rate = 24000
        
    def synthesize(
        self, 
        text: str, 
        voice_style: str, 
        language: str = "en",
        speed: float = 1.05,
        total_steps: int = 5
    ) -> Tuple[np.ndarray, float]:
        """
        텍스트를 음성으로 변환
        
        Args:
            text: 합성할 텍스트
            voice_style: 음성 스타일 (M1-M3, F1-F3)
            language: 언어 코드
            speed: 음성 속도 (1.0 = 정상속도)
            total_steps: 디노이징 단계 (높을수록 품질 향상)
            
        Returns:
            (오디오 배열, 길이)
        """
        # 1. 텍스트 전처리
        processed_text = self._preprocess_text(text, language)
        
        # 2. 음성 스타일 로드
        style_config = self.model.voice_styles[voice_style]
        
        # 3. 모델 추론
        audio = self._infer(processed_text, style_config, total_steps, speed)
        
        # 4. 오디오 길이 계산
        duration = len(audio) / self.sample_rate
        
        return audio, duration
    
    def _preprocess_text(self, text: str, language: str) -> str:
        """텍스트 정규화"""
        # 숫자, 통화, 날짜 등 처리
        # 특수문자 제거
        # 언어별 전처리
        return text
    
    def _infer(self, text: str, style: dict, steps: int, speed: float) -> np.ndarray:
        """모델 추론"""
        # ONNX Runtime을 통한 추론
        # 반환: 오디오 배열 (numpy.ndarray)
        pass
```

### Phase 3: API 개발 (1-2주)

#### 3.1 FastAPI 앱 구현
```python
# src/api/main.py
from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from fastapi.responses import FileResponse
from pydantic import BaseModel
import io
import soundfile as sf

app = FastAPI(title="Supertonic TTS Service")

# 의존성
from src.model.loader import SupertonicModelLoader
from src.tts.engine import SupertonicTTSEngine

model_loader = SupertonicModelLoader("assets/onnx")
model_loader.load_model()
tts_engine = SupertonicTTSEngine(model_loader)

# 요청/응답 모델
class SynthesizeRequest(BaseModel):
    text: str
    voice_style: str  # M1-M3, F1-F3
    language: str = "en"
    speed: float = 1.05

class VoiceInfo(BaseModel):
    code: str
    name: str
    gender: str

# 엔드포인트
@app.get("/health")
async def health_check():
    """헬스 체크"""
    return {"status": "ok"}

@app.get("/voices", response_model=list[VoiceInfo])
async def get_available_voices():
    """사용 가능한 음성 목록"""
    voices = [
        {"code": "M1", "name": "Standard Male", "gender": "male"},
        {"code": "M2", "name": "Deep Male", "gender": "male"},
        {"code": "M3", "name": "High Male", "gender": "male"},
        {"code": "F1", "name": "Standard Female", "gender": "female"},
        {"code": "F2", "name": "Deep Female", "gender": "female"},
        {"code": "F3", "name": "High Female", "gender": "female"},
    ]
    return voices

@app.get("/languages")
async def get_supported_languages():
    """지원 언어 목록"""
    return {
        "supported": ["en", "ko", "es", "pt", "fr"],
        "default": "en"
    }

@app.post("/synthesize")
async def synthesize(request: SynthesizeRequest):
    """TTS 합성"""
    try:
        # 입력 검증
        if request.voice_style not in ["M1", "M2", "M3", "F1", "F2", "F3"]:
            raise HTTPException(status_code=400, detail="Invalid voice style")
        
        if request.language not in ["en", "ko", "es", "pt", "fr"]:
            raise HTTPException(status_code=400, detail="Unsupported language")
        
        if not request.text or len(request.text) == 0:
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        # TTS 합성
        audio, duration = tts_engine.synthesize(
            text=request.text,
            voice_style=request.voice_style,
            language=request.language,
            speed=request.speed
        )
        
        # 오디오를 바이너리로 변환
        audio_buffer = io.BytesIO()
        sf.write(audio_buffer, audio, tts_engine.sample_rate, format='WAV')
        audio_buffer.seek(0)
        
        return {
            "status": "success",
            "duration": duration,
            "voice_style": request.voice_style,
            "language": request.language,
            "audio_base64": base64.b64encode(audio_buffer.getvalue()).decode()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 실행
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

#### 3.2 요청 예제
```bash
# cURL
curl -X POST "http://localhost:8000/synthesize" \\
  -H "Content-Type: application/json" \\
  -d '{
    "text": "Hello, this is a test message.",
    "voice_style": "M1",
    "language": "en",
    "speed": 1.05
  }'
```

### Phase 4: 프론트엔드 개발 (1-2주)

#### 4.1 웹 UI (HTML/React)
```html
<!DOCTYPE html>
<html>
<head>
    <title>Supertonic TTS</title>
    <style>
        body { font-family: Arial; max-width: 600px; margin: 50px auto; }
        textarea { width: 100%; height: 100px; }
        select { width: 100%; padding: 10px; margin: 10px 0; }
        button { padding: 10px 20px; cursor: pointer; }
        audio { width: 100%; margin-top: 20px; }
    </style>
</head>
<body>
    <h1>🎤 Supertonic TTS Service</h1>
    
    <div>
        <h3>1. 텍스트 입력</h3>
        <textarea id="textInput" placeholder="합성할 텍스트를 입력하세요..."></textarea>
    </div>
    
    <div>
        <h3>2. 음성 선택</h3>
        <select id="voiceSelect">
            <option value="M1">M1 - Standard Male</option>
            <option value="M2">M2 - Deep Male</option>
            <option value="M3">M3 - High Male</option>
            <option value="F1">F1 - Standard Female</option>
            <option value="F2">F2 - Deep Female</option>
            <option value="F3">F3 - High Female</option>
        </select>
    </div>
    
    <div>
        <h3>3. 언어 선택</h3>
        <select id="languageSelect">
            <option value="en">English</option>
            <option value="ko">Korean</option>
            <option value="es">Spanish</option>
            <option value="pt">Portuguese</option>
            <option value="fr">French</option>
        </select>
    </div>
    
    <button onclick="synthesize()">🎵 합성하기</button>
    
    <div id="result"></div>
    <audio id="audioPlayer" controls></audio>
    
    <script>
        async function synthesize() {
            const text = document.getElementById('textInput').value;
            const voice = document.getElementById('voiceSelect').value;
            const language = document.getElementById('languageSelect').value;
            
            if (!text) {
                alert('텍스트를 입력하세요.');
                return;
            }
            
            const response = await fetch('http://localhost:8000/synthesize', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    text: text,
                    voice_style: voice,
                    language: language
                })
            });
            
            const data = await response.json();
            if (data.status === 'success') {
                const audioBuffer = Uint8Array.from(atob(data.audio_base64), c => c.charCodeAt(0));
                const blob = new Blob([audioBuffer], { type: 'audio/wav' });
                const url = URL.createObjectURL(blob);
                document.getElementById('audioPlayer').src = url;
                document.getElementById('result').innerHTML = 
                    `<p>✅ 합성 완료! (${data.duration.toFixed(2)}초)</p>`;
            } else {
                alert('오류: ' + data.error);
            }
        }
    </script>
</body>
</html>
```

### Phase 5: 테스트 및 최적화 (1주)

#### 5.1 유닛 테스트
```python
# tests/test_tts.py
import pytest
from src.tts.engine import SupertonicTTSEngine
from src.model.loader import SupertonicModelLoader

@pytest.fixture
def tts_engine():
    loader = SupertonicModelLoader("assets/onnx")
    loader.load_model()
    return SupertonicTTSEngine(loader)

def test_synthesize_basic(tts_engine):
    """기본 합성 테스트"""
    audio, duration = tts_engine.synthesize(
        text="Hello world",
        voice_style="M1",
        language="en"
    )
    
    assert audio is not None
    assert duration > 0
    assert len(audio) > 0

def test_voice_styles(tts_engine):
    """모든 음성 스타일 테스트"""
    for voice in ["M1", "M2", "M3", "F1", "F2", "F3"]:
        audio, duration = tts_engine.synthesize(
            text="Test",
            voice_style=voice,
            language="en"
        )
        assert audio is not None
```

### Phase 6: 배포 (1주)

#### 6.1 Docker 설정
```dockerfile
# Dockerfile
FROM python:3.12-slim

WORKDIR /app

# uv 설치
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

# 프로젝트 파일 복사
COPY . .

# 의존성 설치
RUN ~/.local/bin/uv sync --frozen

# 포트 노출
EXPOSE 8000

# 실행
CMD [".venv/bin/python", "-m", "src.api.main"]
```

#### 6.2 배포 환경 고려사항

- **클라우드 플랫폼**: AWS (EC2, Lambda), Google Cloud, Azure
- **컨테이너 오케스트레이션**: Kubernetes, Docker Swarm
- **모니터링**: Prometheus, Grafana
- **로깅**: ELK Stack, CloudWatch

---

## API 설계

### 기본 엔드포인트

| 메서드 | 경로 | 설명 |
|--------|------|------|
| POST | `/synthesize` | TTS 합성 요청 |
| GET | `/voices` | 사용 가능한 음성 목록 |
| GET | `/languages` | 지원 언어 목록 |
| GET | `/health` | 서버 상태 확인 |
| GET | `/status` | 상세 상태 정보 |

### 요청/응답 형식

#### `POST /synthesize`

**요청**:
```json
{
  "text": "합성할 텍스트",
  "voice_style": "M1",
  "language": "en",
  "speed": 1.05
}
```

**응답 (성공)**:
```json
{
  "status": "success",
  "duration": 2.34,
  "voice_style": "M1",
  "language": "en",
  "audio_base64": "UklGRiYAAABXQVZFZm10IBAAAA..."
}
```

**응답 (실패)**:
```json
{
  "status": "error",
  "error": "Invalid voice style",
  "code": 400
}
```

---

## 코드 예제

### 예제 1: Python 클라이언트
```python
import requests
import base64

def synthesize_speech(text, voice_style, language="en"):
    """TTS 합성"""
    url = "http://localhost:8000/synthesize"
    
    payload = {
        "text": text,
        "voice_style": voice_style,
        "language": language,
        "speed": 1.05
    }
    
    response = requests.post(url, json=payload)
    data = response.json()
    
    if data['status'] == 'success':
        # 오디오 파일 저장
        audio_data = base64.b64decode(data['audio_base64'])
        with open(f"output_{voice_style}.wav", "wb") as f:
            f.write(audio_data)
        print(f"✅ 합성 완료: {data['duration']:.2f}초")
    else:
        print(f"❌ 오류: {data['error']}")

# 사용 예제
synthesize_speech("Hello, world!", "M1", "en")
synthesize_speech("안녕하세요.", "F2", "ko")
```

### 예제 2: JavaScript 클라이언트
```javascript
async function synthesizeSpeech(text, voiceStyle, language = 'en') {
  try {
    const response = await fetch('http://localhost:8000/synthesize', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        text: text,
        voice_style: voiceStyle,
        language: language,
        speed: 1.05
      })
    });
    
    const data = await response.json();
    
    if (data.status === 'success') {
      // 오디오 재생
      const binaryString = atob(data.audio_base64);
      const bytes = new Uint8Array(binaryString.length);
      for (let i = 0; i < binaryString.length; i++) {
        bytes[i] = binaryString.charCodeAt(i);
      }
      
      const blob = new Blob([bytes], { type: 'audio/wav' });
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      audio.play();
    } else {
      console.error('Error:', data.error);
    }
  } catch (error) {
    console.error('Request failed:', error);
  }
}

// 사용 예제
synthesizeSpeech('Hello, world!', 'M1', 'en');
```

### 예제 3: cURL
```bash
# 기본 합성
curl -X POST http://localhost:8000/synthesize \\
  -H "Content-Type: application/json" \\
  -d '{
    "text": "Hello, this is Supertonic TTS.",
    "voice_style": "M1",
    "language": "en"
  }' \\
  > response.json

# 응답에서 오디오 추출
jq -r '.audio_base64' response.json | base64 -d > output.wav
```

---

## 배포 고려사항

### 성능 최적화

| 항목 | 전략 |
|------|------|
| **모델 캐싱** | ONNX 모델을 메모리에 로드하여 유지 |
| **배치 처리** | 여러 요청을 한 번에 처리 |
| **GPU 활용** | CUDA 또는 TensorRT로 추론 가속 |
| **응답 압축** | Gzip 압축으로 네트워크 비용 절감 |
| **CDN 활용** | 생성된 오디오를 CDN으로 배포 |

### 확장성
```
사용자 요청 → Load Balancer → API 서버 (다중 인스턴스)
                                    ↓
                            Task Queue (Redis)
                                    ↓
                            Worker Pool (병렬 처리)
                                    ↓
                            Storage (S3/GCS)
```

### 모니터링
```python
# 모니터링할 메트릭
- 평균 응답 시간 (Response Time)
- 초당 처리 요청 수 (Throughput)
- GPU 메모리 사용량
- 오류율 (Error Rate)
- 동시 사용자 수 (Concurrent Users)
```

---

## 라이선스 및 규정 준수

### RAIL-M 라이선스 준수 사항

**✅ 필수 조치**:
- 모든 배포 버전에서 RAIL-M 라이선스 포함
- 생성된 음성이 머신 생성임을 명확히 표시
- 사용 제한 사항 명시 (Attachment A)

**❌ 금지 사항**:
- 거짓된 정보 생성/배포
- 미성년자 착취 목적 사용
- 개인정보 악용
- 법적 보호 카테고리 기반 차별
- 의료 조언 제공
- 범죄 예측 용도 사용

### 고지 사항
```html
<!-- 필수 고지 -->
<p>⚠️ 이 음성은 인공지능으로 생성된 합성 음성입니다.</p>
<p>본 서비스는 Open RAIL-M 라이선스를 따릅니다.</p>
```

---

## 참고 자료

### 공식 문서

- [Supertonic GitHub Repository](https://github.com/supertone-inc/supertonic)
- [Hugging Face Model Card](https://huggingface.co/Supertone/supertonic-2)
- [RAIL-M License](https://huggingface.co/Supertone/supertonic-2/blob/main/LICENSE)

### 기술 문서

- [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Soundfile Documentation](https://python-soundfile.readthedocs.io/)

### 참고 논문

- [SupertonicTTS: Towards Highly Efficient and Streamlined Text-to-Speech System](https://arxiv.org/abs/2503.23108)
- [Length-Aware RoPE for Text-Speech Alignment](https://arxiv.org/abs/2509.11084)

### 커뮤니티

- [Supertone Discord](https://discord.gg/supertone)
- [Hugging Face Discussions](https://huggingface.co/Supertone/supertonic-2/discussions)

---

## 체크리스트

### 개발 전 확인사항

- [ ] Python 3.8+ 설치 확인
- [ ] Git LFS 설치 확인
- [ ] Supertone/supertonic-2 모델 다운로드 완료
- [ ] ONNX Runtime 설치 확인
- [ ] 필수 라이브러리 설치

### 배포 전 확인사항

- [ ] 모든 엔드포인트 테스트 완료
- [ ] 모든 음성 스타일 동작 확인
- [ ] 모든 언어 지원 확인
- [ ] 오류 처리 로직 검증
- [ ] 성능 테스트 (부하 테스트) 완료
- [ ] 보안 검토 완료
- [ ] RAIL-M 라이선스 고지 포함
- [ ] Docker 이미지 빌드 및 테스트
- [ ] 배포 환경 설정 완료

---

## FAQ

**Q: 모든 사용자의 요청을 기록하나요?**  
A: 선택사항이지만, 안정성과 분석을 위해 기본 정보 (타임스탬프, 음성 선택, 오류 여부)를 저장하길 권장합니다.

**Q: 생성된 오디오의 저작권은?**  
A: RAIL-M 라이선스상 라이선서는 생성된 출력물에 대한 권리를 주장하지 않습니다. 사용자가 책임집니다.

**Q: 커스텀 음성을 추가할 수 있나요?**  
A: 오픈소스 버전에서는 불가능하며, Supertone의 Voice Builder 서비스를 사용해야 합니다.

**Q: 배포하기에 좋은 클라우드는?**  
A: AWS (EC2/SageMaker), Google Cloud (Compute Engine/Vertex AI), Azure (VMs) 모두 가능합니다.

---

**문서 버전**: 1.0  
**마지막 업데이트**: 2026년 1월 22일  
**관리자**: [프로젝트 담당자]