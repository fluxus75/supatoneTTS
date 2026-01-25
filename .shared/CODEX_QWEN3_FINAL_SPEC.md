# Qwen3 완전 로컬 로드 구현 명세 (Codex용)

**상태**: ADR-009 최종 확정
**변경일**: 2026-01-25
**담당**: Codex (구현)
**검토**: Claude (Architecture Authority)

---

## 1. 개요

**목표**: Qwen3-TTS 모델을 **완전 오프라인**에서 로드 (네트워크 불필요)

**핵심 전략**:
1. qwen-tts 패키지 설치 (의존성 + 커스텀 코드 소스)
2. 패키지 내부 Python 파일 5개 추출 → assets/qwen3에 배치
3. 커스텀 loader.py 작성 (로컬 모델 로드만)
4. 패키지는 설치 선택사항 (개발 시만)

**결과**: assets/qwen3_weights에 저장된 모델은 완전 로컬에서 로드 (HF 폴백 없음)

---

## 2. 의존성 준비

### 2.1 qwen-tts 패키지 설치

```bash
uv add qwen-tts
```

설치 위치 확인 (Codex가 나중에 파일 추출 시 필요):
```bash
python -c "import qwen_tts; import os; print(os.path.dirname(qwen_tts.__file__))"
```

예상 출력: `~/.local/share/uv/python-3.x/lib/python3.x/site-packages/qwen_tts`

---

## 3. 파일 추출 및 구조화

### 3.1 추출할 파일 목록 (순서대로!)

| # | 원본 파일 | 대상 경로 | 비고 |
|---|---------|---------|------|
| 1 | configuration_qwen3_tts.py | assets/qwen3/configuration.py | import 수정 불필요 |
| 2 | processing_qwen3_tts.py | assets/qwen3/processing.py | import 수정 불필요 |
| 3 | tokenizer_12hz/ (3 files) | assets/qwen3/codecs/tokenizer_12hz/ | 디렉토리 복사 |
| 4 | tokenizer_25hz/ (3 files) | assets/qwen3/codecs/tokenizer_25hz/ | 디렉토리 복사 |
| 5 | qwen3_tts_tokenizer.py | assets/qwen3/tokenizer.py | **import 수정 필요** |
| 6 | modeling_qwen3_tts.py | assets/qwen3/modeling.py | **import 수정 필요** |

### 3.2 디렉토리 구조 완성

```
assets/
├── qwen3/                          # 커스텀 코드 아카이브
│   ├── __init__.py                 # 새로 작성 (empty 또는 minimal imports)
│   ├── configuration.py            # extracted
│   ├── processing.py               # extracted
│   ├── modeling.py                 # extracted (import 수정)
│   ├── tokenizer.py                # extracted (import 수정)
│   ├── loader.py                   # NEW - 커스텀 작성 (250줄)
│   ├── codecs/
│   │   ├── __init__.py            # empty
│   │   ├── tokenizer_12hz/        # extracted
│   │   │   ├── __init__.py
│   │   │   ├── ...                # 3 files
│   │   └── tokenizer_25hz/        # extracted
│   │       ├── __init__.py
│   │       └── ...                # 3 files
│   └── README.md                  # 출처 안내 (선택)
│
└── qwen3_weights/                 # 모델 가중치 (로컬 캐시)
    ├── 12hz-base/
    │   ├── config.json
    │   ├── model.safetensors
    │   └── ...
    └── 12hz-custom-voice/         # 추가 모델 (선택)
```

---

## 4. Import 수정 사항

### 4.1 assets/qwen3/tokenizer.py

**찾기**: qwen3_tts_tokenizer.py 파일 안의 모든 import 문

**수정 규칙**:
```python
# FROM:
from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer
from qwen_tts.core.tokenizer_12hz import Qwen3TTSTokenizerV1Config

# TO:
from .tokenizer import Qwen3TTSTokenizer  # (if needed)
from .codecs.tokenizer_12hz import Qwen3TTSTokenizerV1Config
```

**주의**: 정확한 import 경로는 추출 후 파일 내용 확인 필요

### 4.2 assets/qwen3/modeling.py

**찾기**: modeling_qwen3_tts.py 파일 안의 모든 import 문

**수정 규칙**:
```python
# FROM:
from ...inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer
from .configuration_qwen3_tts import Qwen3TTSConfig

# TO:
from .tokenizer import Qwen3TTSTokenizer
from .configuration import Qwen3TTSConfig
```

---

## 5. 커스텀 Loader 작성 (assets/qwen3/loader.py)

### 5.1 핵심 기능

```python
"""Local-only loader for Qwen3-TTS model (no HuggingFace calls)."""

import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from .configuration import Qwen3TTSConfig
from .modeling import Qwen3TTSForConditionalGeneration
from .processing import Qwen3TTSProcessor


class LocalQwen3TTSLoader:
    """Load Qwen3-TTS model from local filesystem (completely offline)."""

    def __init__(self, local_weights_path: Path):
        """
        Args:
            local_weights_path: Directory containing model.safetensors, config.json, etc.
        """
        self.weights_path = Path(local_weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at {self.weights_path}. "
                f"Download with: python scripts/setup_qwen3.py"
            )

    def load_config(self) -> Qwen3TTSConfig:
        """Load model configuration from local JSON."""
        config_file = self.weights_path / "config.json"
        if not config_file.exists():
            raise FileNotFoundError(f"config.json not found at {config_file}")

        with open(config_file) as f:
            config_dict = json.load(f)

        return Qwen3TTSConfig(**config_dict)

    def load_model(self, device: str = "cpu") -> Qwen3TTSForConditionalGeneration:
        """Load model from local safetensors weights."""
        config = self.load_config()

        # Load from safetensors (no HuggingFace download)
        model = Qwen3TTSForConditionalGeneration(config)

        # Load weights from local file
        weights_file = self.weights_path / "model.safetensors"
        if weights_file.exists():
            from safetensors.torch import load_file
            state_dict = load_file(weights_file)
            model.load_state_dict(state_dict)
        else:
            # Fallback: look for pytorch_model.bin
            weights_file = self.weights_path / "pytorch_model.bin"
            if weights_file.exists():
                model.load_state_dict(torch.load(weights_file, map_location="cpu"))
            else:
                raise FileNotFoundError(
                    f"No model weights found at {self.weights_path}. "
                    f"Expected: model.safetensors or pytorch_model.bin"
                )

        model = model.to(device)
        return model

    def load_processor(self) -> Qwen3TTSProcessor:
        """Load processor from local config."""
        # Processor는 보통 config 기반으로 생성
        config = self.load_config()
        return Qwen3TTSProcessor(config)

    def load_tokenizer(self) -> Any:
        """Load tokenizer from local files."""
        # Qwen3는 SentencePiece tokenizer 사용
        tokenizer_file = self.weights_path / "tokenizer.model"
        if not tokenizer_file.exists():
            raise FileNotFoundError(f"tokenizer.model not found at {tokenizer_file}")

        # 또는 transformers AutoTokenizer로 로드
        return AutoTokenizer.from_pretrained(
            str(self.weights_path),
            local_files_only=True,  # 중요: 오프라인 모드
            trust_remote_code=False,  # 로컬 파일만 사용
        )
```

### 5.2 구현 노트

1. **trust_remote_code=False**: 로컬 파일만 로드 (보안)
2. **local_files_only=True**: HuggingFace 다운로드 시도 없음
3. **모델 가중치 형식**: safetensors 우선, pytorch_model.bin 폴백
4. **에러 메시지**: "assets/qwen3_weights에 모델 필요" 명시

---

## 6. src/model/adapters/qwen3.py 수정

### 6.1 새로운 _do_load 메서드

```python
def _do_load(self) -> None:
    """Load Qwen3-TTS from local extracted files (completely offline)."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "Qwen3 requires 'torch'. Install with: uv add torch"
        ) from exc

    try:
        from transformers import AutoTokenizer  # Required for tokenizer loading
    except ImportError as exc:
        raise ImportError(
            "Qwen3 requires 'transformers'. Install with: uv add transformers"
        ) from exc

    # Import local Qwen3 loader
    import sys
    qwen3_path = Path(__file__).parent.parent.parent / "assets" / "qwen3"
    if not qwen3_path.exists():
        raise FileNotFoundError(
            f"Qwen3 extracted code not found at {qwen3_path}. "
            f"Run: python scripts/setup_qwen3.py"
        )

    sys.path.insert(0, str(qwen3_path))
    try:
        from loader import LocalQwen3TTSLoader
    except ImportError as exc:
        raise ImportError(
            f"Failed to import Qwen3 loader from {qwen3_path}. "
            f"Ensure assets/qwen3/loader.py exists."
        ) from exc

    self._device = self._determine_device(torch)
    model_path = self._settings.qwen3_model_path  # assets/qwen3_weights/12hz-base

    try:
        loader = LocalQwen3TTSLoader(model_path)
        self._model = loader.load_model(device=self._device)
        self._processor = loader.load_processor()
        logger.info("Qwen3 model loaded from local filesystem on %s", self._device)
    except Exception as e:
        raise ModelError(
            f"Failed to load Qwen3 model from local path '{model_path}'. "
            f"Check: 1) Path exists, 2) Model weights present, "
            f"3) Run setup: python scripts/setup_qwen3.py. "
            f"Error: {e}",
            model_name="qwen3",
        ) from e
```

### 6.2 설정 업데이트 (src/config.py)

```python
# qwen3_model_path는 가중치 디렉토리를 가리킴
qwen3_model_path: Path = Path("assets/qwen3_weights/12hz-base")

# trust_remote_code는 더 이상 필요 없음 (삭제 가능)
# trust_remote_code: bool = False  # DELETE THIS
```

---

## 7. 초기 설정 스크립트 (선택사항)

### 7.1 scripts/setup_qwen3.py

모델 가중치를 다운로드하고 설정하는 일회성 스크립트:

```python
#!/usr/bin/env python3
"""Setup Qwen3-TTS: download weights and validate local installation."""

import shutil
from pathlib import Path

def setup_qwen3():
    """Download Qwen3 model weights and validate installation."""

    print("1. Checking qwen-tts package...")
    try:
        from qwen_tts import Qwen3TTSModel
    except ImportError:
        print("ERROR: qwen-tts not installed. Run: uv add qwen-tts")
        return False

    print("2. Checking local Qwen3 code extraction...")
    qwen3_code_path = Path("assets/qwen3")
    if not (qwen3_code_path / "loader.py").exists():
        print(f"ERROR: assets/qwen3/loader.py not found")
        return False

    print("3. Downloading model weights (first time only)...")
    output_dir = Path("assets/qwen3_weights/12hz-base")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    if output_dir.exists():
        print(f"Model already exists at {output_dir}")
    else:
        try:
            # Use qwen-tts to download and cache model
            model_name = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
            print(f"Downloading {model_name}...")
            model = Qwen3TTSModel.from_pretrained(model_name)

            # Move model files to local directory (if needed)
            print(f"Saving model to {output_dir}...")
            # Actual implementation depends on qwen-tts API

        except Exception as e:
            print(f"ERROR: Failed to download model. {e}")
            return False

    print("4. Validating installation...")
    try:
        from assets.qwen3.loader import LocalQwen3TTSLoader
        loader = LocalQwen3TTSLoader(output_dir)
        config = loader.load_config()
        print(f"✓ Config loaded: {config.model_type}")
    except Exception as e:
        print(f"ERROR: Validation failed. {e}")
        return False

    print("✓ Setup complete! Qwen3 ready for offline use.")
    return True

if __name__ == "__main__":
    import sys
    sys.exit(0 if setup_qwen3() else 1)
```

---

## 8. 테스트 계획

### 8.1 단위 테스트 (tests/test_qwen3_loader.py)

```python
def test_local_loader_loads_config():
    """Test LocalQwen3TTSLoader loads config.json correctly."""
    loader = LocalQwen3TTSLoader(Path("assets/qwen3_weights/12hz-base"))
    config = loader.load_config()
    assert config.model_type == "qwen3_tts"

def test_local_loader_loads_model():
    """Test LocalQwen3TTSLoader loads model weights."""
    loader = LocalQwen3TTSLoader(Path("assets/qwen3_weights/12hz-base"))
    model = loader.load_model(device="cpu")
    assert model is not None

def test_no_huggingface_calls():
    """Verify model loading makes NO network calls."""
    # Run with network disabled or monitor network calls
    # Should complete successfully offline
    pass
```

### 8.2 통합 테스트

- [ ] POST /api/tts: qwen3 모델로 TTS 요청
- [ ] /api/models: qwen3 모델 표시
- [ ] 네트워크 비활성화 상태에서 정상 동작

---

## 9. 배포 체크리스트

### 9.1 개발 단계
- [ ] `uv add qwen-tts` (의존성 설치)
- [ ] qwen-tts 패키지에서 6개 파일 추출 완료
- [ ] import 경로 수정 확인 (tokenizer.py, modeling.py)
- [ ] assets/qwen3/loader.py 작성 완료
- [ ] src/model/adapters/qwen3.py 업데이트
- [ ] src/config.py qwen3_model_path 설정
- [ ] 모든 테스트 통과

### 9.2 배포 전
- [ ] `python scripts/setup_qwen3.py` 실행 (모델 가중치 다운로드)
- [ ] assets/qwen3_weights 폴더 확인
- [ ] 네트워크 비활성화 상태에서 테스트
- [ ] (선택) qwen-tts 패키지 제거 (이제 불필요)

### 9.3 배포 후
- [ ] Qwen3 모델 로드 테스트
- [ ] 음성 합성 기능 확인
- [ ] 완전 오프라인 모드 작동 확인

---

## 10. 구현 순서

1. **의존성 추가**
   - `uv add qwen-tts`

2. **파일 추출 및 구조화**
   - 6개 파일 추출 (순서: configuration → processing → codecs → tokenizer → modeling)
   - 디렉토리 구조 생성

3. **Import 수정**
   - tokenizer.py, modeling.py 내 import 경로 조정

4. **커스텀 Loader 작성**
   - assets/qwen3/loader.py 구현

5. **어댑터 수정**
   - src/model/adapters/qwen3.py _do_load 메서드 구현
   - src/config.py qwen3_model_path 업데이트

6. **초기 설정 스크립트 (선택)**
   - scripts/setup_qwen3.py 작성

7. **테스트 검증**
   - 단위/통합 테스트 작성 및 실행

8. **커밋 및 PR**
   - 상세한 commit message (ADR-009 참조)

---

## 11. 주의사항

1. **Import 경로**: 추출 후 정확한 import 문 확인 필수
   - qwen-tts 소스 코드에서 실제 경로 복사

2. **모델 가중치 형식**: safetensors vs pytorch_model.bin
   - 두 가지 형식 모두 지원하도록 구현

3. **네트워크 검증**: 설정 완료 후 오프라인 모드 테스트
   - 네트워크 비활성화 상태에서 정상 동작 확인

4. **Transformers 버전**: 4.57.6 이상 필수
   - 자동으로 지정되지만 명시적 확인 권장

---

## 12. 참고 자료

- ADR-009: 아키텍처 결정 문서
- [qwen-tts GitHub](https://github.com/QwenLM/Qwen3-TTS)
- [Qwen3-TTS 모델 카드](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base)

---

## 연락처

구현 중 문제 발생 시:
1. 정확한 에러 메시지 제공
2. 어느 단계에서 실패했는지 명시
3. qwen-tts 패키지의 실제 파일 구조 공유 (import 경로 확인용)

아키텍처 변경이 필요하면 Claude (Architecture Authority)에 상담하세요.
