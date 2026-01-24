# Multi-TTS Model Support Implementation Plan (plan_2)

## 개요

supatoneTTS 프로젝트에 Qwen3-TTS 모델을 추가하여 사용자가 Supertonic과 Qwen3 중 선택할 수 있도록 합니다.

**목표**:
- 사용자가 supertonic과 qwen3 중 선택 가능
- 선택된 모델에 따라 화자/언어 등 설정 동적 변경
- 내부 구현 추상화로 서비스 레이어 변경 최소화
- 추후 다른 TTS 모델 추가 용이
- 웹 UI에 모델 선택 드롭다운 추가

**선택된 옵션**:
- Qwen3 모델 변형: **Base** (음성 클로닝 지원)
- GPU 환경: **6GB GPU** (0.6B-Base 모델 권장)
- 웹 UI: **모델 선택 드롭다운 추가**

> **참고**: 6GB GPU에서는 1.7B 모델이 메모리 부족할 수 있으므로 0.6B-Base 모델을 기본 제공합니다.

---

## Current vs New Architecture

| 항목 | 현재 (Supertonic) | 새로 추가 (Qwen3-TTS) |
|------|------------------|---------------------|
| **모델 형식** | ONNX (CPU) | PyTorch (GPU) |
| **프레임워크** | onnxruntime | transformers |
| **메모리** | ~500MB | 8-12GB GPU VRAM |
| **지원 언어** | 5개 (ko,en,es,pt,fr) | 10개 (+zh,ja,de,ru,it) |
| **음성 스타일** | F1-F5, M1-M5 (JSON) | 음성 클로닝, 프리미엄 음성 |
| **샘플레이트** | 44100Hz | 24000Hz |

---

## 구조 변경 (After)

```
supatoneTTS/
├── src/
│   ├── model/
│   │   ├── __init__.py           # 기존 + 새 export 추가
│   │   ├── loader.py             # 기존 (Supertonic 전용, 유지)
│   │   ├── onnx_tts.py           # 기존 (변경 없음)
│   │   ├── interfaces.py         # ✨ 신규: 추상 인터페이스
│   │   ├── registry.py           # ✨ 신규: 모델 레지스트리
│   │   └── adapters/             # ✨ 신규: 어댑터 패키지
│   │       ├── __init__.py
│   │       ├── base.py           # BaseTTSAdapter 추상 클래스
│   │       ├── supertonic.py     # Supertonic 어댑터
│   │       └── qwen3.py          # Qwen3 어댑터
│   ├── tts/
│   │   ├── engine.py             # 🔄 수정: 레지스트리 사용
│   │   └── batch.py              # 🔄 수정: model 파라미터 추가
│   ├── api/
│   │   ├── main.py               # 🔄 수정: 새 엔드포인트 추가
│   │   └── schemas.py            # 🔄 수정: model 필드 추가
│   └── config.py                 # 🔄 수정: 멀티 모델 설정
├── static/
│   ├── index.html                # 🔄 수정: 모델 선택 UI
│   ├── app.js                    # 🔄 수정: 동적 옵션 업데이트
│   └── styles.css                # 🔄 수정: 새 UI 스타일
├── assets/
│   ├── onnx/                     # 기존 Supertonic 모델
│   ├── voice_styles/             # 기존 음성 스타일
│   └── qwen3/                    # ✨ 신규: Qwen3 모델 (선택적)
└── tests/
    ├── test_interfaces.py        # ✨ 신규
    ├── test_adapters.py          # ✨ 신규
    ├── test_registry.py          # ✨ 신규
    └── test_api_multimodel.py    # ✨ 신규
```

---

## Implementation Phases

### Phase 1: Abstract Interface Layer

**목표**: 모든 TTS 모델의 공통 인터페이스 정의

**새 파일**: `src/model/interfaces.py`

```python
"""TTS 모델 추상 인터페이스 정의.

모든 TTS 어댑터가 구현해야 하는 Protocol과 데이터 클래스를 정의합니다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


class ModelType(str, Enum):
    """지원하는 TTS 모델 타입."""

    SUPERTONIC = "supertonic"
    QWEN3 = "qwen3"


@dataclass(frozen=True)
class ModelCapabilities:
    """모델의 기능 및 제약 정보.

    Attributes:
        model_type: 모델 타입 식별자.
        supported_languages: 지원하는 언어 코드 튜플.
        supported_voices: 지원하는 음성 ID 튜플.
        supports_voice_cloning: 음성 클로닝 지원 여부.
        requires_gpu: GPU 필수 여부.
        sample_rate: 출력 오디오 샘플레이트 (Hz).
        max_text_length: 최대 텍스트 길이 (문자 수).
    """

    model_type: ModelType
    supported_languages: tuple[str, ...]
    supported_voices: tuple[str, ...]
    supports_voice_cloning: bool
    requires_gpu: bool
    sample_rate: int
    max_text_length: int = 5000


@dataclass(frozen=True)
class VoiceConfig:
    """음성 설정 정보.

    Attributes:
        voice_id: 음성 식별자 (예: "F1", "Ryan").
        display_name: UI에 표시할 이름.
        reference_audio_path: 음성 클로닝용 참조 오디오 경로 (선택).
        reference_text: 참조 오디오의 텍스트 (선택).
        voice_description: 음성 설명 (Qwen3 VoiceDesign용, 선택).
    """

    voice_id: str
    display_name: str
    reference_audio_path: Path | None = None
    reference_text: str | None = None
    voice_description: str | None = None


@dataclass(frozen=True)
class SynthesisParams:
    """합성 요청 파라미터.

    Attributes:
        text: 합성할 텍스트.
        language: 언어 코드 (예: "ko", "en").
        voice: 음성 설정.
        speed: 속도 배율 (0.5-2.0).
        quality_steps: 품질 단계 (Supertonic: 2-15, Qwen3: 무시).
    """

    text: str
    language: str
    voice: VoiceConfig
    speed: float = 1.0
    quality_steps: int = 5


@dataclass(frozen=True)
class SynthesisOutput:
    """합성 결과.

    Attributes:
        audio_data: 오디오 데이터 (float32, 1D array).
        sample_rate: 샘플레이트 (Hz).
        duration_seconds: 오디오 길이 (초).
    """

    audio_data: NDArray[np.float32]
    sample_rate: int
    duration_seconds: float


@runtime_checkable
class TTSModelProtocol(Protocol):
    """TTS 모델이 구현해야 하는 인터페이스.

    모든 TTS 어댑터는 이 Protocol을 구현해야 합니다.
    """

    @property
    def capabilities(self) -> ModelCapabilities:
        """모델 기능 정보 반환."""
        ...

    @property
    def is_loaded(self) -> bool:
        """모델 로드 여부 반환."""
        ...

    def load(self) -> None:
        """모델을 메모리에 로드.

        Raises:
            ModelError: 로드 실패 시.
        """
        ...

    def unload(self) -> None:
        """모델 언로드 및 리소스 해제."""
        ...

    def synthesize(self, params: SynthesisParams) -> SynthesisOutput:
        """텍스트를 음성으로 합성.

        Args:
            params: 합성 파라미터.

        Returns:
            합성 결과.

        Raises:
            ModelError: 합성 실패 시.
            InvalidVoiceError: 지원하지 않는 음성.
        """
        ...

    def get_voices(self) -> tuple[VoiceConfig, ...]:
        """사용 가능한 음성 목록 반환."""
        ...
```

**Acceptance Criteria**:
- [ ] `ModelType` enum에 SUPERTONIC, QWEN3 정의
- [ ] `ModelCapabilities` dataclass 불변성 보장 (frozen=True)
- [ ] `VoiceConfig` 선택적 필드에 기본값 None
- [ ] `TTSModelProtocol`이 runtime_checkable
- [ ] 모든 클래스에 docstring 작성

---

### Phase 2: Base Adapter Class

**목표**: 어댑터 공통 로직 추상 클래스

**새 파일**: `src/model/adapters/__init__.py`

```python
"""TTS 모델 어댑터 패키지."""

from src.model.adapters.base import BaseTTSAdapter
from src.model.adapters.supertonic import SupertonicAdapter

__all__ = ["BaseTTSAdapter", "SupertonicAdapter"]

# Qwen3는 선택적 import (의존성 없을 수 있음)
try:
    from src.model.adapters.qwen3 import Qwen3Adapter
    __all__.append("Qwen3Adapter")
except ImportError:
    pass
```

**새 파일**: `src/model/adapters/base.py`

```python
"""TTS 어댑터 기본 클래스."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from src.model.interfaces import (
    ModelCapabilities,
    SynthesisOutput,
    SynthesisParams,
    TTSModelProtocol,
    VoiceConfig,
)

logger = logging.getLogger(__name__)


class BaseTTSAdapter(ABC):
    """TTS 어댑터 추상 기본 클래스.

    모든 TTS 어댑터의 공통 기능을 제공합니다.
    서브클래스는 _do_load(), _do_unload(), _do_synthesize()를 구현해야 합니다.
    """

    def __init__(self) -> None:
        self._loaded = False
        self._capabilities: ModelCapabilities | None = None

    @property
    def capabilities(self) -> ModelCapabilities:
        """모델 기능 정보."""
        if self._capabilities is None:
            self._capabilities = self._build_capabilities()
        return self._capabilities

    @property
    def is_loaded(self) -> bool:
        """모델 로드 여부."""
        return self._loaded

    def load(self) -> None:
        """모델 로드."""
        if self._loaded:
            logger.debug(f"{self.__class__.__name__} already loaded")
            return

        logger.info(f"Loading {self.__class__.__name__}...")
        self._do_load()
        self._loaded = True
        logger.info(f"{self.__class__.__name__} loaded successfully")

    def unload(self) -> None:
        """모델 언로드."""
        if not self._loaded:
            return

        logger.info(f"Unloading {self.__class__.__name__}...")
        self._do_unload()
        self._loaded = False
        logger.info(f"{self.__class__.__name__} unloaded")

    def synthesize(self, params: SynthesisParams) -> SynthesisOutput:
        """합성 수행."""
        if not self._loaded:
            raise RuntimeError(f"{self.__class__.__name__} not loaded")

        self._validate_params(params)
        return self._do_synthesize(params)

    def _validate_params(self, params: SynthesisParams) -> None:
        """파라미터 유효성 검사."""
        caps = self.capabilities

        if params.language not in caps.supported_languages:
            from src.exceptions import InvalidLanguageError
            raise InvalidLanguageError(
                f"Language '{params.language}' not supported. "
                f"Available: {caps.supported_languages}"
            )

        if params.voice.voice_id not in caps.supported_voices:
            # 음성 클로닝의 경우 reference_audio가 있으면 허용
            if not (caps.supports_voice_cloning and params.voice.reference_audio_path):
                from src.exceptions import InvalidVoiceError
                raise InvalidVoiceError(
                    f"Voice '{params.voice.voice_id}' not supported. "
                    f"Available: {caps.supported_voices}"
                )

    @abstractmethod
    def _build_capabilities(self) -> ModelCapabilities:
        """모델 기능 정보 생성 (서브클래스 구현)."""
        ...

    @abstractmethod
    def _do_load(self) -> None:
        """실제 모델 로드 (서브클래스 구현)."""
        ...

    @abstractmethod
    def _do_unload(self) -> None:
        """실제 모델 언로드 (서브클래스 구현)."""
        ...

    @abstractmethod
    def _do_synthesize(self, params: SynthesisParams) -> SynthesisOutput:
        """실제 합성 수행 (서브클래스 구현)."""
        ...

    @abstractmethod
    def get_voices(self) -> tuple[VoiceConfig, ...]:
        """사용 가능한 음성 목록."""
        ...


# Protocol 호환성 확인
assert issubclass(BaseTTSAdapter, TTSModelProtocol)  # type: ignore
```

**Acceptance Criteria**:
- [ ] `BaseTTSAdapter`가 ABC 상속
- [ ] Template Method 패턴: load/unload/synthesize가 공통 로직 후 _do_* 호출
- [ ] `_validate_params()`에서 언어/음성 검증
- [ ] 로깅 통합

---

### Phase 3: Supertonic Adapter

**목표**: 기존 ONNX 모델을 새 인터페이스로 래핑

**새 파일**: `src/model/adapters/supertonic.py`

```python
"""Supertonic ONNX TTS 어댑터."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from src.config import get_settings
from src.model.adapters.base import BaseTTSAdapter
from src.model.interfaces import (
    ModelCapabilities,
    ModelType,
    SynthesisOutput,
    SynthesisParams,
    VoiceConfig,
)

if TYPE_CHECKING:
    from src.model.onnx_tts import Style, TextToSpeech

logger = logging.getLogger(__name__)


class SupertonicAdapter(BaseTTSAdapter):
    """Supertonic ONNX TTS 어댑터.

    기존 src/model/onnx_tts.py와 src/model/loader.py를 래핑합니다.
    """

    SUPPORTED_LANGUAGES = ("en", "ko", "es", "pt", "fr")
    SAMPLE_RATE = 44100

    def __init__(self) -> None:
        super().__init__()
        self._settings = get_settings()
        self._tts: TextToSpeech | None = None
        self._voice_styles: dict[str, Style] = {}

    def _build_capabilities(self) -> ModelCapabilities:
        """Supertonic 기능 정보."""
        voices = self._get_available_voice_ids()
        return ModelCapabilities(
            model_type=ModelType.SUPERTONIC,
            supported_languages=self.SUPPORTED_LANGUAGES,
            supported_voices=voices,
            supports_voice_cloning=False,
            requires_gpu=False,
            sample_rate=self.SAMPLE_RATE,
            max_text_length=5000,
        )

    def _get_available_voice_ids(self) -> tuple[str, ...]:
        """사용 가능한 음성 ID 목록."""
        voice_styles_path = self._settings.voice_styles_path
        if voice_styles_path.exists():
            return tuple(
                sorted(p.stem.upper() for p in voice_styles_path.glob("*.json"))
            )
        return ()

    def _do_load(self) -> None:
        """ONNX 모델 및 음성 스타일 로드."""
        from src.model.onnx_tts import load_text_to_speech, load_voice_style

        onnx_dir = self._settings.model_path / "onnx"
        self._tts = load_text_to_speech(str(onnx_dir))

        # 음성 스타일 프리로드
        voice_styles_path = self._settings.voice_styles_path
        for voice_file in voice_styles_path.glob("*.json"):
            voice_name = voice_file.stem.upper()
            style = load_voice_style([str(voice_file)])
            self._voice_styles[voice_name] = style
            logger.debug(f"Loaded voice style: {voice_name}")

    def _do_unload(self) -> None:
        """리소스 해제."""
        self._tts = None
        self._voice_styles.clear()

    def _do_synthesize(self, params: SynthesisParams) -> SynthesisOutput:
        """ONNX 모델로 합성."""
        if self._tts is None:
            raise RuntimeError("Model not loaded")

        voice_id = params.voice.voice_id.upper()
        style = self._voice_styles[voice_id]

        # 언어별 기본 속도 조정
        speed = params.speed
        if params.language == "en":
            speed *= 1.05

        # 합성 수행
        audio, duration = self._tts(
            text=params.text,
            lang=params.language,
            style=style,
            total_step=params.quality_steps,
            speed=speed,
        )

        # 출력 형태 정규화: (1, samples) -> (samples,)
        if audio.ndim == 2:
            audio = audio.squeeze(0)

        # duration이 array인 경우 스칼라로 변환
        if isinstance(duration, np.ndarray):
            duration = float(duration.item())

        # 실제 duration에 맞게 트림
        actual_samples = int(duration * self.SAMPLE_RATE)
        audio = audio[:actual_samples]

        # 볼륨 정규화
        if np.max(np.abs(audio)) > 0:
            audio = audio * (0.9 / np.max(np.abs(audio)))

        return SynthesisOutput(
            audio_data=audio.astype(np.float32),
            sample_rate=self.SAMPLE_RATE,
            duration_seconds=duration,
        )

    def get_voices(self) -> tuple[VoiceConfig, ...]:
        """사용 가능한 음성 목록."""
        return tuple(
            VoiceConfig(
                voice_id=voice_id,
                display_name=voice_id,  # F1, M1 등
            )
            for voice_id in sorted(self._voice_styles.keys())
        )
```

**Acceptance Criteria**:
- [ ] 기존 `onnx_tts.py` 함수들 재사용
- [ ] 언어별 속도 조정 (영어 1.05x)
- [ ] 오디오 형태 정규화 및 볼륨 정규화
- [ ] 기존 테스트와 동일한 출력 보장

---

### Phase 4: Model Registry

**목표**: 모델 선택 및 생명주기 관리

**새 파일**: `src/model/registry.py`

```python
"""TTS 모델 레지스트리.

싱글톤 패턴으로 모델 어댑터들의 생명주기를 관리합니다.
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

from src.config import get_settings
from src.exceptions import ModelError
from src.model.interfaces import ModelType

if TYPE_CHECKING:
    from src.model.adapters.base import BaseTTSAdapter

logger = logging.getLogger(__name__)


class ModelRegistry:
    """TTS 모델 레지스트리 싱글톤.

    사용 가능한 모델 어댑터들을 관리하고, 모델 전환을 처리합니다.
    exclusive 모드에서는 한 번에 하나의 모델만 로드됩니다.

    Usage:
        registry = get_model_registry()
        adapter = registry.activate_model(ModelType.SUPERTONIC)
        result = adapter.synthesize(params)
    """

    _instance: ModelRegistry | None = None
    _lock = threading.Lock()

    def __new__(cls) -> ModelRegistry:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return

        self._adapters: dict[ModelType, BaseTTSAdapter] = {}
        self._active_model: ModelType | None = None
        self._model_lock = threading.Lock()
        self._settings = get_settings()
        self._initialized = True

        # 사용 가능한 어댑터 등록
        self._register_available_adapters()

    def _register_available_adapters(self) -> None:
        """사용 가능한 어댑터 등록."""
        # Supertonic은 항상 사용 가능
        from src.model.adapters.supertonic import SupertonicAdapter
        self._adapters[ModelType.SUPERTONIC] = SupertonicAdapter()
        logger.info("Registered adapter: Supertonic")

        # Qwen3는 의존성이 있는 경우에만 등록
        try:
            from src.model.adapters.qwen3 import Qwen3Adapter
            self._adapters[ModelType.QWEN3] = Qwen3Adapter()
            logger.info("Registered adapter: Qwen3")
        except ImportError as e:
            logger.info(f"Qwen3 adapter not available: {e}")

    def get_available_models(self) -> list[ModelType]:
        """등록된 모델 타입 목록."""
        return list(self._adapters.keys())

    def get_adapter(self, model_type: ModelType) -> BaseTTSAdapter:
        """어댑터 인스턴스 반환 (로드 여부 무관)."""
        if model_type not in self._adapters:
            raise ModelError(
                f"Model '{model_type.value}' not available. "
                f"Available: {[m.value for m in self._adapters.keys()]}"
            )
        return self._adapters[model_type]

    def activate_model(
        self,
        model_type: ModelType,
        exclusive: bool | None = None,
    ) -> BaseTTSAdapter:
        """모델 활성화 (로드).

        Args:
            model_type: 활성화할 모델 타입.
            exclusive: True면 다른 모델 언로드, None이면 설정값 사용.

        Returns:
            활성화된 어댑터 인스턴스.

        Raises:
            ModelError: 모델이 등록되지 않았거나 로드 실패 시.
        """
        if exclusive is None:
            exclusive = self._settings.exclusive_model_loading

        with self._model_lock:
            adapter = self.get_adapter(model_type)

            # exclusive 모드: 다른 모델 언로드
            if exclusive and self._active_model and self._active_model != model_type:
                logger.info(f"Exclusive mode: unloading {self._active_model.value}")
                self._adapters[self._active_model].unload()

            # 모델 로드
            if not adapter.is_loaded:
                adapter.load()

            self._active_model = model_type
            return adapter

    def deactivate_model(self, model_type: ModelType) -> None:
        """모델 비활성화 (언로드)."""
        with self._model_lock:
            if model_type in self._adapters:
                self._adapters[model_type].unload()
                if self._active_model == model_type:
                    self._active_model = None

    def deactivate_all(self) -> None:
        """모든 모델 비활성화."""
        with self._model_lock:
            for adapter in self._adapters.values():
                adapter.unload()
            self._active_model = None

    @property
    def active_model(self) -> ModelType | None:
        """현재 활성화된 모델 타입."""
        return self._active_model

    def get_model_info(self, model_type: ModelType) -> dict:
        """모델 정보 딕셔너리 반환."""
        adapter = self.get_adapter(model_type)
        caps = adapter.capabilities
        return {
            "model": model_type.value,
            "loaded": adapter.is_loaded,
            "requires_gpu": caps.requires_gpu,
            "supported_languages": list(caps.supported_languages),
            "supported_voices": list(caps.supported_voices),
            "supports_voice_cloning": caps.supports_voice_cloning,
            "sample_rate": caps.sample_rate,
        }


def get_model_registry() -> ModelRegistry:
    """레지스트리 싱글톤 인스턴스 반환."""
    return ModelRegistry()
```

**Acceptance Criteria**:
- [ ] 싱글톤 패턴 + 스레드 안전
- [ ] exclusive 모드에서 이전 모델 자동 언로드
- [ ] Qwen3 어댑터 선택적 등록 (ImportError 처리)
- [ ] `get_model_info()` 메서드로 API 응답 생성

---

### Phase 5: Configuration Updates

**목표**: 멀티 모델 설정 지원

**변경 파일**: `src/config.py`

**추가할 설정**:

```python
# --- 기존 설정 아래에 추가 ---

# Multi-Model Settings
default_model: str = Field(
    default="supertonic",
    description="기본 TTS 모델 (supertonic, qwen3)"
)
qwen3_model_path: Path = Field(
    default=Path("assets/qwen3"),
    description="Qwen3 모델 경로"
)
qwen3_model_name: str = Field(
    default="Qwen/Qwen3-TTS-0.6B-Base",
    description="Qwen3 HuggingFace 모델 이름"
)
exclusive_model_loading: bool = Field(
    default=True,
    description="한 번에 하나의 모델만 로드 (메모리 효율)"
)

# GPU Settings
cuda_device: int = Field(
    default=0,
    description="사용할 CUDA 디바이스 번호"
)
force_cpu: bool = Field(
    default=False,
    description="GPU가 있어도 CPU 강제 사용"
)
```

**환경 변수 예시**:
```bash
TTS_DEFAULT_MODEL=supertonic
TTS_QWEN3_MODEL_PATH=assets/qwen3
TTS_QWEN3_MODEL_NAME=Qwen/Qwen3-TTS-0.6B-Base
TTS_EXCLUSIVE_MODEL_LOADING=true
TTS_CUDA_DEVICE=0
TTS_FORCE_CPU=false
```

**Acceptance Criteria**:
- [ ] 기존 설정과 충돌 없음
- [ ] 환경 변수로 오버라이드 가능
- [ ] 기본값으로 기존 동작 유지 (supertonic)

---

### Phase 6: API Schema Updates

**목표**: 모델 선택 필드 추가 (하위 호환성 유지)

**변경 파일**: `src/api/schemas.py`

**추가/수정할 내용**:

```python
from enum import Enum

# --- Enum 추가 ---

class TTSModel(str, Enum):
    """TTS 모델 선택."""
    SUPERTONIC = "supertonic"
    QWEN3 = "qwen3"


# --- SynthesizeRequest 수정 ---

class SynthesizeRequest(BaseModel):
    """TTS 합성 요청."""

    # 신규: 모델 선택 (기본값으로 하위 호환)
    model: TTSModel = Field(
        default=TTSModel.SUPERTONIC,
        description="TTS 모델 선택"
    )

    text: str = Field(..., min_length=1, max_length=5000)
    voice: str = Field(default="F1", description="음성 ID")

    # language를 Literal에서 str로 변경 (동적 검증)
    language: str = Field(
        default="ko",
        description="언어 코드 (모델별로 지원 언어 다름)"
    )

    format: AudioFormat = Field(default=AudioFormat.WAV)
    bitrate: Literal[128, 192, 320] = Field(default=192)
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    total_steps: int = Field(default=5, ge=2, le=15)
    split_sentences: bool = Field(default=True)

    # Qwen3 전용 (선택적)
    reference_audio: str | None = Field(
        default=None,
        description="음성 클로닝용 참조 오디오 (Base64)"
    )
    reference_text: str | None = Field(
        default=None,
        description="참조 오디오의 텍스트"
    )
    voice_description: str | None = Field(
        default=None,
        description="음성 설명 (Qwen3 VoiceDesign용)"
    )


# --- 신규 응답 스키마 ---

class ModelInfoResponse(BaseModel):
    """모델 정보 응답."""

    model: str
    loaded: bool
    requires_gpu: bool
    supported_languages: list[str]
    supported_voices: list[str]
    supports_voice_cloning: bool
    sample_rate: int


class ModelsResponse(BaseModel):
    """모델 목록 응답."""

    models: list[ModelInfoResponse]
    active_model: str | None
    default_model: str
```

**Acceptance Criteria**:
- [ ] `model` 필드 기본값 `SUPERTONIC`으로 하위 호환
- [ ] `language`를 str로 변경 (Literal 제거)
- [ ] Qwen3 전용 필드들 Optional

---

### Phase 7: TTS Engine Refactoring

**목표**: 레지스트리 기반으로 TTSEngine 리팩토링

**변경 파일**: `src/tts/engine.py`

**주요 변경**:

```python
# 기존 import에 추가
from src.model.interfaces import ModelType, SynthesisParams, VoiceConfig
from src.model.registry import get_model_registry

class TTSEngine:
    """TTS 합성 엔진 (멀티 모델 지원)."""

    def __init__(self) -> None:
        self._registry = get_model_registry()
        self._settings = get_settings()

    def synthesize(
        self,
        text: str,
        options: SynthesisOptions,
        model: ModelType | str | None = None,  # 신규 파라미터
    ) -> SynthesisResult:
        """텍스트 합성.

        Args:
            text: 합성할 텍스트.
            options: 합성 옵션.
            model: 사용할 모델 (None이면 기본 모델).

        Returns:
            합성 결과.
        """
        # 모델 타입 결정
        if model is None:
            model = ModelType(self._settings.default_model)
        elif isinstance(model, str):
            model = ModelType(model)

        # 어댑터 활성화
        adapter = self._registry.activate_model(model)

        # VoiceConfig 생성
        voice_config = VoiceConfig(
            voice_id=options.voice,
            display_name=options.voice,
        )

        # SynthesisParams 생성
        params = SynthesisParams(
            text=text,
            language=options.language,
            voice=voice_config,
            speed=options.speed,
            quality_steps=options.total_steps,
        )

        # 합성 수행
        output = adapter.synthesize(params)

        return SynthesisResult(
            audio_data=output.audio_data,
            sample_rate=output.sample_rate,
            duration_seconds=output.duration_seconds,
            file_path=None,
        )

    # 기존 메서드들 유지 (synthesize_to_file, synthesize_from_request 등)
    # synthesize_from_request에서 request.model 사용하도록 수정
```

**Acceptance Criteria**:
- [ ] 기존 API 시그니처 유지 (model 파라미터는 선택적)
- [ ] ModelType 또는 str 둘 다 허용
- [ ] 기존 테스트 통과

---

### Phase 8: API Endpoint Updates

**목표**: 모델 관리 엔드포인트 추가

**변경 파일**: `src/api/main.py`

**추가할 엔드포인트**:

```python
# --- 신규 엔드포인트 ---

@app.get("/api/models", response_model=ModelsResponse)
async def list_models() -> ModelsResponse:
    """사용 가능한 TTS 모델 목록 조회."""
    registry = get_model_registry()
    models = []

    for model_type in registry.get_available_models():
        info = registry.get_model_info(model_type)
        models.append(ModelInfoResponse(**info))

    settings = get_settings()
    return ModelsResponse(
        models=models,
        active_model=registry.active_model.value if registry.active_model else None,
        default_model=settings.default_model,
    )


@app.post("/api/models/{model}/load")
async def load_model(model: str) -> dict:
    """특정 모델 로드."""
    try:
        model_type = ModelType(model)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model: {model}"
        )

    registry = get_model_registry()
    registry.activate_model(model_type)

    return {
        "status": "loaded",
        "model": model,
        "info": registry.get_model_info(model_type),
    }


@app.post("/api/models/{model}/unload")
async def unload_model(model: str) -> dict:
    """특정 모델 언로드."""
    try:
        model_type = ModelType(model)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model: {model}"
        )

    registry = get_model_registry()
    registry.deactivate_model(model_type)

    return {"status": "unloaded", "model": model}


# --- 기존 엔드포인트 수정 ---

@app.get("/api/voices", response_model=VoicesResponse)
async def list_voices(
    model: str | None = Query(None, description="모델별 필터링")
) -> VoicesResponse:
    """음성 목록 조회."""
    registry = get_model_registry()

    if model:
        try:
            model_type = ModelType(model)
            adapter = registry.get_adapter(model_type)
            voices = [v.voice_id for v in adapter.get_voices()]
        except (ValueError, Exception):
            voices = []
    else:
        # 기본 모델의 음성 목록
        settings = get_settings()
        default_type = ModelType(settings.default_model)
        adapter = registry.get_adapter(default_type)
        voices = [v.voice_id for v in adapter.get_voices()]

    return VoicesResponse(voices=voices)


@app.get("/api/languages", response_model=LanguagesResponse)
async def list_languages(
    model: str | None = Query(None, description="모델별 필터링")
) -> LanguagesResponse:
    """지원 언어 목록 조회."""
    registry = get_model_registry()

    if model:
        try:
            model_type = ModelType(model)
            adapter = registry.get_adapter(model_type)
            languages = list(adapter.capabilities.supported_languages)
        except (ValueError, Exception):
            languages = []
    else:
        # 기본 모델의 언어 목록
        settings = get_settings()
        default_type = ModelType(settings.default_model)
        adapter = registry.get_adapter(default_type)
        languages = list(adapter.capabilities.supported_languages)

    return LanguagesResponse(languages=languages)
```

**Acceptance Criteria**:
- [ ] `GET /api/models` - 모델 목록 및 상태
- [ ] `POST /api/models/{model}/load` - 모델 로드
- [ ] `POST /api/models/{model}/unload` - 모델 언로드
- [ ] `GET /api/voices?model=qwen3` - 모델별 음성
- [ ] `GET /api/languages?model=qwen3` - 모델별 언어

---

### Phase 9: Qwen3 Adapter

**목표**: Qwen3-TTS PyTorch 모델 통합

**새 파일**: `src/model/adapters/qwen3.py`

```python
"""Qwen3-TTS PyTorch 어댑터.

이 어댑터는 선택적입니다. qwen-tts 또는 transformers 패키지가
설치되지 않은 경우 ImportError가 발생하며 레지스트리에서 제외됩니다.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.config import get_settings
from src.model.adapters.base import BaseTTSAdapter
from src.model.interfaces import (
    ModelCapabilities,
    ModelType,
    SynthesisOutput,
    SynthesisParams,
    VoiceConfig,
)

logger = logging.getLogger(__name__)


class Qwen3Adapter(BaseTTSAdapter):
    """Qwen3-TTS PyTorch 어댑터.

    6GB GPU에서는 0.6B-Base 모델 사용을 권장합니다.
    음성 클로닝을 지원합니다.
    """

    SUPPORTED_LANGUAGES = ("ko", "en", "zh", "ja", "de", "fr", "ru", "pt", "es", "it")
    SAMPLE_RATE = 24000

    # 빌트인 음성 목록 (예시, 실제 Qwen3 API에 따라 조정)
    BUILTIN_VOICES = (
        "Ryan", "Lucy", "Sarah", "Oliver", "Emma",
        "Alex", "Bella", "Charlie", "Diana", "Eric",
    )

    def __init__(self) -> None:
        super().__init__()
        self._settings = get_settings()
        self._model: Any = None
        self._processor: Any = None
        self._device: str = "cpu"

    def _build_capabilities(self) -> ModelCapabilities:
        """Qwen3 기능 정보."""
        return ModelCapabilities(
            model_type=ModelType.QWEN3,
            supported_languages=self.SUPPORTED_LANGUAGES,
            supported_voices=self.BUILTIN_VOICES,
            supports_voice_cloning=True,
            requires_gpu=True,
            sample_rate=self.SAMPLE_RATE,
            max_text_length=5000,
        )

    def _do_load(self) -> None:
        """Qwen3 모델 로드."""
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as e:
            raise ImportError(
                "Qwen3 requires 'transformers' and 'torch'. "
                "Install with: pip install transformers torch"
            ) from e

        # 디바이스 결정
        if self._settings.force_cpu:
            self._device = "cpu"
        elif torch.cuda.is_available():
            self._device = f"cuda:{self._settings.cuda_device}"
        else:
            self._device = "cpu"
            logger.warning("CUDA not available, using CPU for Qwen3")

        model_name = self._settings.qwen3_model_name
        logger.info(f"Loading Qwen3 model: {model_name} on {self._device}")

        # 모델 및 프로세서 로드
        self._processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=True,
        )
        self._model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
        ).to(self._device)

        logger.info(f"Qwen3 model loaded on {self._device}")

    def _do_unload(self) -> None:
        """리소스 해제."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._processor is not None:
            del self._processor
            self._processor = None

        # GPU 메모리 정리
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _do_synthesize(self, params: SynthesisParams) -> SynthesisOutput:
        """Qwen3로 합성."""
        if self._model is None or self._processor is None:
            raise RuntimeError("Model not loaded")

        import torch

        # 음성 클로닝 vs 빌트인 음성
        if params.voice.reference_audio_path:
            audio = self._synthesize_with_clone(params)
        else:
            audio = self._synthesize_builtin(params)

        # numpy로 변환
        if isinstance(audio, torch.Tensor):
            audio = audio.cpu().numpy()

        # 1D로 변환
        if audio.ndim > 1:
            audio = audio.squeeze()

        duration = len(audio) / self.SAMPLE_RATE

        return SynthesisOutput(
            audio_data=audio.astype(np.float32),
            sample_rate=self.SAMPLE_RATE,
            duration_seconds=duration,
        )

    def _synthesize_builtin(self, params: SynthesisParams) -> Any:
        """빌트인 음성으로 합성."""
        # Qwen3 API에 맞게 구현 (예시)
        inputs = self._processor(
            text=params.text,
            voice=params.voice.voice_id,
            language=params.language,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model.generate(**inputs)

        return outputs.audio

    def _synthesize_with_clone(self, params: SynthesisParams) -> Any:
        """음성 클로닝으로 합성."""
        import torch
        import soundfile as sf

        # 참조 오디오 로드
        ref_audio, ref_sr = sf.read(str(params.voice.reference_audio_path))

        inputs = self._processor(
            text=params.text,
            reference_audio=ref_audio,
            reference_text=params.voice.reference_text,
            language=params.language,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model.generate(**inputs)

        return outputs.audio

    def get_voices(self) -> tuple[VoiceConfig, ...]:
        """사용 가능한 음성 목록."""
        return tuple(
            VoiceConfig(
                voice_id=voice,
                display_name=voice,
            )
            for voice in self.BUILTIN_VOICES
        )
```

**참고**: 실제 Qwen3-TTS API가 다를 수 있으므로, 구현 시 공식 문서 참조 필요.

**Acceptance Criteria**:
- [ ] GPU/CPU 자동 감지
- [ ] 빌트인 음성 지원
- [ ] 음성 클로닝 지원 (reference_audio)
- [ ] 메모리 해제 시 torch.cuda.empty_cache() 호출

---

### Phase 10: Web UI Updates

**목표**: 모델 선택 드롭다운 추가

**변경 파일**: `static/index.html`

```html
<!-- 옵션 섹션에 모델 선택 추가 (음성 선택 위에) -->
<div class="option-group">
  <label for="model">모델</label>
  <select id="model" name="model">
    <option value="supertonic" selected>Supertonic (CPU, 경량)</option>
    <option value="qwen3">Qwen3-TTS (GPU, 고품질)</option>
  </select>
  <small class="option-hint" id="model-hint">CPU 기반 빠른 합성</small>
</div>
```

**변경 파일**: `static/app.js`

```javascript
// 초기화 시 모델 목록 로드
async function initializeModels() {
  try {
    const response = await API.get('/api/models');
    const modelSelect = document.getElementById('model');
    modelSelect.innerHTML = '';

    response.models.forEach(model => {
      const option = document.createElement('option');
      option.value = model.model;
      option.textContent = model.model === 'supertonic'
        ? 'Supertonic (CPU, 경량)'
        : 'Qwen3-TTS (GPU, 고품질)';
      if (model.model === response.default_model) {
        option.selected = true;
      }
      // 로드되지 않은 GPU 모델 비활성화 옵션
      if (model.requires_gpu && !model.loaded) {
        option.textContent += ' (로드 필요)';
      }
      modelSelect.appendChild(option);
    });

    // 모델 변경 이벤트 리스너
    modelSelect.addEventListener('change', onModelChange);

    // 초기 모델의 옵션 로드
    await onModelChange();
  } catch (error) {
    console.error('Failed to load models:', error);
  }
}

// 모델 변경 시 음성/언어 옵션 업데이트
async function onModelChange() {
  const model = document.getElementById('model').value;
  const hint = document.getElementById('model-hint');

  // 힌트 텍스트 업데이트
  hint.textContent = model === 'supertonic'
    ? 'CPU 기반 빠른 합성'
    : 'GPU 기반 고품질 합성 (음성 클로닝 지원)';

  try {
    // 음성 및 언어 목록 병렬 로드
    const [voicesRes, langsRes] = await Promise.all([
      API.get(`/api/voices?model=${model}`),
      API.get(`/api/languages?model=${model}`)
    ]);

    updateVoiceOptions(voicesRes.voices);
    updateLanguageOptions(langsRes.languages);

    // Qwen3 전용 옵션 표시/숨김
    toggleQwen3Options(model === 'qwen3');
  } catch (error) {
    console.error('Failed to update options:', error);
    Toast.error('옵션 로드 실패');
  }
}

function updateVoiceOptions(voices) {
  const select = document.getElementById('voice');
  const currentValue = select.value;

  select.innerHTML = voices.map(v =>
    `<option value="${v}">${v}</option>`
  ).join('');

  // 이전 선택값 유지 시도
  if (voices.includes(currentValue)) {
    select.value = currentValue;
  }
}

function updateLanguageOptions(languages) {
  const select = document.getElementById('language');
  const currentValue = select.value;

  const langNames = {
    ko: '한국어', en: 'English', es: 'Español',
    pt: 'Português', fr: 'Français', zh: '中文',
    ja: '日本語', de: 'Deutsch', ru: 'Русский', it: 'Italiano'
  };

  select.innerHTML = languages.map(l =>
    `<option value="${l}">${langNames[l] || l}</option>`
  ).join('');

  if (languages.includes(currentValue)) {
    select.value = currentValue;
  }
}

function toggleQwen3Options(show) {
  const qwen3Options = document.getElementById('qwen3-options');
  if (qwen3Options) {
    qwen3Options.style.display = show ? 'block' : 'none';
  }
}

// synthesize 함수 수정: model 파라미터 추가
async function synthesize() {
  const model = document.getElementById('model').value;
  // ... 기존 코드 ...

  const request = {
    model: model,  // 추가
    text: text,
    voice: voice,
    // ... 나머지 ...
  };

  // ... 기존 코드 ...
}

// 초기화 시 호출
document.addEventListener('DOMContentLoaded', () => {
  initializeModels();
  // ... 기존 초기화 ...
});
```

**변경 파일**: `static/styles.css`

```css
/* 모델 힌트 스타일 */
.option-hint {
  display: block;
  font-size: 0.75rem;
  color: var(--text-secondary);
  margin-top: 0.25rem;
}

/* Qwen3 전용 옵션 섹션 */
#qwen3-options {
  display: none;
  padding: 1rem;
  background: var(--bg-secondary);
  border-radius: 0.5rem;
  margin-top: 1rem;
}

#qwen3-options.visible {
  display: block;
}
```

**Acceptance Criteria**:
- [ ] 모델 선택 드롭다운
- [ ] 모델 변경 시 음성/언어 동적 업데이트
- [ ] Qwen3 전용 옵션 표시/숨김
- [ ] 힌트 텍스트로 모델 특성 안내

---

### Phase 11: Testing

**목표**: 80%+ 테스트 커버리지

**새 테스트 파일**:

1. `tests/test_interfaces.py` - 인터페이스 테스트
2. `tests/test_adapters.py` - 어댑터 테스트 (Supertonic + 모킹된 Qwen3)
3. `tests/test_registry.py` - 레지스트리 테스트
4. `tests/test_api_multimodel.py` - 멀티 모델 API 통합 테스트

**테스트 케이스 예시**:

```python
# tests/test_interfaces.py
class TestModelCapabilities:
    def test_frozen_dataclass(self):
        """ModelCapabilities는 불변이어야 함."""
        caps = ModelCapabilities(...)
        with pytest.raises(FrozenInstanceError):
            caps.model_type = ModelType.QWEN3

# tests/test_adapters.py
class TestSupertonicAdapter:
    def test_synthesize_returns_correct_sample_rate(self, adapter):
        """Supertonic은 44100Hz를 반환해야 함."""
        result = adapter.synthesize(params)
        assert result.sample_rate == 44100

# tests/test_registry.py
class TestModelRegistry:
    def test_exclusive_mode_unloads_previous(self):
        """exclusive 모드에서 이전 모델이 언로드되어야 함."""
        registry.activate_model(ModelType.SUPERTONIC)
        registry.activate_model(ModelType.QWEN3, exclusive=True)
        assert not registry.get_adapter(ModelType.SUPERTONIC).is_loaded

# tests/test_api_multimodel.py
class TestModelsEndpoint:
    async def test_list_models(self, client):
        """GET /api/models가 모델 목록을 반환해야 함."""
        response = await client.get("/api/models")
        assert response.status_code == 200
        assert "models" in response.json()
```

**Acceptance Criteria**:
- [ ] 모든 새 코드에 대한 단위 테스트
- [ ] Qwen3 어댑터는 모킹으로 테스트 (GPU 없이)
- [ ] API 엔드포인트 통합 테스트
- [ ] 기존 테스트 통과 유지

---

## Implementation Order

구현 순서 (의존성 고려):

1. **Phase 1**: `interfaces.py` (의존성 없음)
2. **Phase 2**: `adapters/base.py` (Phase 1 의존)
3. **Phase 3**: `adapters/supertonic.py` (Phase 2 의존)
4. **Phase 4**: `registry.py` (Phase 3 의존)
5. **Phase 5**: `config.py` 수정 (독립적)
6. **Phase 6**: `schemas.py` 수정 (독립적)
7. **Phase 7**: `engine.py` 수정 (Phase 4, 6 의존)
8. **Phase 8**: `main.py` 수정 (Phase 7 의존)
9. **Phase 9**: `adapters/qwen3.py` (Phase 2 의존, 선택적)
10. **Phase 10**: Web UI (Phase 8 의존)
11. **Phase 11**: Tests (모든 Phase 이후)

---

## Critical Files Summary

| 파일 | 변경 유형 | Phase |
|------|----------|-------|
| `src/model/interfaces.py` | **신규** | 1 |
| `src/model/adapters/__init__.py` | **신규** | 2 |
| `src/model/adapters/base.py` | **신규** | 2 |
| `src/model/adapters/supertonic.py` | **신규** | 3 |
| `src/model/registry.py` | **신규** | 4 |
| `src/config.py` | **수정** | 5 |
| `src/api/schemas.py` | **수정** | 6 |
| `src/tts/engine.py` | **수정** | 7 |
| `src/tts/batch.py` | **수정** | 7 |
| `src/api/main.py` | **수정** | 8 |
| `src/model/adapters/qwen3.py` | **신규** | 9 |
| `static/index.html` | **수정** | 10 |
| `static/app.js` | **수정** | 10 |
| `static/styles.css` | **수정** | 10 |

---

## Backward Compatibility

1. **API 하위 호환**: `model` 필드 미지정 시 `supertonic` 기본값
2. **기존 음성/언어**: Supertonic 어댑터에서 그대로 동작
3. **기존 설정**: 모든 현재 설정값 유효
4. **기존 테스트**: 모든 테스트 통과 유지

---

## Risk Mitigation

| 리스크 | 대응 |
|--------|------|
| GPU 메모리 부족 (6GB) | 0.6B-Base 모델 기본 제공, 1.7B는 선택 옵션 |
| Qwen3 패키지 미설치 | ImportError 시 graceful fallback, 모델 목록에서 제외 |
| 샘플레이트 불일치 | 어댑터가 sample_rate 반환, API 응답에 포함 |
| 모델 로드 시간 | 로딩 인디케이터 표시, exclusive 모드로 전환 시간 최소화 |
| Qwen3 API 변경 | 어댑터 레이어에서 추상화, 내부 구현만 수정 |

---

## Environment Variables

```bash
# 기존 설정
TTS_MODEL_PATH=assets
TTS_VOICE_STYLES_PATH=assets/voice_styles
TTS_OUTPUT_DIR=output
TTS_MAX_TEXT_LENGTH=5000

# 멀티 모델 설정 (신규)
TTS_DEFAULT_MODEL=supertonic
TTS_QWEN3_MODEL_PATH=assets/qwen3
TTS_QWEN3_MODEL_NAME=Qwen/Qwen3-TTS-0.6B-Base
TTS_EXCLUSIVE_MODEL_LOADING=true

# GPU 설정 (신규)
TTS_CUDA_DEVICE=0
TTS_FORCE_CPU=false
```

---

## Verification Checklist

### Unit Tests
- [ ] `pytest tests/test_interfaces.py`
- [ ] `pytest tests/test_adapters.py`
- [ ] `pytest tests/test_registry.py`

### Integration Tests
- [ ] `pytest tests/test_api_multimodel.py`
- [ ] 기존 테스트 통과: `pytest tests/`

### Manual Tests
- [ ] `POST /api/synthesize` (model 미지정 → supertonic)
- [ ] `POST /api/synthesize` (model=qwen3)
- [ ] `GET /api/models` (모델 목록)
- [ ] `GET /api/voices?model=qwen3` (모델별 음성)
- [ ] `POST /api/models/qwen3/load` (모델 로드)
- [ ] 웹 UI에서 모델 선택 후 합성

---

## Non-Goals

- 실시간 스트리밍 (현재 버전)
- 다중 모델 동시 로드 (메모리 효율 우선)
- 사용자 정의 모델 업로드

---

**작성일**: 2026-01-24
**버전**: 1.0
**작성자**: Claude (Architecture Authority)
