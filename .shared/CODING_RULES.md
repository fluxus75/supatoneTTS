# Coding Rules for supatoneTTS

## Python Style

### Type Hints (Required)
```python
# GOOD
def synthesize(text: str, voice: str = "F1") -> bytes:
    ...

# BAD
def synthesize(text, voice="F1"):
    ...
```

### Async/Await for I/O
```python
# GOOD
async def load_model() -> Model:
    async with aiofiles.open(path, 'rb') as f:
        return await f.read()

# BAD (blocking in async context)
async def load_model() -> Model:
    with open(path, 'rb') as f:  # Blocks event loop!
        return f.read()
```

### Pydantic for Validation
```python
# GOOD
class SynthesizeRequest(BaseModel):
    text: str = Field(..., max_length=5000)
    voice: str = Field(default="F1", pattern="^[MF][1-3]$")
    format: Literal["wav", "mp3"] = "wav"

# BAD
def synthesize(request: dict):  # No validation!
    text = request.get("text")
```

### Error Handling
```python
# GOOD
try:
    result = await synthesize(text)
except ModelNotLoadedError:
    raise HTTPException(status_code=503, detail="Model not ready")
except TextTooLongError as e:
    raise HTTPException(status_code=400, detail=str(e))

# BAD
try:
    result = await synthesize(text)
except Exception:  # Too broad!
    raise HTTPException(status_code=500)
```

## File Organization

### Maximum Sizes
- **Files**: 300 lines preferred, 500 max
- **Functions**: 50 lines max
- **Classes**: 200 lines max

### Directory Structure
```
src/
├── api/           # HTTP layer only
├── model/         # Model management only
├── tts/           # TTS logic only
├── services/      # Background services
└── utils/         # Shared utilities
```

## Testing

### Test File Naming
```
src/api/main.py        → tests/test_api.py
src/tts/engine.py      → tests/test_tts_engine.py
src/model/loader.py    → tests/test_model_loader.py
```

### Test Pattern
```python
@pytest.mark.asyncio
async def test_synthesize_returns_wav():
    # Arrange
    request = SynthesizeRequest(text="Hello", voice="F1")

    # Act
    result = await synthesize(request)

    # Assert
    assert result.content_type == "audio/wav"
    assert len(result.content) > 0
```

### Fixture Usage
```python
@pytest.fixture
def mock_model():
    with patch("src.model.loader.load_model") as mock:
        mock.return_value = FakeModel()
        yield mock
```

## Security

### Input Validation
- All API inputs via Pydantic
- Max text length: 5000 chars
- Max file size: 100KB
- Allowed formats: wav, mp3 only

### File Handling
- Use tempfile for temporary files
- Auto-cleanup old files (1 hour)
- Validate file paths (no traversal)

### No Secrets in Code
```python
# GOOD
API_KEY = os.getenv("API_KEY")

# BAD
API_KEY = "sk-xxx-secret"  # Never!
```

## Immutability

### Avoid Mutation
```python
# GOOD
def add_voice(voices: list[str], new_voice: str) -> list[str]:
    return [*voices, new_voice]

# BAD
def add_voice(voices: list[str], new_voice: str) -> list[str]:
    voices.append(new_voice)  # Mutates input!
    return voices
```

### No Mutable Default Arguments
```python
# GOOD
def process(items: list[str] | None = None) -> list[str]:
    items = items or []
    return items

# BAD
def process(items: list[str] = []) -> list[str]:  # Mutable default!
    return items
```

## Protocol & Adapter Pattern

### Protocol for Interfaces
```python
from typing import Protocol, runtime_checkable

@runtime_checkable
class TTSModelProtocol(Protocol):
    """TTS 모델 인터페이스."""

    @property
    def is_loaded(self) -> bool: ...

    def synthesize(self, params: SynthesisParams) -> SynthesisOutput: ...
```

### Adapter Pattern for Model Integration
```python
from abc import ABC, abstractmethod

class BaseTTSAdapter(ABC):
    """어댑터 기본 클래스 - Template Method 패턴."""

    def load(self) -> None:
        # 공통 로직 (로깅 등)
        self._do_load()  # 서브클래스 구현

    @abstractmethod
    def _do_load(self) -> None:
        """실제 로드 구현 (서브클래스)."""
        ...

class SupertonicAdapter(BaseTTSAdapter):
    def _do_load(self) -> None:
        # Supertonic 전용 로드 로직
        ...
```

### Registry Pattern for Model Management
```python
class ModelRegistry:
    """싱글톤 레지스트리."""

    _instance: ModelRegistry | None = None

    def activate_model(self, model_type: ModelType) -> BaseTTSAdapter:
        """모델 활성화 (exclusive 모드 지원)."""
        ...
```

### Optional Dependencies
```python
# 선택적 의존성은 try/except로 처리
try:
    from src.model.adapters.qwen3 import Qwen3Adapter
    HAS_QWEN3 = True
except ImportError:
    HAS_QWEN3 = False

# 사용 시 체크
if HAS_QWEN3:
    registry.register(Qwen3Adapter())
```
