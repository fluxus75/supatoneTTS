# Implementation Plan: Test Fix for v2.0.0 API Changes

## Overview

14개 테스트가 v1.x에서 v2.0.0으로의 TTS 엔진 API 변경으로 인해 실패하고 있습니다. 이 계획은 테스트 파일의 mock 설정을 v2.0.0 API에 맞게 수정하는 방법을 상세히 설명합니다.

## Requirements

- 기존 테스트 로직 유지 (테스트가 검증하는 내용은 동일)
- v2.0.0 API 구조에 맞춘 mock 설정 수정
- 실제 구현 코드는 수정하지 않음

---

## Architecture Changes: v1.x vs v2.0.0

| 항목 | v1.x (supertonic 패키지) | v2.0.0 (직접 ONNX) |
|------|-------------------------|-------------------|
| TTS 로드 | `supertonic.TTS(model_dir)` | `load_text_to_speech(onnx_dir)` |
| Voice 로드 | `tts.get_voice_style("F1")` | `load_voice_style([path])` |
| Voice 저장 | TTS 인스턴스 내부 | `ModelLoader._voice_styles` dict |
| 합성 호출 | `tts.synthesize(text, voice_style=style, ...)` | `tts(text, lang, style, total_step, speed)` |
| 반환값 | `(audio, timestamps)` | `(audio, duration)` - duration은 tensor |

### Mock 대상 변경

**v1.x Mock:**
```python
with patch("supertonic.TTS", return_value=mock_tts):
    mock_tts.synthesize.return_value = (mock_audio, None)
    mock_tts.get_voice_style.return_value = mock_style
```

**v2.0.0 Mock:**
```python
with patch("src.model.loader.load_text_to_speech", return_value=mock_tts):
    with patch("src.model.loader.load_voice_style", return_value=mock_style):
        mock_tts.return_value = (mock_audio, mock_duration)  # callable
        mock_loader.get_voice_style.return_value = mock_style
```

---

## Phase 1: test_model_loader.py 수정 (5개 테스트)

### 1.1 `test_load_raises_when_supertonic_not_installed`

**문제**: "supertonic" 문자열 검사 (v2.0.0에서 유효하지 않음)

**수정 방안**: 테스트 이름 및 검증 내용을 ONNX 모듈 실패로 변경

```python
def test_load_raises_when_onnx_module_fails(self, temp_dir: Path) -> None:
    """load raises ModelError when onnx_tts module fails."""
    model_path = temp_dir / "model"
    model_path.mkdir()

    with patch("src.model.loader.get_settings") as mock_get_settings:
        mock_settings = MagicMock()
        mock_settings.model_path = model_path
        mock_get_settings.return_value = mock_settings

        loader = get_model_loader()

        with patch(
            "src.model.loader.load_text_to_speech",
            side_effect=Exception("ONNX Runtime error")
        ):
            with pytest.raises(ModelError) as exc_info:
                loader.load()

            assert "failed to load" in str(exc_info.value).lower()
```

---

### 1.2 `test_load_success_with_mock`

**문제**: `supertonic.TTS` mock (잘못된 대상)

```python
def test_load_success_with_mock(self, temp_dir: Path) -> None:
    """load succeeds with mocked TTS."""
    model_path = temp_dir / "model"
    model_path.mkdir()
    onnx_dir = model_path / "onnx"
    onnx_dir.mkdir()

    voice_styles_path = temp_dir / "voice_styles"
    voice_styles_path.mkdir()
    (voice_styles_path / "F1.json").write_text("{}")
    (voice_styles_path / "M1.json").write_text("{}")

    with patch("src.model.loader.get_settings") as mock_get_settings:
        mock_settings = MagicMock()
        mock_settings.model_path = model_path
        mock_settings.voice_styles_path = voice_styles_path
        mock_get_settings.return_value = mock_settings

        loader = get_model_loader()

        mock_tts = MagicMock()
        mock_tts.sample_rate = 44100
        mock_style = MagicMock()

        with patch("src.model.loader.load_text_to_speech", return_value=mock_tts):
            with patch("src.model.loader.load_voice_style", return_value=mock_style):
                loader.load()

                assert loader.is_loaded is True
                assert loader.sample_rate == 44100
                assert set(loader.available_voices) == {"F1", "M1"}
```

---

### 1.3 `test_load_idempotent`

```python
def test_load_idempotent(self, temp_dir: Path) -> None:
    """Calling load multiple times is safe."""
    model_path = temp_dir / "model"
    model_path.mkdir()

    voice_styles_path = temp_dir / "voice_styles"
    voice_styles_path.mkdir()
    (voice_styles_path / "F1.json").write_text("{}")

    with patch("src.model.loader.get_settings") as mock_get_settings:
        mock_settings = MagicMock()
        mock_settings.model_path = model_path
        mock_settings.voice_styles_path = voice_styles_path
        mock_get_settings.return_value = mock_settings

        loader = get_model_loader()

        mock_tts = MagicMock()
        mock_tts.sample_rate = 44100
        mock_style = MagicMock()

        with patch(
            "src.model.loader.load_text_to_speech", return_value=mock_tts
        ) as mock_load_tts:
            with patch("src.model.loader.load_voice_style", return_value=mock_style):
                loader.load()
                loader.load()  # Should not raise or create new instance

                mock_load_tts.assert_called_once()
```

---

### 1.4 `test_unload_clears_model`

```python
def test_unload_clears_model(self, temp_dir: Path) -> None:
    """unload clears the loaded model."""
    model_path = temp_dir / "model"
    model_path.mkdir()

    voice_styles_path = temp_dir / "voice_styles"
    voice_styles_path.mkdir()
    (voice_styles_path / "F1.json").write_text("{}")

    with patch("src.model.loader.get_settings") as mock_get_settings:
        mock_settings = MagicMock()
        mock_settings.model_path = model_path
        mock_settings.voice_styles_path = voice_styles_path
        mock_get_settings.return_value = mock_settings

        loader = get_model_loader()

        mock_tts = MagicMock()
        mock_tts.sample_rate = 44100
        mock_style = MagicMock()

        with patch("src.model.loader.load_text_to_speech", return_value=mock_tts):
            with patch("src.model.loader.load_voice_style", return_value=mock_style):
                loader.load()
                assert loader.is_loaded is True

                loader.unload()
                assert loader.is_loaded is False
```

---

### 1.5 `test_warmup_returns_duration`

```python
def test_warmup_returns_duration(self, temp_dir: Path) -> None:
    """warm_up returns synthesis duration."""
    model_path = temp_dir / "model"
    model_path.mkdir()

    voice_styles_path = temp_dir / "voice_styles"
    voice_styles_path.mkdir()
    (voice_styles_path / "F1.json").write_text("{}")

    with patch("src.model.loader.get_settings") as mock_get_settings:
        mock_settings = MagicMock()
        mock_settings.model_path = model_path
        mock_settings.voice_styles_path = voice_styles_path
        mock_get_settings.return_value = mock_settings

        loader = get_model_loader()

        mock_style = MagicMock()
        mock_tts = MagicMock()
        mock_tts.sample_rate = 44100
        # v2.0.0: tts()는 callable, (audio, duration) 반환
        mock_audio = MagicMock()
        mock_duration = MagicMock()
        mock_tts.return_value = (mock_audio, mock_duration)

        with patch("src.model.loader.load_text_to_speech", return_value=mock_tts):
            with patch("src.model.loader.load_voice_style", return_value=mock_style):
                loader.load()
                duration = loader.warm_up()

                assert isinstance(duration, float)
                assert duration >= 0
                assert mock_tts.call_count >= 1  # 다국어 워밍업 (en, ko)
```

---

## Phase 2: test_tts_engine.py 수정 (9개 테스트)

### 2.1 `mock_loader` fixture 수정

v2.0.0에서 `loader.get_voice_style(voice)`를 호출하므로 fixture에 추가:

```python
@pytest.fixture
def mock_loader() -> Generator[MagicMock, None, None]:
    """Create a mock ModelLoader."""
    with patch("src.tts.engine.get_model_loader") as mock_get_loader:
        mock_loader = MagicMock()
        mock_loader.is_loaded = True
        mock_loader.available_voices = ["F1", "F2", "M1", "M2"]

        mock_tts = MagicMock()
        mock_tts.sample_rate = 44100
        mock_loader.get_tts.return_value = mock_tts

        # v2.0.0: get_voice_style() 추가
        mock_style = MagicMock()
        mock_loader.get_voice_style.return_value = mock_style

        mock_get_loader.return_value = mock_loader
        yield mock_loader
```

---

### 2.2-2.10 TTSEngine 테스트 공통 수정 패턴

**v1.x:**
```python
mock_tts.synthesize.return_value = (mock_audio, None)
mock_tts.get_voice_style.assert_called_once_with("F1")
mock_tts.synthesize.assert_called_once()
call_kwargs["total_steps"]
```

**v2.0.0:**
```python
import numpy as np
mock_duration = np.array([1.0])  # duration[0].item() = 1.0
mock_tts.return_value = (mock_audio, mock_duration)
mock_loader.get_voice_style.assert_called_once_with("F1")
mock_tts.assert_called_once()
call_kwargs["total_step"]  # singular
```

### 수정할 테스트 목록

| 테스트 | 주요 변경 |
|--------|----------|
| `test_synthesize_uses_default_options` | mock_tts.return_value, mock_loader.get_voice_style |
| `test_synthesize_with_custom_options` | 동일 |
| `test_synthesize_returns_correct_result` | mock_duration 추가 |
| `test_synthesize_to_file_creates_file` | sf.write mock 추가 |
| `test_synthesize_to_file_creates_parent_dirs` | 동일 |
| `test_synthesize_to_file_accepts_string_path` | 동일 |
| `test_synthesize_from_request` | request 구조 유지 |
| `test_synthesize_to_output_dir_auto_filename` | sf.write mock |
| `test_synthesize_to_output_dir_custom_filename` | 동일 |

---

## Testing Strategy

```bash
# 전체 테스트 실행
uv run pytest tests/test_model_loader.py tests/test_tts_engine.py -v

# 개별 테스트 (디버깅 시)
uv run pytest tests/test_model_loader.py::TestModelLoaderLoadUnload::test_load_success_with_mock -v
```

---

## Risks & Mitigations

| Risk | Severity | Mitigation |
|------|----------|------------|
| Mock 설정 누락 | Medium | 각 테스트마다 필요한 mock 명시적 설정 |
| numpy array vs tensor 타입 불일치 | Low | `np.array([1.0])` 사용으로 `[0].item()` 호환 |
| soundfile mock 누락 | Medium | `synthesize_to_file` 계열에 `sf.write` mock 추가 |

---

## Success Criteria

- [ ] `test_model_loader.py`의 5개 실패 테스트 통과
- [ ] `test_tts_engine.py`의 9개 실패 테스트 통과
- [ ] 기존 통과하던 테스트들이 여전히 통과
- [ ] 전체 테스트 188개 통과

---

## Estimated Work

| Phase | Tasks | Time |
|-------|-------|------|
| Phase 1 | test_model_loader.py (5 tests) | 30분 |
| Phase 2 | test_tts_engine.py (9 tests) | 45분 |
| Verification | 전체 테스트 실행 및 디버깅 | 15분 |
| **Total** | | **1.5시간** |

---

## Implementation Order

1. `mock_loader` fixture 먼저 수정 (여러 테스트에 영향)
2. `test_model_loader.py` 테스트 순서대로 수정
3. `test_tts_engine.py` 테스트 순서대로 수정
4. 전체 테스트 실행하여 검증

---

**작성일**: 2026-01-24
**버전**: 1.0
