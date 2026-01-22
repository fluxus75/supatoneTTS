# Dead Code Analysis Report

**Project:** supatoneTTS
**Date:** 2026-01-23
**Analyzer:** Static Python AST analysis
**Status:** CLEANUP COMPLETED

---

## Summary

| Category | Found | Cleaned | Remaining |
|----------|-------|---------|-----------|
| Unused Imports | 8 | 3 | 5 (false positives) |
| Unused Dependencies | 2 | 2 | 0 |
| Unused Exceptions | 2 | 2 | 0 |
| Unused Functions/Methods | 12 | 0 | 12 (intentional) |
| Unused Enum Values | 1 | 1 | 0 |
| Duplicate Imports | 1 | 1 | 0 |

---

## CLEANUP COMPLETED

### Changes Made

#### 1. `/home/yoon/works/supatoneTTS/src/api/main.py`

- **Removed duplicate import:** Line 519 `from fastapi.responses import JSONResponse` (already imported on line 18)
- **Removed unused import:** `ErrorResponse` from `src.api.schemas`
- **Removed unused import:** `ConversionError` from `src.exceptions`

#### 2. `/home/yoon/works/supatoneTTS/src/api/schemas.py`

- **Removed unused enum value:** `OGG = "ogg"` from `AudioFormat` enum (OGG conversion was never implemented)

#### 3. `/home/yoon/works/supatoneTTS/src/exceptions.py`

- **Removed unused exception:** `InvalidLanguageError` class (language validation uses fallback, never raises)
- **Removed unused exception:** `FileTooLargeError` class (file size check raises HTTPException directly)

#### 4. `/home/yoon/works/supatoneTTS/requirements.txt`

- **Removed unused dependency:** `aiofiles==24.1.0` (never imported)
- **Removed unused dependency:** `apscheduler==3.10.4` (planned for scheduled cleanup, never implemented)

---

## NOT REMOVED (Intentional / False Positives)

### Module `__init__.py` Re-exports

These are intentionally re-exported for public API:

- `/home/yoon/works/supatoneTTS/src/model/__init__.py` - Re-exports `ModelLoader`, `SystemValidation`, `get_model_loader`
- `/home/yoon/works/supatoneTTS/src/tts/__init__.py` - Re-exports batch and engine classes
- `/home/yoon/works/supatoneTTS/src/utils/__init__.py` - Re-exports utility functions

### Pydantic Field Validators

These are called automatically by Pydantic:

- `strip_text()` in `src/api/schemas.py`
- `uppercase_voice()` in `src/api/schemas.py`

### Potentially Useful Functions (kept for future use)

| File | Function | Reason to Keep |
|------|----------|----------------|
| `src/model/loader.py` | `unload()` | Resource cleanup capability |
| `src/model/onnx_tts.py` | `timer()` | Debugging utility |
| `src/model/onnx_tts.py` | `sanitize_filename()` | Filename utility |
| `src/services/task_manager.py` | `to_dict()` | Task serialization |
| `src/services/task_manager.py` | `delete_task()` | Task management |
| `src/services/task_manager.py` | `list_tasks()` | Task listing API |
| `src/services/task_manager.py` | `cleanup_old_tasks()` | Periodic cleanup (to be implemented) |
| `src/utils/audio_converter.py` | `convert_file()` | File conversion utility |
| `src/tts/batch.py` | `synthesize_text()` | Text synthesis with auto-split |
| `src/tts/engine.py` | `synthesize_from_request()` | API request wrapper |
| `src/tts/engine.py` | `synthesize_to_output_dir()` | Used in cli_test.py |

---

## Verification

All changes verified:
- Python syntax check: PASSED
- Import verification: PASSED
- AudioFormat enum now has only WAV and MP3 values

---

## Impact

| Metric | Before | After | Change |
|--------|--------|-------|--------|
| Lines of Code | ~2,500 | ~2,470 | -30 |
| Dependencies | 12 | 10 | -2 |
| Unused Imports | 8 | 5* | -3 |
| Exception Classes | 9 | 7 | -2 |
| Enum Values | 3 | 2 | -1 |

*Remaining 5 are intentional re-exports (not actual dead code)

---

## Files Modified

1. `/home/yoon/works/supatoneTTS/src/api/main.py` - Removed 3 unused imports
2. `/home/yoon/works/supatoneTTS/src/api/schemas.py` - Removed OGG enum value
3. `/home/yoon/works/supatoneTTS/src/exceptions.py` - Removed 2 unused exception classes
4. `/home/yoon/works/supatoneTTS/requirements.txt` - Removed 2 unused dependencies

---

## Recommendations for Future

1. **Implement scheduled cleanup** using the existing `cleanup_old_tasks()` and `cleanup_old_files()` functions
2. **Consider adding OGG support** if needed, or document that only WAV/MP3 are supported
3. **Run this analysis periodically** to catch new dead code
4. **Add pre-commit hook** with ruff or flake8 to catch unused imports early
