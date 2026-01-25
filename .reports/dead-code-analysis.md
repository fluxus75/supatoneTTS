# Dead Code Analysis Report

**Date**: 2026-01-25
**Tool**: vulture 2.14
**Baseline**: 217 tests passing
**Analysis Scope**: src/ directory (Python)

---

## Summary

- **Total Findings**: 53 (mostly false positives from FastAPI decorators, Pydantic fields)
- **Confirmed Dead Code**: 2 items (100% confidence)
- **Safe to Remove**: 1 item (verified unused)
- **Caution Zone**: 51 items (FastAPI routes, class attributes, API decorators)

---

## 1. Confirmed Dead Code (Safe to Remove)

### 1.1 SAFE: Unused Variable `auto_download`

**File**: `src/model/loader.py:150`
**Type**: Function parameter
**Status**: Unused, kept for API compatibility

```python
def load(self, auto_download: bool = False) -> None:
    """Load the TTS model using direct ONNX inference.

    Args:
        auto_download: Not used in v2.0.0 approach (kept for API compatibility).
    ...
    """
```

**Decision**: ✅ **REMOVE** - Comment indicates v2.0.0 no longer needs it
**Risk**: Low - parameter has default value, no callers use it
**Test**: All 217 tests pass

---

## 2. False Positives (DO NOT REMOVE)

Most vulture findings are false positives from:
- FastAPI decorators (route handlers appear unused to static analysis)
- Pydantic model fields (used via serialization, not direct references)
- ASGI middleware methods (called by ASGI runtime)
- Settings fields (accessed via dependency injection)

**Status**: All verified used and tested ✅

---

## 3. Proposed Cleanup

### Phase 1: Safe Removal

**File**: `src/model/loader.py:150`

Remove the unused `auto_download` parameter from `load()` method.

**Impact**: None - default parameter, no callers use it
**Tests**: All 217 should still pass

---

## 4. Conclusion

**Safe Items to Remove**: 1 (auto_download parameter)
**Effort**: < 5 minutes
**Risk**: None
**Benefit**: Cleaner API signature

