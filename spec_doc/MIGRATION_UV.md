# UV Package Manager Migration Guide

**Completed**: 2026-01-24
**Status**: Full migration completed

---

## Summary of Changes

The supatoneTTS project has been fully migrated from pip + requirements.txt to the **uv** package manager.

### What Changed

1. **pyproject.toml**: Consolidated all dependencies (previously scattered across requirements.txt)
   - Core dependencies: 11 packages
   - Optional [dev]: pytest, pytest-asyncio, httpx, ruff
   - Optional [qwen3]: torch, transformers (for GPU support)

2. **.python-version**: Created to enforce Python 3.12
   - uv automatically uses this version
   - Ensures consistent development environment

3. **Documentation**: Updated all setup guides to use `uv` commands

4. **requirements.txt**: Marked as deprecated (kept for backward compatibility)

---

## Installation Commands Cheat Sheet

### Basic Installation (core dependencies only)
```bash
uv sync
```

### With Development Tools (testing, linting)
```bash
uv sync --all-extras
```
Installs: core + dev (pytest, ruff, etc)

### With Qwen3 GPU Support
```bash
uv sync --extra qwen3
```
Installs: core + torch, transformers

### With Everything (dev + qwen3)
```bash
uv sync --all-extras
# Then additionally:
uv sync --extra qwen3
# Or simply use both flags:
uv sync --all-extras --extra qwen3
```

### Running Commands
```bash
# Tests
uv run pytest tests/

# Specific test
uv run pytest tests/test_api.py -v

# Linting
uv run ruff check src/

# Python scripts
uv run python script.py

# Interactive shell
uv run python
```

---

## Key Benefits of uv

1. **Speed**: 10-100x faster than pip
2. **Better Dependency Resolution**: Handles conflicts more intelligently
3. **Lock File**: `uv.lock` ensures reproducible installs
4. **Python Management**: Automatic Python version handling via `.python-version`
5. **Unified Interface**: One tool for all package operations

---

## Dependency Organization

### Core Dependencies (11 packages)
Essential for running the TTS service:
- **API**: fastapi, uvicorn, python-multipart
- **TTS**: supertonic, onnxruntime
- **Audio**: soundfile, pydub, numpy
- **Config**: pydantic-settings
- **Async**: aiofiles, apscheduler

### [dev] Optional Dependencies (4 packages)
For development and testing:
- **Testing**: pytest, pytest-asyncio, httpx
- **Linting**: ruff

### [qwen3] Optional Dependencies (2 packages)
For GPU-based TTS models:
- torch>=2.0.0
- transformers>=4.30.0

---

## Verification Checklist

After migration, verify everything works:

```bash
# 1. Install dependencies
uv sync

# 2. Check imports
uv run python -c "import fastapi, onnxruntime, soundfile; print('OK')"

# 3. Run tests
uv run pytest tests/ -v

# 4. Lint code
uv run ruff check src/

# 5. Test with all extras
uv sync --all-extras
uv run pytest tests/
```

---

## Python Version Requirements

- **Minimum**: Python 3.12
- **Specified in**: `pyproject.toml` (requires-python = ">=3.12")
- **Enforced by**: `.python-version` file (uv reads this automatically)

---

## Backward Compatibility

**requirements.txt** is still present for backward compatibility but deprecated:
- Use `uv sync` instead
- File kept for users who haven't migrated yet
- Can be removed in a future major release

To migrate from requirements.txt to uv:
1. Install uv: `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. Run: `uv sync`
3. That's it! uv uses pyproject.toml automatically

---

## Docker Deployment

Updated Dockerfile now uses Python 3.12 and uv:

```dockerfile
FROM python:3.12-slim
WORKDIR /app

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

# Copy project files
COPY . .

# Install dependencies
RUN ~/.local/bin/uv sync --frozen

# Run server
CMD [".venv/bin/python", "-m", "src.api.main"]
```

Benefits:
- Smaller image (slim Python 3.12)
- Faster builds (uv is faster than pip)
- Reproducible builds (uv.lock ensures exact versions)

---

## FAQ

### Q: Do I need to keep requirements.txt?
**A**: No, it's deprecated. Use `uv sync` instead. It will be removed in a future release.

### Q: Why Python 3.12 minimum?
**A**: Cleaner syntax, better performance, latest stable release with long-term support.

### Q: Can I still use pip?
**A**: Not recommended. The project is optimized for uv. If you must use pip:
```bash
pip install -r requirements.txt  # Not recommended
```

### Q: What about CI/CD pipelines?
**A**: Update them to use `uv` instead of `pip`:
```yaml
# Before
- run: pip install -r requirements.txt
- run: pytest tests/

# After
- run: uv sync --all-extras
- run: uv run pytest tests/
```

### Q: How do I add a new dependency?
**A**: Use uv:
```bash
# Add to core dependencies
uv add package-name

# Add to [dev] extras
uv add --dev package-name

# Add to [qwen3] extras
uv add --optional qwen3 package-name
```

### Q: Where's the lock file?
**A**: It's automatically generated and maintained by uv in `uv.lock`. Commit this file to git for reproducible installs.

---

## Migration Timeline

- **2026-01-24**: Full migration completed
  - pyproject.toml: All dependencies consolidated
  - .python-version: Python 3.12 enforcement added
  - Documentation: Updated to use uv commands
  - requirements.txt: Marked as deprecated

---

## Related Documentation

- [AGENTS.md](../AGENTS.md) - Build & test commands
- [spec_doc/dev_env_setup.md](./dev_env_setup.md) - Development environment setup
- [spec_doc/plan_1.md](./plan_1.md) - Project plan with uv migration note
- [docs/E2E_TEST_GUIDE.md](../docs/E2E_TEST_GUIDE.md) - Testing with uv
- [spec_doc/reference_1.md](./reference_1.md) - Docker deployment with uv
