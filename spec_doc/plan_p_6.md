# Phase 6: 최적화 상세 계획 (개선판)

## 개요

Phase 6의 목표는 성능 최적화와 리소스 관리입니다:
1. 모델 워밍업 최적화
2. 메모리 효율화
3. 임시 파일 자동 정리

---

## 현재 상태 분석

### 1. 모델 워밍업 (부분적 완료)
- **구현됨**: `startup_event`에서 `model_loader.warm_up()` 호출
- **미흡한 점**:
  - 워밍업 텍스트가 영어("Hello")로 고정됨
  - 한국어 등 다른 언어의 첫 요청 시 추가 지연 발생 가능
  - 워밍업 진행 상태 표시 없음

### 2. 메모리 효율화 (미구현)
- **현재 상황**:
  - 모델은 싱글톤으로 한 번만 로드됨 (OK)
  - `TaskManager._tasks` 딕셔너리가 무한정 누적됨
  - 배치 처리 시 모든 결과를 메모리에 보관
- **문제점**:
  - 장시간 운영 시 메모리 증가
  - 완료된 Task 오브젝트가 정리되지 않음

### 3. 임시 파일 자동 정리 (미구현)
- **현재 상황**:
  - `cleanup_old_files()` 함수 존재 (`file_utils.py:96`)
  - `TaskManager.cleanup_old_tasks()` 메서드 존재 (`task_manager.py:116`)
  - **하지만 주기적 실행 로직이 없음**
- **문제점**:
  - `output/` 디렉토리에 오디오 파일이 계속 쌓임
  - 디스크 공간 고갈 가능성

---

## 상세 구현 계획

### Task 6.1: 주기적 정리 스케줄러 구현

**목표**: 백그라운드에서 주기적으로 오래된 파일과 Task 정리

**파일**: `src/services/cleanup_scheduler.py` (신규)

**구현 내용**:
```python
"""Periodic cleanup scheduler using asyncio."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from src.config import get_settings
from src.utils.file_utils import cleanup_old_files

if TYPE_CHECKING:
    from src.services.task_manager import TaskManager

logger = logging.getLogger(__name__)


class CleanupScheduler:
    """Periodic cleanup scheduler using asyncio.

    Runs cleanup tasks at regular intervals without external dependencies.

    Usage:
        scheduler = CleanupScheduler(task_manager, interval_minutes=30)
        await scheduler.start()
        # ... server runs ...
        await scheduler.stop()
    """

    def __init__(
        self,
        task_manager: TaskManager,
        interval_minutes: int = 30,
    ) -> None:
        self._task_manager = task_manager
        self._interval_seconds = interval_minutes * 60
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._settings = get_settings()

    async def start(self) -> None:
        """Start the cleanup scheduler."""
        if self._running:
            logger.warning("Cleanup scheduler already running")
            return

        self._running = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info(
            "Cleanup scheduler started (interval: %d minutes)",
            self._interval_seconds // 60,
        )

    async def stop(self) -> None:
        """Stop the cleanup scheduler gracefully."""
        self._running = False

        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

        logger.info("Cleanup scheduler stopped")

    async def _run_loop(self) -> None:
        """Main cleanup loop."""
        while self._running:
            try:
                await asyncio.sleep(self._interval_seconds)

                if not self._running:
                    break

                await self._perform_cleanup()

            except asyncio.CancelledError:
                break
            except Exception:
                # Log but don't crash - continue scheduling
                logger.exception("Cleanup task failed, will retry next interval")

    async def _perform_cleanup(self) -> None:
        """Perform the actual cleanup operations."""
        logger.debug("Starting periodic cleanup...")

        max_age = self._settings.temp_file_max_age_hours
        output_dir = self._settings.output_dir

        # 1. Cleanup old files
        files_removed = cleanup_old_files(output_dir, max_age)

        # 2. Cleanup old tasks
        tasks_removed = self._task_manager.cleanup_old_tasks(max_age)

        if files_removed > 0 or tasks_removed > 0:
            logger.info(
                "Periodic cleanup complete: %d files, %d tasks removed",
                files_removed,
                tasks_removed,
            )

    async def run_now(self) -> None:
        """Trigger immediate cleanup (for testing or manual trigger)."""
        await self._perform_cleanup()
```

**주요 개선점**:
1. **예외 격리**: `_run_loop`에서 예외 발생 시 로깅 후 계속 실행
2. **Graceful stop**: `stop()` 메서드에서 CancelledError 처리
3. **Manual trigger**: `run_now()` 메서드로 테스트나 수동 실행 지원
4. **TYPE_CHECKING**: 순환 import 방지

**연동**: `src/api/main.py`
```python
# startup_event에 추가
from src.services.cleanup_scheduler import get_cleanup_scheduler

cleanup_scheduler = get_cleanup_scheduler(task_manager)
await cleanup_scheduler.start()

# shutdown_event에 추가
await cleanup_scheduler.stop()
```

---

### Task 6.2: 워밍업 최적화

**목표**: 다국어 워밍업으로 첫 요청 지연 최소화

**파일**: `src/model/loader.py` (수정)

**변경 내용**:
```python
def warm_up(self, languages: list[str] | None = None) -> float:
    """Warm up model with multi-language texts.

    Performs short synthesis for each language to initialize caches
    and text encoder paths.

    Args:
        languages: Languages to warm up. Default: ["en", "ko"]

    Returns:
        Total warmup duration in seconds.

    Raises:
        ModelError: If model is not loaded.
    """
    if self._tts is None:
        raise ModelError("Model not loaded. Call load() first.")

    if languages is None:
        languages = ["en", "ko"]

    warmup_texts = {
        "en": "Hello world",
        "ko": "안녕하세요",
        "es": "Hola mundo",
        "pt": "Olá mundo",
        "fr": "Bonjour monde",
    }

    logger.info("Warming up TTS model for languages: %s", languages)
    start_time = time.perf_counter()

    style = self.get_voice_style("F1")

    for lang in languages:
        text = warmup_texts.get(lang, "Hello")
        try:
            self._tts(text, lang, style, total_step=2)
            logger.debug("Warmed up language: %s", lang)
        except Exception as e:
            logger.warning("Warmup failed for language %s: %s", lang, e)

    duration = time.perf_counter() - start_time
    logger.info("Warmup completed in %.2fs for %d languages", duration, len(languages))
    return duration
```

**주요 개선점**:
1. **언어별 예외 처리**: 특정 언어 워밍업 실패 시 다른 언어는 계속 진행
2. **설정 가능한 언어**: 기본값은 en, ko (가장 많이 사용될 것으로 예상)
3. **로깅 개선**: 워밍업 시작/완료/개별 언어 로그

---

### Task 6.3: 메모리 효율화

**목표**: 장시간 운영 시 메모리 누적 방지

**파일**: `src/services/task_manager.py` (수정)

**변경 내용**:

1. **Task 개수 제한 및 LRU 정리**:
```python
@dataclass
class TaskManager:
    """Manages async TTS task state with memory limits."""

    _tasks: dict[str, Task] = field(default_factory=dict)
    _max_tasks: int = 1000  # Maximum tasks to keep

    def create_task(self, request_data: dict[str, Any]) -> Task:
        """Create a new task and return it.

        Automatically evicts oldest completed tasks if at capacity.
        """
        # Evict oldest completed tasks if at capacity
        if len(self._tasks) >= self._max_tasks:
            self._evict_oldest_completed()

        # ... 기존 로직

    def _evict_oldest_completed(self) -> int:
        """Remove oldest completed tasks to make room.

        Returns:
            Number of tasks evicted.
        """
        completed = [
            t for t in self._tasks.values()
            if t.status in (TaskStatus.COMPLETED, TaskStatus.FAILED)
        ]

        if not completed:
            logger.warning(
                "Task limit reached (%d) but no completed tasks to evict",
                self._max_tasks,
            )
            return 0

        # Sort by updated_at and remove oldest 10%
        completed.sort(key=lambda t: t.updated_at)
        to_remove = max(1, len(completed) // 10)

        for task in completed[:to_remove]:
            del self._tasks[task.task_id]

        logger.info("Evicted %d old tasks to free memory", to_remove)
        return to_remove
```

2. **완료된 Task의 request_data 최소화**:
```python
def complete_task(self, task_id: str, file_path: Path) -> Task:
    """Mark task as completed with result file.

    Clears request_data to save memory (original request no longer needed).
    """
    task = self.get_task(task_id)
    return self._update_task(
        task,
        status=TaskStatus.COMPLETED,
        progress=100,
        file_path=file_path,
        request_data={},  # Clear to save memory
    )
```

**참고**: 기존 계획의 `gc.collect()` 호출은 **권장하지 않음**
- Python GC는 자동으로 동작하며, 명시적 호출은 성능 저하 유발
- 대신 데이터 구조 최적화로 메모리 사용량 자체를 줄이는 것이 효과적

---

### Task 6.4: Graceful Shutdown 강화

**목표**: 서버 종료 시 리소스 안전하게 정리

**파일**: `src/api/main.py` (수정)

**변경 내용**:
```python
@app.on_event("shutdown")
async def shutdown_event() -> None:
    """Application shutdown: cleanup resources."""
    logger.info("Shutting down Supertonic TTS service...")

    # 1. Stop cleanup scheduler first
    await cleanup_scheduler.stop()

    # 2. Log pending tasks (FastAPI BackgroundTasks handles completion)
    pending = task_manager.list_tasks(status=TaskStatus.PROCESSING)
    if pending:
        logger.info(
            "Server shutting down with %d tasks in progress. "
            "FastAPI will wait for background tasks to complete.",
            len(pending),
        )

    # 3. Optional: Clean up old files (configurable)
    if settings.cleanup_on_shutdown:
        from src.utils.file_utils import cleanup_old_files
        cleanup_old_files(settings.output_dir, max_age_hours=0)
        logger.info("Cleaned up all output files on shutdown")

    # 4. Unload model to free memory
    model_loader.unload()

    logger.info("Shutdown complete")
```

---

### Task 6.5: 설정 추가

**목표**: 정리 관련 설정 값 추가

**파일**: `src/config.py` (수정)

**변경 내용**:
```python
class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # ... 기존 설정 ...

    # Cleanup settings
    temp_file_max_age_hours: int = 1
    cleanup_interval_minutes: int = 30  # NEW: Cleanup scheduler interval
    max_tasks: int = 1000               # NEW: Maximum tasks to keep in memory
    cleanup_on_shutdown: bool = False   # NEW: Clean all files on shutdown
```

**환경 변수 예시**:
```bash
TTS_CLEANUP_INTERVAL_MINUTES=15  # 15분마다 정리
TTS_MAX_TASKS=500                # 최대 500개 Task
TTS_CLEANUP_ON_SHUTDOWN=true     # 종료 시 모든 파일 삭제
```

---

### Task 6.6: Task-파일 연관 관리 (추가)

**목표**: 다중 파일 생성 시 정리 누락 방지

**파일**: `src/services/task_manager.py` (수정)

**변경 내용**:
```python
@dataclass
class Task:
    """Represents an async TTS task."""

    task_id: str
    status: TaskStatus
    progress: int
    created_at: datetime
    updated_at: datetime
    request_data: dict[str, Any]
    file_path: Path | None = None
    output_files: tuple[Path, ...] = ()  # NEW: All generated files
    error: str | None = None
```

```python
def cleanup_task_files(self, task_id: str) -> int:
    """Remove all files associated with a task.

    Args:
        task_id: Task ID to clean up.

    Returns:
        Number of files removed.
    """
    task = self._tasks.get(task_id)
    if task is None:
        return 0

    removed = 0

    # Remove individual output files
    for file_path in task.output_files:
        if file_path.exists():
            try:
                file_path.unlink()
                removed += 1
            except Exception as e:
                logger.warning("Failed to remove %s: %s", file_path, e)

    # Remove main file (ZIP or single file)
    if task.file_path and task.file_path.exists():
        try:
            task.file_path.unlink()
            removed += 1
        except Exception as e:
            logger.warning("Failed to remove %s: %s", task.file_path, e)

    return removed
```

**연동**: `cleanup_old_tasks()`에서 파일도 함께 정리
```python
def cleanup_old_tasks(self, max_age_hours: int) -> int:
    """Remove tasks older than max_age_hours and their files."""
    now = datetime.now()
    old_task_ids = [
        task_id
        for task_id, task in self._tasks.items()
        if (now - task.created_at).total_seconds() > max_age_hours * 3600
    ]

    total_files_removed = 0
    for task_id in old_task_ids:
        total_files_removed += self.cleanup_task_files(task_id)
        del self._tasks[task_id]

    if old_task_ids:
        logger.info(
            "Cleaned up %d old tasks, %d files removed",
            len(old_task_ids),
            total_files_removed,
        )

    return len(old_task_ids)
```

---

## 테스트 계획

### 단위 테스트

| 파일 | 테스트 항목 | 예상 개수 |
|------|------------|----------|
| `test_cleanup_scheduler.py` | 스케줄러 시작/중지, 정리 실행, 예외 격리 | 10 |
| `test_model_loader.py` | 다국어 워밍업, 언어별 예외 처리 | 4 |
| `test_task_manager.py` | Task 제한, 자동 정리, 파일 연관 정리 | 8 |
| `test_api.py` | Graceful shutdown | 2 |

**예상 추가 테스트**: 약 24개

---

## 구현 순서

```
6.5 설정 추가 ──→ 6.1 주기적 정리 스케줄러
      │                    │
      ▼                    ▼
6.6 Task-파일 연관 ──→ 6.4 Graceful Shutdown
                           │
                           ▼
                    6.2 워밍업 최적화
                           │
                           ▼
                    6.3 메모리 효율화
```

**권장 구현 순서**:
1. **6.5** 설정 추가 (다른 작업의 기반) - 15분
2. **6.6** Task-파일 연관 관리 (정리 기능 전제 조건) - 30분
3. **6.1** 주기적 정리 스케줄러 (핵심 기능) - 1시간
4. **6.4** Graceful Shutdown (스케줄러 연동) - 30분
5. **6.2** 워밍업 최적화 (독립적) - 30분
6. **6.3** 메모리 효율화 (세부 최적화) - 1시간
7. **테스트 작성** - 2시간

---

## 예상 작업량

| Task | 예상 시간 | 복잡도 | 위험도 |
|------|----------|--------|--------|
| 6.5 설정 추가 | 15분 | 하 | 낮음 |
| 6.6 Task-파일 연관 | 30분 | 중 | 중간 |
| 6.1 정리 스케줄러 | 1시간 | 중 | 중간 |
| 6.4 Graceful Shutdown | 30분 | 하 | 낮음 |
| 6.2 워밍업 최적화 | 30분 | 하 | 낮음 |
| 6.3 메모리 효율화 | 1시간 | 중 | 중간 |
| 테스트 작성 | 2시간 | 중 | 낮음 |

**총 예상**: 약 6-7시간

---

## 검증 기준

### 성능 목표

| 항목 | 현재 | 목표 |
|------|------|------|
| 서버 시작 | ~5초 | < 7초 (다국어 워밍업 포함) |
| 메모리 (1000 Task 후) | 무제한 증가 | 안정적 (Task 제한으로) |
| 디스크 사용량 (24시간) | 무제한 증가 | 자동 정리 |

### 기능 체크리스트

- [ ] 30분마다 오래된 파일 자동 정리
- [ ] 30분마다 오래된 Task 자동 정리
- [ ] 1000개 Task 초과 시 오래된 것 자동 삭제
- [ ] 서버 시작 시 en, ko 워밍업
- [ ] 서버 종료 시 정리 스케줄러 안전하게 중지
- [ ] 환경 변수로 정리 주기 설정 가능
- [ ] Task 삭제 시 연관 파일도 함께 삭제

---

## 위험 요소 및 대응

| 위험 | 영향 | 대응 |
|------|------|------|
| asyncio 스케줄러 오류 | 정리 실패 | try-except로 격리, 로그 기록, 다음 주기 재시도 |
| 파일 삭제 중 다운로드 요청 | 404 에러 | Task 상태가 COMPLETED인지 확인 후 파일 존재 확인 |
| 워밍업 시간 증가 | 서버 시작 지연 | 워밍업 언어 수 제한 (기본 2개) |
| Task 정리 시 진행 중 Task 영향 | 데이터 손실 | PENDING/PROCESSING 상태는 정리 대상에서 제외 |

---

## 파일 변경 목록

| 파일 | 변경 유형 | 설명 |
|------|----------|------|
| `src/config.py` | 수정 | 3개 설정 추가 |
| `src/services/cleanup_scheduler.py` | 신규 | 정리 스케줄러 |
| `src/services/task_manager.py` | 수정 | Task 제한, 파일 연관 |
| `src/model/loader.py` | 수정 | 다국어 워밍업 |
| `src/api/main.py` | 수정 | Graceful shutdown |
| `tests/test_cleanup_scheduler.py` | 신규 | 테스트 |

---

## 기존 계획 대비 개선점

| 항목 | 기존 계획 | 개선 계획 |
|------|----------|----------|
| Task-파일 연관 | 없음 | `output_files` 필드 추가, `cleanup_task_files()` 메서드 |
| 예외 처리 | 언급만 | 구체적 구현 코드 제공 |
| gc.collect() | 10개마다 호출 | 제거 (불필요한 성능 저하) |
| 배치 정리 | 1개씩 | 10%씩 배치 정리 |
| 작업 시간 | 8-10시간 | 6-7시간 (현실적 추정) |

---

**작성일**: 2026-01-24
**버전**: 2.0
**변경사항**:
- v1.0: 초기 계획 작성
- v2.0: planner agent 분석 후 개선
  - Task-파일 연관 관리 추가 (Task 6.6)
  - 예외 처리 강화
  - gc.collect() 제거 권장
  - 배치 정리 로직 개선
  - 작업 시간 추정 현실화 (6-7시간)
