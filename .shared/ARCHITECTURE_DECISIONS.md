# Architecture Decision Records (ADR)

## ADR-001: FastAPI as Web Framework
- **Status**: Accepted
- **Context**: TTS API 서비스를 위한 웹 프레임워크 선택 필요
- **Decision**: FastAPI 선택
- **Rationale**:
  - 비동기 지원 (async/await)
  - 자동 OpenAPI 문서 생성
  - Pydantic 기반 검증
  - 높은 성능
- **Consequences**: Python 3.7+ 필수, ASGI 서버 필요
- **Date**: 2025-01-22

## ADR-002: ONNX Runtime for Inference
- **Status**: Accepted
- **Context**: TTS 모델 추론 엔진 선택
- **Decision**: ONNX Runtime (CPU) 사용
- **Rationale**:
  - CPU 최적화
  - 크로스 플랫폼 지원
  - PyTorch/TensorFlow 의존성 제거
  - 가벼운 배포
- **Consequences**: 모델을 ONNX 포맷으로 변환 필요
- **Date**: 2025-01-22

## ADR-003: Async Task Processing for Long Text
- **Status**: Accepted
- **Context**: 긴 텍스트 처리시 타임아웃 방지
- **Decision**: 100자 이상 텍스트는 비동기 처리
- **Rationale**:
  - 클라이언트 타임아웃 방지
  - 진행 상태 추적 가능
  - 여러 요청 동시 처리
- **Consequences**: Task ID 관리, 결과 파일 저장 필요
- **Date**: 2025-01-22

## ADR-004: Pydantic for Configuration
- **Status**: Accepted
- **Context**: 환경 변수 및 설정 관리
- **Decision**: pydantic-settings 사용
- **Rationale**:
  - 타입 안전성
  - 환경 변수 자동 로딩
  - 검증 내장
- **Consequences**: .env 파일 형식 준수 필요
- **Date**: 2025-01-22

## ADR-005: Text Splitting Strategy
- **Status**: Accepted
- **Context**: 긴 텍스트를 문장 단위로 분리
- **Decision**: 마침표/물음표/느낌표 기준 분리 + 최대 길이 제한
- **Rationale**:
  - 자연스러운 음성 합성
  - 메모리 효율성
  - 중간 결과 저장 가능
- **Consequences**: 언어별 분리 규칙 필요할 수 있음
- **Date**: 2025-01-22

---

## ADR-006: Multi-Model Architecture with Adapter Pattern
- **Status**: Accepted
- **Context**: Qwen3-TTS 모델 추가 요청으로 여러 TTS 모델을 지원해야 함. 각 모델은 다른 특성(CPU/GPU, 언어 수, 음성 클로닝 지원 여부)을 가짐.
- **Decision**: Adapter 패턴 + Registry 패턴 조합
  - `TTSModelProtocol`: 모든 모델이 구현하는 인터페이스
  - `BaseTTSAdapter`: 공통 로직 추상 클래스
  - `ModelRegistry`: 모델 생명주기 관리 싱글톤
- **Rationale**:
  - 인터페이스 분리로 서비스 레이어 변경 최소화
  - 새 모델 추가 시 어댑터만 구현
  - Exclusive 모드로 메모리 효율 관리
  - Protocol 사용으로 정적 타입 검사 지원
- **Alternatives Considered**:
  1. **단순 if/else 분기**: 확장성 부족, 코드 중복
  2. **Factory 패턴만 사용**: 생명주기 관리 부재
  3. **Plugin 시스템**: 오버 엔지니어링, 현재 요구사항에 과함
- **Consequences**:
  - 새 어댑터 파일 추가만으로 모델 확장 가능
  - API 하위 호환성 유지 (model 파라미터 기본값)
  - 테스트 복잡도 증가 (어댑터별 테스트 필요)
- **Date**: 2026-01-24
- **Author**: Claude (Architecture Authority)

## ADR-007: Exclusive Model Loading Strategy
- **Status**: Accepted
- **Context**: GPU 메모리 제한(6GB)으로 여러 모델 동시 로드 불가
- **Decision**: 기본적으로 한 번에 하나의 모델만 로드 (exclusive 모드)
- **Rationale**:
  - Qwen3 0.6B 모델도 4-6GB VRAM 사용
  - Supertonic + Qwen3 동시 로드 시 OOM 위험
  - 모델 전환 빈도가 낮을 것으로 예상
- **Consequences**:
  - 모델 전환 시 약간의 지연 (로드 시간)
  - 설정으로 exclusive 모드 비활성화 가능 (고사양 환경)
- **Date**: 2026-01-24
- **Author**: Claude (Architecture Authority)

## ADR-008: Optional Qwen3 Dependency
- **Status**: Accepted
- **Context**: Qwen3는 torch, transformers 등 무거운 의존성 필요
- **Decision**: Qwen3 어댑터를 선택적으로 로드 (ImportError 시 건너뜀)
- **Rationale**:
  - CPU 전용 환경에서도 서비스 실행 가능
  - 의존성 최소화로 빠른 설치
  - 필요한 사용자만 추가 설치
- **Consequences**:
  - `/api/models`에서 사용 가능한 모델만 표시
  - Qwen3 사용 시 별도 설치 필요: `pip install torch transformers`
- **Date**: 2026-01-24
- **Author**: Claude (Architecture Authority)

## ADR-009: Qwen3 Custom Architecture Extraction for Complete Offline Loading
- **Status**: Accepted (Final 2026-01-25)
- **Context**: Qwen3-TTS는 커스텀 아키텍처(qwen3_tts)를 사용. HuggingFace 스냅샷에는 커스텀 코드 미포함. HF에서 다운로드하지 않고 완전 로컬에서 로드 필요.
- **Decision**: 공식 qwen-tts 패키지 설치 후 내부 코드 추출 → assets/qwen3에 배치 → 로컬 전용 로드
- **Rationale**:
  - 프로젝트 원칙 유지: "No external API calls (local ONNX)" → Qwen3도 완전 로컬
  - ADR-002 일관성: 완전 로컬 기반 모델 로딩
  - qwen-tts 패키지 = 커스텀 코드 소스 (신뢰할 수 있는 Alibaba Qwen 팀)
  - 추출 후 로컬 파일만 사용 → trust_remote_code 불필요 (HF 폴백 없음)
  - 순수 Python 코드 (~4,200줄) 추출 가능, 바이너리 의존성 없음
- **Implementation Details**:
  1. `uv add qwen-tts` (패키지 설치 - 의존성 소스용)
  2. qwen-tts 패키지에서 5개 핵심 파일 추출:
     - configuration_qwen3_tts.py → assets/qwen3/configuration.py
     - processing_qwen3_tts.py → assets/qwen3/processing.py
     - modeling_qwen3_tts.py → assets/qwen3/modeling.py (import 수정)
     - qwen3_tts_tokenizer.py → assets/qwen3/tokenizer.py (import 수정)
     - tokenizer_{12hz,25hz}/ → assets/qwen3/codecs/
  3. `assets/qwen3/loader.py` 작성: 로컬 모델 로드 전용 (HF 폴백 없음)
  4. src/model/adapters/qwen3.py: 커스텀 loader 사용
  5. 모델 가중치: assets/qwen3_weights/에 로컬 저장
- **Constraints**:
  - transformers >=4.57.6 필수 (qwen3_tts 지원)
  - 모델 가중치 다운로드는 1회만 필요 (이후 로컬 캐시)
  - 초기 설정: qwen-tts로 모델 다운로드 → assets/qwen3_weights에 이동 → 패키지 제거 가능
- **Alternatives Rejected**:
  - qwen-tts 패키지만 사용: 패키지 설치 필수, 네트워크 의존
  - 로컬 스냅샷 + trust_remote_code: HF에서 커스텀 코드 미제공으로 불가능
  - Transformers 4.57+ 네이티브: qwen3_tts 미포함
- **Consequences**:
  - 추가 개발 작업: 커스텀 loader.py 구현 필요 (~250줄)
  - assets/qwen3 폴더: 완전 로컬 아카이브 (~4.2MB 코드)
  - assets/qwen3_weights 폴더: 모델 가중치 (처음 1회 다운로드)
  - 배포 후: 완전 오프라인 동작 (네트워크 불필요)
  - qwen-tts 패키지: 설치 선택사항 (개발 시만 필요)
- **Date**: 2026-01-25 (Final)
- **Author**: Claude (Architecture Authority)
- **Review**: Package structure analysis + extractability verification

---

## Template for New ADR
```markdown
## ADR-XXX: [Title]
- **Status**: Proposed / Accepted / Deprecated
- **Context**: 왜 이 결정이 필요한가?
- **Decision**: 무엇을 결정했는가?
- **Rationale**: 왜 이 선택을 했는가?
- **Consequences**: 어떤 영향이 있는가?
- **Date**: YYYY-MM-DD
- **Author**: Claude (Architecture Authority)
```
