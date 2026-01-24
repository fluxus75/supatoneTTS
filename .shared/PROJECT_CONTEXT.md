# Project Context: supatoneTTS

## Purpose
로컬 환경에서 동작하는 고품질 TTS(Text-to-Speech) API 서비스

## Core Value Proposition
- **로컬 처리**: 외부 API 의존 없음 (프라이버시, 오프라인 지원)
- **멀티 모델 지원**: Supertonic (CPU, 경량) + Qwen3 (GPU, 고품질)
- **다국어 지원**: 최대 10개 언어 (모델에 따라 다름)
- **유연한 출력**: WAV/MP3 포맷, 다양한 음성 스타일
- **음성 클로닝**: Qwen3 모델에서 지원 (선택적)

## Target Users
- 개인 프로젝트에서 TTS가 필요한 개발자
- 오프라인 환경에서 TTS가 필요한 사용자
- 프라이버시가 중요한 애플리케이션
- 고품질 TTS가 필요한 콘텐츠 제작자

## Technical Constraints
- Python 3.11+ 필수
- ONNX Runtime (Supertonic 모델)
- PyTorch + CUDA (Qwen3 모델, 선택적)
- FFmpeg (MP3 변환시 필요)
- 모델 파일 저장 공간: Supertonic 1-2GB, Qwen3 2-8GB

## Supported Models

| 모델 | 환경 | 언어 | 음성 클로닝 | 샘플레이트 |
|------|------|------|------------|-----------|
| Supertonic | CPU | 5개 (ko,en,es,pt,fr) | X | 44100Hz |
| Qwen3 | GPU | 10개 (+zh,ja,de,ru,it) | O | 24000Hz |

## Success Metrics
- API 응답 시간: 짧은 텍스트 <500ms (Supertonic)
- 테스트 커버리지: 80%+
- 에러율: <0.1%
- 모델 전환 시간: <5s

## Non-Goals
- 실시간 스트리밍 (현재 버전)
- 다중 모델 동시 로드 (메모리 효율 우선)
- 사용자 정의 모델 업로드
