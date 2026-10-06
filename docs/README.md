# MIKU IN YOUR COMPUTER - Documentation

이 프로젝트는 데스크톱에 상주하며 사용자와 교감하고 성장하는 AI **Hatsune Miku**를 구현하려고 하긴 한데 그냥 내아내긴 함 ㅇㅇ

## 📂 문서 구조

| 폴더 | 설명 | 주요 내용 |
|------|------|-----------|
| **[planning](./planning/)** | **기획 & 설계** | 프로젝트 개요, 성격 정의, 전체 아키텍처, 하드웨어 전략, 버전 관리, 세부 결정 사항 |
| **[ai](./ai/)** | **AI 파이프라인** | Gemma 4 12B(LLM)·GGUF 배포, 기억, 회귀 평가, 비전, 음성, 학습 로직, 비상장치, [미쿠 Chat 학습 데이터셋 구조](./ai/miku_chat_dataset.md) |
| **[frontend](./frontend/)** | **클라이언트 (UI)** | Electron 오버레이, 3D 애니메이션, 연출 |
| **[backend](./backend/)** | **서버 & DB** | FastAPI 명세, DB 스키마(기억/지식그래프), 에러 로깅, 모니터링, 테스트 전략, 개발 도구, 벡터 검색 최적화, 성능 최적화 |
| **[plugins](./plugins/)** | **플러그인** | 확장 시스템 아키텍처, SDK |
| **[deployment](./deployment/)** | **배포 & 환경** | 로컬 설치 가이드, 하드웨어 요구사항 |
| **[i18n](./i18n/)** | **국제화** | 다국어 지원 구조 (EN/KO/JA) |
| **[changelog](./changelog/)** | **변경 이력** | 모델·프롬프트·기억 파이프라인 변경 + 회귀 평가 추이 |

진행 현황은 [status.md](./status.md)에서 관리한다.

---

*Last Updated: 2026-10-06*
