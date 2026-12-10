# MIKU Database (PostgreSQL 17 + pgvector)

Phase 2 메모리 계층(L1/L2/L3)의 **L2 중기 기억** 저장소입니다.  
설계 근거: [docs/backend/db.md](../../docs/backend/db.md), [docs/planning/06_hardware_memory_strategy.md](../../docs/planning/06_hardware_memory_strategy.md)

## 메모리 계층 ↔ 테이블

| 계층 | 저장 | 테이블 | 비고 |
|------|------|--------|------|
| **L1** | RAM | - | 대화(Conversation) 객체 안의 최근 턴 |
| **L2** | SSD / PostgreSQL | `conversation_turns`, `conversation_summaries`, `knowledge_facts` | pgvector RAG |
| **L3** | HDD Vault | `conversation_turns.vault_path` | `vault_status=archived` |

---

## 빠른 시작 (Windows + Docker — 권장)

**Docker Desktop for Windows**로 pgvector 포함 PostgreSQL 17을 띄웁니다.  
네이티브 PostgreSQL 설치·Stack Builder 없이 동일 스키마를 쓸 수 있습니다.

### 사전 준비

1. [Docker Desktop for Windows](https://docs.docker.com/desktop/setup/install/windows-install/) 설치
2. Docker Desktop **실행** (트레이 아이콘 Running 상태)
3. PowerShell에서 `docker compose version` 확인

### 1. DB 컨테이너 기동

프로젝트 루트:

```powershell
docker compose up -d postgres
docker compose ps
```

- 이미지: `pgvector/pgvector:pg17`
- 포트: `localhost:5433` (루트 `.env`의 `POSTGRES_HOST_PORT`)
- 계정: `miku` / `miku` (비밀번호는 루트 `.env`의 `POSTGRES_PASSWORD`로 변경 가능), DB: `miku`
- 스키마는 컨테이너가 아니라 `python db/apply_schema.py`로만 적용한다

### 2. 스키마 적용 (호스트 Python)

최초 기동, 볼륨 초기화, 새 마이그레이션 추가 후 모두 같은 명령:

```powershell
cd backend
pip install psycopg2-binary

# backend\.env (backend\.env.example 참고)
# DATABASE_URL=postgresql://miku:miku@localhost:5433/miku

python db/apply_schema.py --dry-run
python db/apply_schema.py
```

한 번에:

```powershell
python scripts/dev_db.py
python scripts/dev_db.py --reset   # DB volume 초기화
```

`dev_db.py`는 `DATABASE_URL`의 호스트가 `localhost` 또는 `127.0.0.1`이고, 포트가 컨테이너의 게시 포트이며, DB 이름이 `miku`인지 확인한다. 스키마를 적용하는 연결은 `127.0.0.1`로 고정한다. 첫 쓰기 전에 그 연결에서 읽은 PostgreSQL 시스템 식별자를 상태 확인이 끝난 컨테이너의 식별자와 비교한다. 식별자 조회에는 `pg_control_system()` 실행 권한이 필요하다.

### 3. 연결 확인

```powershell
docker compose exec postgres psql -U miku -d miku -c "\dt"
```

### Windows 경로 (기획 · Vault 파일)

| 용도 | 경로 |
|------|------|
| Docker DB 볼륨 | Docker volume `miku_pgdata` (WSL2 디스크 내부) |
| HDD Vault (파일) | `D:\MIKU_DATA\vault\` |
| 모델 | `D:\MIKU_DATA\models\` |

> LLM/GPU 작업은 **호스트 Windows**에서 그대로 실행하고, **DB만 Docker**에 두는 구성을 권장합니다.

### DB 초기화 (데이터 전부 삭제)

```powershell
python scripts/dev_db.py --reset
```

`--reset`은 PostgreSQL 컨테이너와 Compose가 관리하는 데이터 볼륨만 지우고 다시 만든다. 다른 서비스와 볼륨은 그대로 둔다.

---

## 대안: Windows 네이티브 PostgreSQL

Docker Desktop을 쓰지 않을 때만 [PostgreSQL 17 Windows 설치](https://www.postgresql.org/download/windows/) + Stack Builder pgvector 후, 동일하게 `python db/apply_schema.py` 실행.

---

## 스키마 파일 순서

| 파일 | 내용 |
|------|------|
| `001_extensions.sql` | vector, pgcrypto, schema_migrations |
| `002_types.sql` | speaker_role, memory_tier, vault_status |
| `003_identity.sql` | users |
| `004_sessions.sql` | chat_sessions |
| `005_short_term.sql` | (비어 있음, 기존 DB 이력 유지용) |
| `006_conversations.sql` | conversation_turns, conversation_summaries |
| `007_knowledge.sql` | knowledge_facts |
| `008_diary_media.sql` | (비어 있음, 기존 DB 이력 유지용) |
| `009_system.sql` | (비어 있음, 기존 DB 이력 유지용) |
| `010_indexes.sql` | conversation_summaries HNSW |
| `011_seed_dev.sql` | 기본 사용자 (device_id `local`) |
| `012_recall_indexes.sql` | 회상용 partial HNSW (user 턴, 활성 사실) + session_id / source_turn_id 인덱스 |
| `013_fact_unique.sql` | 활성 사실 (user, subject, predicate, object) 유일 인덱스 |
| `014_drop_unused.sql` | 미사용 테이블·`embedding_vec` domain 제거, `dev-local` 시드 사용자 정리 |

## 마이그레이션 규칙

- `apply_schema.py`는 적용한 파일의 체크섬을 `schema_migrations.checksum`에 기록한다
- 이미 적용된 파일의 내용이 바뀌면 실패한다. 기존 DB에 반영할 변경은 새 번호 파일로 추가한다
- 의도한 변경(새 DB 전용 정리 등)이면 `--accept-changed`로 체크섬만 갱신한다
- `013_fact_unique.sql`은 중복 사실 중 임베딩이 있는 최신 행을, 임베딩이 모두 없으면 최신 행을 남긴다. 이미 013을 적용한 DB는 체크섬 변경 목록을 검토한 뒤 `--accept-changed`로 기록을 갱신한다. 이전 버전이 이미 지운 행은 복구되지 않는다.
- `apply_schema.py --dry-run`도 체크섬을 비교해 바뀐 파일을 `changed`로 표시하고, `--force`나 `--accept-changed`가 없으면 종료 코드 1을 반환한다. 접속 로그에는 실제 연결의 호스트·포트·DB 이름만 출력한다.
- `014_drop_unused.sql`은 삭제 후보 테이블에 `ACCESS EXCLUSIVE` 잠금을 잡은 뒤 비었는지 검사한다. 초기 사용자 정리에서는 해당 사용자 행과 기본 성장 수치 행도 검사 전에 잠근다. 이미 014를 적용한 DB는 체크섬 변경 목록을 검토한 뒤 `python db/apply_schema.py --accept-changed`로 기록을 갱신할 수 있다.

## 벡터 검색

- 거리: **cosine** (`vector_cosine_ops`)
- 임베딩 차원: **768**. 컬럼은 `vector(768)`로 직접 선언한다 (domain을 쓰면 pgvector 인덱스가 차원을 읽지 못함)
- 회상 쿼리는 `hnsw.iterative_scan = relaxed_order`, `hnsw.ef_search = 100`으로 실행해 필터 후 결과가 모자라지 않게 한다

## RAG 검색 예시

```sql
SELECT id, speaker, content,
       1 - (embedding <=> :query_vec) AS similarity
FROM conversation_turns
WHERE user_id = :uid
  AND embedding IS NOT NULL
  AND vault_status = 'active'
ORDER BY embedding <=> :query_vec
LIMIT 5;
```
