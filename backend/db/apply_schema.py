#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except ImportError:
    print("psycopg2가 필요합니다: pip install psycopg2-binary")
    sys.exit(1)

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

DB_DIR = Path(__file__).resolve().parent
SCHEMA_DIR = DB_DIR / "schema"

sys.path.insert(0, str(DB_DIR.parent))
from db.config import database_url

BOOTSTRAP_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version     TEXT PRIMARY KEY,
    applied_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    checksum    TEXT
);
ALTER TABLE schema_migrations ADD COLUMN IF NOT EXISTS checksum TEXT;
"""


def get_dsn() -> str:
    env_path = DB_DIR.parent / ".env"
    if load_dotenv:
        load_dotenv(env_path)
        load_dotenv()
    elif "DATABASE_URL" not in os.environ and env_path.is_file():
        sys.exit("backend/.env를 읽으려면 python-dotenv가 필요합니다: pip install python-dotenv")
    return database_url()


def list_sql_files() -> list[Path]:
    return sorted(SCHEMA_DIR.glob("*.sql"))


def read_sql(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def checksum_of(sql: str) -> str:
    return hashlib.sha256(sql.encode("utf-8")).hexdigest()


def bootstrap(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(BOOTSTRAP_SQL)
    conn.commit()


def applied_checksums(conn) -> dict[str, str | None]:
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SELECT * FROM schema_migrations")
        return {row["version"]: row.get("checksum") for row in cur}


def record(cur, version: str, checksum: str) -> None:
    cur.execute(
        """
        INSERT INTO schema_migrations (version, checksum)
        VALUES (%s, %s)
        ON CONFLICT (version) DO UPDATE SET checksum = EXCLUDED.checksum
        """,
        (version, checksum),
    )


def apply_file(conn, path: Path) -> None:
    sql = read_sql(path)
    with conn.cursor() as cur:
        if sql.strip():
            cur.execute(sql)
        record(cur, path.name, checksum_of(sql))
    conn.commit()
    print(f"  ✅ {path.name}")
    for notice in conn.notices:
        if notice.startswith("WARNING"):
            print(f"     {notice.strip()}")
    conn.notices.clear()


def main() -> int:
    parser = argparse.ArgumentParser(description="MIKU DB schema apply")
    parser.add_argument("--dry-run", action="store_true", help="적용 대상만 출력")
    parser.add_argument("--force", action="store_true", help="이미 적용된 파일도 재실행")
    parser.add_argument("--expected-system-identifier", help="스키마 적용 전 확인할 PostgreSQL 인스턴스 식별자")
    parser.add_argument(
        "--accept-changed",
        action="store_true",
        help="적용 후 내용이 바뀐 파일의 체크섬을 현재 내용으로 갱신",
    )
    args = parser.parse_args()

    files = list_sql_files()
    if not files:
        print(f"스키마 파일 없음: {SCHEMA_DIR}")
        return 1

    dsn = get_dsn()
    try:
        psycopg2.extensions.parse_dsn(dsn)
    except psycopg2.Error:
        print("❌ DATABASE_URL 형식이 올바르지 않습니다")
        return 1

    conn = psycopg2.connect(dsn)
    try:
        print(f"📦 DB: {conn.info.host}:{conn.info.port}/{conn.info.dbname}")
        print(f"   SQL 파일 {len(files)}개")
        if args.expected_system_identifier:
            with conn.cursor() as cur:
                cur.execute("SELECT current_database(), system_identifier FROM pg_control_system()")
                database, identifier = cur.fetchone()
            if database != "miku" or str(identifier) != args.expected_system_identifier:
                print("❌ 마이그레이션 대상과 로컬 PostgreSQL 인스턴스가 일치하지 않습니다")
                return 1
        if args.dry_run:
            with conn.cursor() as cur:
                cur.execute("SELECT to_regclass('public.schema_migrations') IS NOT NULL")
                exists = cur.fetchone()[0]
            done = applied_checksums(conn) if exists else {}
            changed = []
            for path in files:
                state = "applied" if path.name in done else "pending"
                stored = done.get(path.name)
                if stored is not None and stored != checksum_of(read_sql(path)):
                    state = "changed"
                    changed.append(path.name)
                print(f"  [dry-run] {path.name} ({state})")
            if changed and not args.accept_changed and not args.force:
                print(f"  ❌ 이미 적용된 파일의 내용이 바뀜: {', '.join(changed)}")
                return 1
            return 0

        bootstrap(conn)
        done = applied_checksums(conn)
        changed = []
        with conn.cursor() as cur:
            for path in files:
                if path.name not in done:
                    continue
                current = checksum_of(read_sql(path))
                stored = done[path.name]
                if stored is None:
                    record(cur, path.name, current)
                    print(f"  📝 {path.name} 체크섬 기록")
                elif stored != current:
                    changed.append(path.name)
                    if args.accept_changed:
                        record(cur, path.name, current)
        conn.commit()

        if changed:
            names = ", ".join(changed)
            if args.accept_changed:
                print(f"  ⚠️  적용 후 내용이 바뀐 파일의 체크섬을 갱신함 (재실행 안 함): {names}")
            elif not args.force:
                print(f"  ❌ 이미 적용된 파일의 내용이 바뀜: {names}")
                print("     기존 DB에는 반영되지 않는다. 변경은 새 번호의 마이그레이션 파일로 추가할 것.")
                print("     의도한 변경이면 --accept-changed 로 체크섬을 갱신한다.")
                return 1

        for path in files:
            if path.name in done and not args.force:
                print(f"  ⏭️  {path.name} (already applied)")
                continue
            try:
                apply_file(conn, path)
            except Exception as exc:
                conn.rollback()
                print(f"  ❌ {path.name}: {exc}")
                return 1
    finally:
        conn.close()

    print("✅ 스키마 적용 완료")
    return 0


if __name__ == "__main__":
    sys.exit(main())
