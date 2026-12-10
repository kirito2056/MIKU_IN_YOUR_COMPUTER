#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
LOCAL_HOSTS = {"localhost", "127.0.0.1"}


def run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    check: bool = True,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=cwd or ROOT, check=check, env=env)


def wait_postgres_healthy(timeout_sec: int = 90) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        proc = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Health.Status}}", "miku-postgres"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if proc.stdout.strip() == "healthy":
            return
        time.sleep(2)
    raise RuntimeError("postgres healthcheck timeout")


def published_port() -> int:
    proc = subprocess.run(
        ["docker", "compose", "port", "postgres", "5432"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return int(proc.stdout.strip().rsplit(":", 1)[-1])


def migration_dsn() -> str:
    sys.path.insert(0, str(BACKEND))
    from db.apply_schema import get_dsn

    return get_dsn()


def targets_local_postgres(dsn: str, port: int) -> bool:
    from psycopg2.extensions import parse_dsn

    target = parse_dsn(dsn)
    return (
        target.get("host") in LOCAL_HOSTS
        and target.get("hostaddr", "127.0.0.1") == "127.0.0.1"
        and int(target.get("port", 5432)) == port
        and target.get("dbname") == "miku"
    )


def postgres_identity() -> str:
    proc = subprocess.run(
        [
            "docker", "exec", "miku-postgres", "psql", "-U", "miku", "-d", "miku",
            "-Atc", "SELECT system_identifier FROM pg_control_system()",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    expected = proc.stdout.strip()
    if not expected.isdigit():
        raise RuntimeError("로컬 PostgreSQL 인스턴스 식별자를 확인할 수 없습니다")
    return expected


def main() -> int:
    parser = argparse.ArgumentParser(description="MIKU dev DB bootstrap (Docker)")
    parser.add_argument("--reset", action="store_true", help="docker compose down -v 후 재생성")
    args = parser.parse_args()

    if shutil.which("docker") is None:
        print("docker 명령을 찾을 수 없습니다. Docker Desktop을 설치·실행하세요.")
        return 1

    try:
        if args.reset:
            print("DB volume 삭제 후 재생성...")
            run(["docker", "compose", "down", "-v"])

        print("postgres 기동...")
        run(["docker", "compose", "up", "-d", "postgres"])

        print("healthcheck 대기...")
        wait_postgres_healthy()
    except (subprocess.CalledProcessError, RuntimeError) as exc:
        print(f"❌ {exc}")
        return 1

    env_file = BACKEND / ".env"
    env_example = BACKEND / ".env.example"
    if not env_file.exists() and env_example.exists():
        env_file.write_text(env_example.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"생성됨: {env_file}")

    try:
        dsn = migration_dsn()
        port = published_port()
        local = targets_local_postgres(dsn, port)
    except Exception:
        print("❌ 스키마 적용 대상 확인 실패. DATABASE_URL과 Docker 포트 설정을 확인하세요.")
        return 1
    if not local:
        print(
            f"❌ DATABASE_URL이 방금 띄운 로컬 PostgreSQL(localhost:{port})을 가리키지 않아 스키마를 적용하지 않습니다. "
            "셸에 남은 DATABASE_URL 또는 backend/.env를 확인하세요. "
            "다른 DB에 적용하려면 backend에서 python db/apply_schema.py 를 직접 실행하세요."
        )
        return 1

    from psycopg2.extensions import make_dsn

    dsn = make_dsn(dsn, hostaddr="127.0.0.1")
    try:
        expected_identifier = postgres_identity()
    except Exception as exc:
        print(f"❌ PostgreSQL 인스턴스 확인 실패: {exc}")
        return 1
    print("스키마 적용...")
    apply = run(
        [sys.executable, "db/apply_schema.py", "--expected-system-identifier", expected_identifier],
        cwd=BACKEND,
        check=False,
        env={**os.environ, "DATABASE_URL": dsn},
    )
    if apply.returncode != 0:
        return apply.returncode

    print(r"완료. 확인: docker compose exec postgres psql -U miku -d miku -c '\dt'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
