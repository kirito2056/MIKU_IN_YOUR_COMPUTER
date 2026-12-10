import sqlite3
import sys
from contextlib import closing
from unittest.mock import Mock

import pytest

from db import apply_schema


def test_missing_dotenv_stops_before_connecting(monkeypatch, tmp_path):
    monkeypatch.setattr(apply_schema, "DB_DIR", tmp_path / "db")
    monkeypatch.setattr(apply_schema, "load_dotenv", None)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    (tmp_path / ".env").write_text("DATABASE_URL=postgresql:///custom\n", encoding="utf-8")
    connect = Mock()
    monkeypatch.setattr(apply_schema.psycopg2, "connect", connect)
    monkeypatch.setattr(sys, "argv", ["apply_schema.py"])

    with pytest.raises(SystemExit, match="python-dotenv"):
        apply_schema.main()
    connect.assert_not_called()


def test_explicit_dsn_takes_precedence_without_dotenv(monkeypatch, tmp_path):
    monkeypatch.setattr(apply_schema, "DB_DIR", tmp_path / "db")
    monkeypatch.setattr(apply_schema, "load_dotenv", None)
    monkeypatch.setenv("DATABASE_URL", "postgresql:///custom")
    (tmp_path / ".env").write_text("DATABASE_URL=postgresql:///other\n", encoding="utf-8")
    assert apply_schema.get_dsn() == "postgresql:///custom"


@pytest.fixture
def migration_history(tmp_path, monkeypatch):
    with closing(sqlite3.connect(":memory:")) as history:
        def cursor(cursor_factory=None):
            cur = history.cursor()
            if cursor_factory is apply_schema.RealDictCursor:
                cur.row_factory = lambda c, row: dict(zip((col[0] for col in c.description), row))
            return closing(cur)

        conn = Mock()
        conn.cursor.side_effect = cursor
        conn.info.host, conn.info.port, conn.info.dbname = "localhost", 5433, "miku"
        monkeypatch.setattr(apply_schema.psycopg2, "connect", Mock(return_value=conn))
        monkeypatch.setattr(apply_schema, "SCHEMA_DIR", tmp_path)
        history.create_function("to_regclass", 1, lambda _: "schema_migrations")
        history.execute("CREATE TABLE schema_migrations (version TEXT, applied_at TEXT)")
        history.execute("INSERT INTO schema_migrations VALUES ('001.sql', '2026-01-01')")
        (tmp_path / "001.sql").write_text("SELECT 1;\n", encoding="utf-8")
        (tmp_path / "002.sql").write_text("SELECT 2;\n", encoding="utf-8")
        yield history
        conn.commit.assert_not_called()
        conn.close.assert_called_once_with()


@pytest.mark.parametrize("dsn", [
    "postgresql://miku@localhost/miku?password=log-secret",
    "host=localhost dbname=miku password='log-secret'",
])
def test_dry_run_legacy_history_and_safe_log(migration_history, monkeypatch, capsys, dsn):
    monkeypatch.setattr(apply_schema, "get_dsn", lambda: dsn)
    monkeypatch.setattr(sys, "argv", ["apply_schema.py", "--dry-run"])
    migration_history.execute("PRAGMA query_only = ON")

    assert apply_schema.main() == 0
    apply_schema.psycopg2.connect.assert_called_once_with(dsn)
    out, err = capsys.readouterr()
    assert "log-secret" not in out + err
    assert "localhost:5433/miku" in out
    assert "001.sql (applied)" in out
    assert "002.sql (pending)" in out


@pytest.mark.parametrize(("options", "result"), [([], 1), (["--force"], 0), (["--accept-changed"], 0)])
def test_dry_run_changed_checksum(migration_history, monkeypatch, capsys, options, result):
    monkeypatch.setattr(apply_schema, "get_dsn", lambda: "postgresql:///miku")
    monkeypatch.setattr(sys, "argv", ["apply_schema.py", "--dry-run", *options])
    migration_history.execute("ALTER TABLE schema_migrations ADD COLUMN checksum TEXT")
    migration_history.execute("UPDATE schema_migrations SET checksum = 'old'")
    migration_history.execute(
        "INSERT INTO schema_migrations (version, checksum) VALUES ('002.sql', ?)",
        (apply_schema.checksum_of("SELECT 2;\n"),),
    )
    migration_history.execute("PRAGMA query_only = ON")

    assert apply_schema.main() == result
    out = capsys.readouterr().out
    assert "001.sql (changed)" in out
    assert "002.sql (applied)" in out


def test_fact_deduplication_keeps_searchable_fact():
    migration = apply_schema.read_sql(apply_schema.SCHEMA_DIR / "013_fact_unique.sql")
    with closing(sqlite3.connect(":memory:")) as db:
        db.create_function("now", 0, lambda: "2026-01-01")
        db.execute("""
            CREATE TABLE knowledge_facts (
                id INTEGER PRIMARY KEY, user_id, subject, predicate, object, embedding,
                is_active DEFAULT TRUE, created_at, deprecated_at, updated_at
            )
        """)
        db.executemany("""
            INSERT INTO knowledge_facts (id, user_id, subject, predicate, object, embedding, created_at)
            VALUES (?, ?, 's', 'p', 'o', ?, ?)
        """, [
            (1, 'alice', 'vector1', 1),
            (2, 'alice', 'vector2', 2),
            (3, 'alice', None, 3),
            (4, 'bob', None, 1),
            (5, 'bob', None, 2),
        ])
        db.executescript(migration)
        assert db.execute("SELECT id FROM knowledge_facts WHERE is_active ORDER BY id").fetchall() == [(2,), (5,)]
