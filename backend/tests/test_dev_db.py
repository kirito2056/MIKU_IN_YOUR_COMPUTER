import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from psycopg2.extensions import parse_dsn

from db import apply_schema

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dev_db.py"
spec = importlib.util.spec_from_file_location("dev_db", SCRIPT)
dev_db = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev_db)

LOCAL_DSN = "postgresql://miku:miku@localhost:5433/miku"
FOREIGN_DSN = "postgresql://app:secret@db.example.com:5432/prod"
APPLY = [sys.executable, "db/apply_schema.py"]
VERIFIED_APPLY = [*APPLY, "--expected-system-identifier", "12345"]


class LocalTargetTest(unittest.TestCase):
    def test_accepts_published_local_port(self):
        self.assertTrue(dev_db.targets_local_postgres(LOCAL_DSN, 5433))
        self.assertTrue(dev_db.targets_local_postgres("host=127.0.0.1 port=5440 dbname=miku", 5440))

    def test_rejects_other_host_or_port(self):
        self.assertFalse(dev_db.targets_local_postgres(FOREIGN_DSN, 5433))
        self.assertFalse(dev_db.targets_local_postgres("postgresql://miku:miku@localhost/miku", 5433))
        self.assertFalse(dev_db.targets_local_postgres("dbname=miku user=miku", 5433))

    def test_rejects_hostaddr_override_or_other_database(self):
        self.assertFalse(dev_db.targets_local_postgres(
            "host=localhost hostaddr=192.0.2.1 port=5433 dbname=miku", 5433
        ))
        self.assertFalse(dev_db.targets_local_postgres(
            "host=localhost port=5433 dbname=other", 5433
        ))
        self.assertFalse(dev_db.targets_local_postgres(
            "host=::1 port=5433 dbname=miku", 5433
        ))


class MainTest(unittest.TestCase):
    def run_main(self, dsn, identity_error=None):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        runs = []

        def fake_run(cmd, **kwargs):
            runs.append((cmd, kwargs))
            return mock.Mock(returncode=0)

        patches = [
            mock.patch.object(dev_db, "BACKEND", Path(folder.name)),
            mock.patch.object(dev_db.shutil, "which", return_value="docker"),
            mock.patch.object(dev_db, "run", fake_run),
            mock.patch.object(dev_db, "wait_postgres_healthy"),
            mock.patch.object(dev_db, "published_port", return_value=5433),
            mock.patch.object(dev_db, "migration_dsn", return_value=dsn),
            mock.patch.object(dev_db, "postgres_identity", return_value="12345", side_effect=identity_error),
            mock.patch.object(sys, "argv", ["dev_db.py"]),
            mock.patch("builtins.print"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return dev_db.main(), runs

    def test_applies_schema_to_the_verified_local_database(self):
        code, runs = self.run_main(LOCAL_DSN)
        self.assertEqual(code, 0)
        cmd, kwargs = runs[-1]
        self.assertEqual(cmd, VERIFIED_APPLY)
        self.assertEqual(
            parse_dsn(kwargs["env"]["DATABASE_URL"]),
            {**parse_dsn(LOCAL_DSN), "hostaddr": "127.0.0.1"},
        )

    def test_refuses_to_migrate_a_database_it_did_not_start(self):
        code, runs = self.run_main(FOREIGN_DSN)
        self.assertEqual(code, 1)
        self.assertNotIn(VERIFIED_APPLY, [cmd for cmd, _ in runs])

    def test_refuses_to_migrate_another_postgres_instance(self):
        code, runs = self.run_main(LOCAL_DSN, RuntimeError("instance mismatch"))
        self.assertEqual(code, 1)
        self.assertNotIn(VERIFIED_APPLY, [cmd for cmd, _ in runs])


class InstanceIdentityTest(unittest.TestCase):
    def test_reads_container_identity(self):
        with mock.patch.object(dev_db.subprocess, "run", return_value=mock.Mock(stdout="12345\n")) as run:
            self.assertEqual(dev_db.postgres_identity(), "12345")
        self.assertEqual(run.call_args.args[0][:5], ["docker", "compose", "exec", "-T", "postgres"])

    def test_rejects_invalid_container_identity(self):
        with mock.patch.object(dev_db.subprocess, "run", return_value=mock.Mock(stdout="")):
            with self.assertRaisesRegex(RuntimeError, "식별자"):
                dev_db.postgres_identity()


class MigrationIdentityTest(unittest.TestCase):
    def test_refuses_wrong_instance_before_creating_schema(self):
        connection = mock.MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchone.return_value = ("miku", 67890)
        with (
            mock.patch.object(sys, "argv", ["apply_schema.py", "--expected-system-identifier", "12345"]),
            mock.patch.object(apply_schema, "list_sql_files", return_value=[Path("001.sql")]),
            mock.patch.object(apply_schema, "get_dsn", return_value=LOCAL_DSN),
            mock.patch.object(apply_schema.psycopg2, "connect", return_value=connection),
            mock.patch.object(apply_schema, "bootstrap") as bootstrap,
            mock.patch("builtins.print"),
        ):
            self.assertEqual(apply_schema.main(), 1)
        bootstrap.assert_not_called()
        connection.close.assert_called_once()

    def test_invalid_dsn_is_reported_without_its_contents(self):
        secret_dsn = "postgresql://miku:secret-password@localhost/miku?bad=secret-password"
        with (
            mock.patch.object(sys, "argv", ["apply_schema.py"]),
            mock.patch.object(apply_schema, "list_sql_files", return_value=[Path("001.sql")]),
            mock.patch.object(apply_schema, "get_dsn", return_value=secret_dsn),
            mock.patch("builtins.print") as output,
        ):
            self.assertEqual(apply_schema.main(), 1)
        self.assertNotIn("secret-password", str(output.call_args_list))


if __name__ == "__main__":
    unittest.main()
