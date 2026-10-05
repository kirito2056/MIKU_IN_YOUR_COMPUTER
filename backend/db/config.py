from __future__ import annotations

import os

DEFAULT_DATABASE_URL = "postgresql://miku:miku@localhost:5433/miku"


def database_url() -> str:
    return os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
