"""Database connection. The URL comes from DATABASE_URL, defaulting to the local
Docker Compose database (development credentials only)."""
import os

import psycopg

DEFAULT_URL = "postgresql://securerag:securerag_local_dev@localhost:5433/securerag"


def connect() -> psycopg.Connection:
    return psycopg.connect(os.environ.get("DATABASE_URL", DEFAULT_URL))
