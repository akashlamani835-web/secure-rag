"""Apply db/migrations/*.sql in name order. Every migration is idempotent,
so this runs safely on a fresh or an existing database."""
from pathlib import Path

from .db import connect

MIGRATIONS = Path(__file__).resolve().parents[2] / "db" / "migrations"


def migrate() -> list[str]:
    applied = []
    with connect() as conn:
        for f in sorted(MIGRATIONS.glob("*.sql")):
            conn.execute(f.read_text(encoding="utf-8"))
            applied.append(f.name)
    return applied


if __name__ == "__main__":
    print(migrate())
