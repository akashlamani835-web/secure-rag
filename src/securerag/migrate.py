"""Apply db/migrations/*.sql in name order. Every migration is idempotent,
so this runs safely on a fresh or an existing database."""
from pathlib import Path

from .db import connect

MIGRATIONS = Path(__file__).resolve().parents[2] / "db" / "migrations"


SCHEMA = MIGRATIONS.parent / "schema.sql"


def migrate() -> list[str]:
    """Create the base schema on an empty database (e.g. in CI, where the
    Docker init script does not run), then apply every migration."""
    applied = []
    with connect() as conn:
        if conn.execute("SELECT to_regclass('public.users')").fetchone()[0] is None:
            conn.execute(SCHEMA.read_text(encoding="utf-8"))
            applied.append(SCHEMA.name)
        for f in sorted(MIGRATIONS.glob("*.sql")):
            conn.execute(f.read_text(encoding="utf-8"))
            applied.append(f.name)
    return applied


if __name__ == "__main__":
    print(migrate())
