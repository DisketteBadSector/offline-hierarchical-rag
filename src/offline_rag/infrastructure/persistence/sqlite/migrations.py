from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass

from offline_rag.domain.shared.base import utc_now
from offline_rag.infrastructure.persistence.sqlite.schema import MIGRATION_001_STATEMENTS


@dataclass(frozen=True)
class MigrationSpec:
    version: int
    name: str
    statements: tuple[str, ...]

    @property
    def checksum(self) -> str:
        joined = "\n;\n".join(s.strip() for s in self.statements)
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()


MIGRATIONS: tuple[MigrationSpec, ...] = (
    MigrationSpec(
        version=1,
        name="001_16phase_core_schema",
        statements=MIGRATION_001_STATEMENTS,
    ),
)


def configure_connection_pragmas(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA temp_store = MEMORY")


def apply_migrations(conn: sqlite3.Connection) -> None:
    configure_connection_pragmas(conn)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            checksum TEXT NOT NULL,
            applied_at TEXT NOT NULL
        )
        """
    )
    current_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    applied = {
        int(r[0]): str(r[1])
        for r in conn.execute("SELECT version, checksum FROM schema_migrations").fetchall()
    }

    for mig in MIGRATIONS:
        if mig.version <= current_version and mig.version in applied:
            continue
        conn.execute("BEGIN IMMEDIATE")
        try:
            for stmt in mig.statements:
                conn.execute(stmt)
            conn.execute(
                """
                INSERT INTO schema_migrations (version, name, checksum, applied_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(version) DO NOTHING
                """,
                (mig.version, mig.name, mig.checksum, utc_now().isoformat()),
            )
            conn.execute(f"PRAGMA user_version = {mig.version}")
            conn.commit()
        except BaseException:
            if conn.in_transaction:
                conn.rollback()
            raise
