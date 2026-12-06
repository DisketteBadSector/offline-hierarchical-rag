from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from typing import Sequence

from offline_rag.domain.shared.base import utc_now
from offline_rag.domain.shared.errors import DomainValidationError
from offline_rag.infrastructure.persistence.sqlite.schema import (
    MIGRATION_001_STATEMENTS,
    MIGRATION_002_STATEMENTS,
)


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
    MigrationSpec(
        version=2,
        name="002_16phase_schema_hardening",
        statements=MIGRATION_002_STATEMENTS,
    ),
)


def configure_connection_pragmas(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA temp_store = MEMORY")


def apply_migrations(
    conn: sqlite3.Connection,
    migrations: Sequence[MigrationSpec] = MIGRATIONS,
) -> None:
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

    ordered = sorted(migrations, key=lambda m: m.version)
    for mig in ordered:
        if mig.version in applied:
            if applied[mig.version] != mig.checksum:
                raise DomainValidationError(
                    f"Migration {mig.version} ({mig.name}) checksum mismatch: "
                    f"database has {applied[mig.version]}, expected {mig.checksum}."
                )
            if mig.version <= current_version:
                continue

        conn.execute("BEGIN IMMEDIATE")
        try:
            for stmt in mig.statements:
                conn.execute(stmt)
            conn.execute(
                """
                INSERT INTO schema_migrations (version, name, checksum, applied_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(version) DO UPDATE SET
                    name=excluded.name,
                    checksum=excluded.checksum,
                    applied_at=excluded.applied_at
                """,
                (mig.version, mig.name, mig.checksum, utc_now().isoformat()),
            )
            conn.execute(f"PRAGMA user_version = {int(mig.version)}")
            conn.commit()
        except sqlite3.OperationalError as exc:
            if conn.in_transaction:
                conn.rollback()
            raise DomainValidationError(
                f"Failed to apply migration {mig.version} ({mig.name}): {exc}"
            ) from exc
        except BaseException:
            if conn.in_transaction:
                conn.rollback()
            raise
