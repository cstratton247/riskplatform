"""Versioned SQL migrations with checksums.

Files in migrations/ named NNN_description.sql are applied in numeric order, each in its own
transaction, and recorded in ops.schema_migration with a checksum. A migration that changes after
it was applied, goes missing, or appears out of order is reported as a problem and nothing runs.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

PATTERN = re.compile(r"^(\d{3})_[a-z0-9_]+\.sql$")

TRACKING_SQL = """
create schema if not exists ops;
create table if not exists ops.schema_migration (
    name       text        primary key,
    checksum   text        not null,
    applied_at timestamptz not null default now(),
    baseline   boolean     not null default false
);
"""


@dataclass(frozen=True)
class Migration:
    name: str
    number: int
    sql: str
    checksum: str


def checksum(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()    # Windows checkouts hash like Linux


def discover(directory: Path) -> list[Migration]:
    found = []
    for f in sorted(Path(directory).iterdir()):
        m = PATTERN.match(f.name)
        if not m:
            continue
        data = f.read_bytes()
        found.append(Migration(f.name, int(m.group(1)), data.decode("utf-8"), checksum(data)))
    numbers = [m.number for m in found]
    if len(numbers) != len(set(numbers)):
        raise ValueError("two migrations share the same number")
    return sorted(found, key=lambda m: m.number)


def plan(available: list[Migration], applied: dict[str, str]) -> tuple[list[Migration], list[str]]:
    """(migrations still to run, problems). Problems mean nothing should be run."""
    problems: list[str] = []
    names = {m.name for m in available}
    for name in sorted(applied):
        if name not in names:
            problems.append(f"{name} was applied but is missing from the migrations folder")
    max_applied = max((m.number for m in available if m.name in applied), default=0)
    pending = []
    for m in available:
        if m.name in applied:
            if applied[m.name] != m.checksum:
                problems.append(f"{m.name} was modified after it was applied")
        else:
            if m.number < max_applied:
                problems.append(f"{m.name} is older than an already-applied migration (out of order)")
            pending.append(m)
    return pending, problems


def migrate(engine, directory: Path, baseline: bool = False, dry_run: bool = False) -> dict:
    """Apply pending migrations. `baseline` records existing files as applied WITHOUT running them,
    for a database that was built by hand before this runner existed."""
    from sqlalchemy import text

    available = discover(directory)
    with engine.begin() as conn:
        conn.connection.driver_connection.execute(TRACKING_SQL)
        applied = {r[0]: r[1] for r in conn.execute(text("select name, checksum from ops.schema_migration"))}
    pending, problems = plan(available, applied)
    result = {"applied": [], "baselined": [], "problems": problems, "pending": [m.name for m in pending]}
    if problems or dry_run:
        return result
    if baseline:
        if applied:
            result["problems"].append("--baseline is only allowed on a database with no recorded migrations")
            return result
        with engine.begin() as conn:
            for m in pending:
                conn.execute(text("insert into ops.schema_migration (name, checksum, baseline) values (:n, :c, true)"),
                             {"n": m.name, "c": m.checksum})
                result["baselined"].append(m.name)
        return result
    for m in pending:
        with engine.begin() as conn:
            conn.connection.driver_connection.execute(m.sql)               # whole file, several statements
            conn.execute(text("insert into ops.schema_migration (name, checksum) values (:n, :c)"),
                         {"n": m.name, "c": m.checksum})
        result["applied"].append(m.name)
    return result
