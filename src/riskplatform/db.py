"""Database connection. DATABASE_URL comes from the environment or a .env file."""
from __future__ import annotations

import os
import sys

from dotenv import dotenv_values, find_dotenv, load_dotenv
from sqlalchemy import Engine, create_engine, text

from .dbutil import describe_url, resolve_database_url


def _sources():
    path = find_dotenv(usecwd=True)
    file_url = dotenv_values(path).get("DATABASE_URL") if path else None
    return path, os.environ.get("DATABASE_URL"), file_url


def get_engine() -> Engine:
    path, env_url, file_url = _sources()
    load_dotenv(path)
    url, conflict = resolve_database_url(env_url, file_url)
    if conflict:
        print(f"WARNING: a DATABASE_URL set in your shell ({describe_url(env_url)}) overrides the one in "
              f".env ({describe_url(file_url)}). Run `unset DATABASE_URL` to use .env.", file=sys.stderr)
    if not url:
        raise RuntimeError("DATABASE_URL is not set (see .env.example)")
    return create_engine(url, pool_pre_ping=True)


def diagnose() -> int:
    """Print where the database settings come from and whether the connection works. No secrets."""
    path, env_url, file_url = _sources()
    url, conflict = resolve_database_url(env_url, file_url)
    print(f".env file found:        {path or 'NOT FOUND'}")
    print(f".env DATABASE_URL:      {describe_url(file_url)}")
    print(f"shell DATABASE_URL:     {describe_url(env_url)}")
    if conflict:
        print("WARNING: the shell variable overrides .env. Run `unset DATABASE_URL` (and check your Windows "
              "environment variables if it returns).")
    print(f"effective connection:   {describe_url(url)}")
    if not url:
        return 1
    try:
        with create_engine(url, pool_pre_ping=True).connect() as conn:
            version = conn.execute(text("select current_setting('server_version')")).scalar_one()
        print(f"connection:             OK (PostgreSQL {version})")
        return 0
    except Exception as exc:  # noqa: BLE001  (doctor reports any connection failure)
        print(f"connection:             FAILED ({type(exc).__name__})")
        print("hint: 'password authentication failed' on port 5432 usually means a different PostgreSQL is "
              "answering there; the project database is on port 5433.")
        return 1
