"""Database-URL helpers with no heavy imports, so they are easy to test."""
from __future__ import annotations

from urllib.parse import urlparse


def resolve_database_url(env_value: str | None, file_value: str | None) -> tuple[str | None, bool]:
    """Which URL wins, and whether a shell variable disagrees with the .env file.

    python-dotenv does not replace variables that already exist, so a stray shell variable
    silently beats the .env file; the second return value flags exactly that situation.
    """
    effective = env_value or file_value
    conflict = bool(env_value and file_value and env_value != file_value)
    return effective, conflict


def describe_url(url: str | None) -> str:
    """'host:port/database as user' with the password never included."""
    if not url:
        return "(not set)"
    p = urlparse(url)
    return f"{p.hostname}:{p.port}/{(p.path or '').lstrip('/')} as {p.username}"
