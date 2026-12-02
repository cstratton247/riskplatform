"""HTTP client for the dashboard. The dashboard never touches the database."""
from __future__ import annotations

import requests


class ApiError(RuntimeError):
    pass


class ApiClient:
    def __init__(self, base_url: str, session=None, timeout: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()
        self.timeout = timeout

    def get(self, path: str, params: dict | None = None, allow_404: bool = False):
        url = f"{self.base_url}{path}"
        try:
            resp = self.session.get(url, params=params, timeout=self.timeout)
        except requests.RequestException as exc:
            raise ApiError(f"Cannot reach the API at {self.base_url} ({type(exc).__name__}).") from None
        if resp.status_code == 404 and allow_404:
            return None
        if resp.status_code != 200:
            detail = ""
            try:
                detail = resp.json().get("detail", "")
            except (ValueError, AttributeError):          # body is not JSON, or not an object: no detail to add
                detail = ""
            raise ApiError(f"API returned {resp.status_code} for {path}. {detail}".strip())
        return resp.json()
