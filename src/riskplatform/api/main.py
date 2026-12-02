"""Thin FastAPI layer over precomputed results (compute offline, serve precomputed)."""
import time
from datetime import date
from typing import Optional

from riskplatform import __version__

KEY_PATTERN = r"^[a-z0-9_]+$"


def create_app(repo=None):
    from fastapi import FastAPI, HTTPException, Path, Query, Request

    app = FastAPI(title="Risk platform API", version=__version__,
                  description="Read-only access to precomputed risk and forecasting results.")
    holder = {"repo": repo}

    def get_repo():
        if holder["repo"] is None:                           # created lazily so import never needs a database
            from riskplatform.api.service import Repo
            from riskplatform.config import load_config
            from riskplatform.db import get_engine
            holder["repo"] = Repo(get_engine(), load_config())
        return holder["repo"]

    @app.middleware("http")
    async def timing_and_cache(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
        if request.method == "GET" and response.status_code == 200 and request.url.path != "/health":
            response.headers.setdefault("Cache-Control", "public, max-age=30")
        return response

    @app.get("/health")
    def health():
        return get_repo().health()

    @app.get("/v1/signal/latest")
    def latest_signal():
        sig = get_repo().latest_signal()
        if sig is None:
            raise HTTPException(404, "No production signal has been published yet (run `riskplatform score`).")
        return sig

    @app.get("/v1/models")
    def models():
        return get_repo().models()

    @app.get("/v1/predictions")
    def predictions(
        model: str = Query(..., pattern=KEY_PATTERN),
        purpose: str = Query("walk_forward", pattern=r"^(walk_forward|final_holdout|production)$"),
        start: Optional[date] = None, end: Optional[date] = None,
        limit: int = Query(1000, ge=1, le=5000), offset: int = Query(0, ge=0),
    ):
        return get_repo().predictions(model, purpose, start, end, limit, offset)

    @app.get("/v1/features/latest")
    def latest_features():
        return get_repo().latest_features()

    @app.get("/v1/results")
    def results_index():
        return get_repo().results_index()

    @app.get("/v1/results/{key}")
    def result(key: str = Path(..., pattern=KEY_PATTERN)):
        payload = get_repo().result(key)
        if payload is None:
            raise HTTPException(404, f"No published result named '{key}'.")
        return payload

    return app


app = create_app()
