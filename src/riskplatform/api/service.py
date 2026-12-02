"""Read-only data access for the API. Every method reads precomputed rows; nothing here fits a
model or runs a heavy query, so latency is dominated by a single indexed read (or a cache hit)."""
from __future__ import annotations

import os

from sqlalchemy import text

from riskplatform.validation.store import label_name

from .cache import TTLCache


class Repo:
    def __init__(self, engine, cfg: dict, ttl: float | None = None):
        self.engine, self.cfg = engine, cfg
        self.cache = TTLCache(float(os.environ.get("API_CACHE_TTL", 30)) if ttl is None else ttl)

    def _q(self, sql: str, **params):
        with self.engine.connect() as conn:
            return conn.execute(text(sql), params).fetchall()

    def health(self) -> dict:
        try:
            price = self._q("select max(trade_date) from mkt.price_daily")[0][0]
            sig = self.result("signal_latest")
            n = self._q("select count(*) from serve.result")[0][0]
        except Exception as exc:                              # never leak connection details
            return {"status": "degraded", "db": False, "error": type(exc).__name__}
        return {"status": "ok", "db": True, "latest_price_date": str(price) if price else None,
                "latest_signal_date": sig["as_of_date"] if sig else None, "published_results": int(n)}

    def results_index(self) -> list[dict]:
        return self.cache.get_or_set("results_index", lambda: [
            {"key": r[0], "created_at": r[1].isoformat(), "git_sha": r[2]}
            for r in self._q("select key, created_at, git_sha from serve.result order by key")])

    def result(self, key: str):
        def load():
            rows = self._q("select payload from serve.result where key = :k", k=key)
            return rows[0][0] if rows else None
        return self.cache.get_or_set(("result", key), load)

    def latest_signal(self):
        return self.result("signal_latest")

    def models(self) -> list[dict]:
        return self.cache.get_or_set("models", lambda: [
            {"name": r[0], "family": r[1], "purpose": r[2], "versions": int(r[3])}
            for r in self._q("select name, family, purpose, count(*) from ml.model_version "
                             "group by 1, 2, 3 order by 3, 1")])

    def predictions(self, model: str, purpose: str, start, end, limit: int, offset: int) -> dict:
        key = ("pred", model, purpose, start, end, limit, offset)

        def load():
            rows = self._q(
                "select o.as_of_date, o.probability, o.y, m.fold_label "
                "from ml.v_prediction_outcome o join ml.model_version m using (model_version_id) "
                "join ml.label_definition ld using (label_def_id) "
                "where m.name = :model and m.purpose = :purpose and ld.name = :label and ld.version = 1 "
                "and (cast(:start as date) is null or o.as_of_date >= :start) "
                "and (cast(:end as date) is null or o.as_of_date <= :end) "
                "order by o.as_of_date limit :limit offset :offset",
                model=model, purpose=purpose, label=label_name(self.cfg), start=start, end=end,
                limit=limit, offset=offset)
            return {"model": model, "purpose": purpose, "count": len(rows), "data": [
                {"as_of_date": r[0].isoformat(), "probability": float(r[1]),
                 "outcome": None if r[2] is None else int(r[2]), "fold": r[3]} for r in rows]}
        return self.cache.get_or_set(key, load)

    def latest_features(self) -> dict:
        def load():
            t = self.cfg["target"]["asset"]
            rows = self._q(
                "select v.as_of_date, d.name, d.feature_group, v.value from feat.feature_value v "
                "join feat.feature_definition d using (feature_id) join ref.asset a using (asset_id) "
                "where a.ticker = :t and v.as_of_date = (select max(v2.as_of_date) from feat.feature_value v2 "
                "join ref.asset a2 using (asset_id) where a2.ticker = :t) order by d.feature_group, d.name", t=t)
            return {"as_of_date": rows[0][0].isoformat() if rows else None,
                    "features": [{"name": r[1], "group": r[2], "value": float(r[3])} for r in rows]}
        return self.cache.get_or_set("latest_features", load)
