"""Measured performance: database reads, query plans and API latency/throughput.

Everything reported comes from a measurement made on the machine that runs it. The numbers describe THAT
machine (one uvicorn worker, loopback network, a local Docker database), not production; the report says so.
The pure helpers (percentiles, plan parsing, HTTP load runner, markdown) are tested without a database.
"""
from __future__ import annotations

import http.client
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np

ENDPOINTS = [
    "/health", "/v1/signal/latest", "/v1/models", "/v1/results", "/v1/results/model_comparison",
    "/v1/features/latest", "/v1/predictions?model={model}&limit=1000",
]


def percentiles(samples_ms) -> dict:
    a = np.asarray(samples_ms, float)
    if len(a) == 0:
        return {"n": 0, "mean": np.nan, "p50": np.nan, "p95": np.nan, "p99": np.nan, "max": np.nan}
    return {"n": len(a), "mean": float(a.mean()), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max())}


def time_callable(fn, n: int = 200, warmup: int = 5) -> list[float]:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000)
    return out


def inline_literals(sql: str, params: dict) -> str:
    """Substitute :name parameters with SQL literals so the statement can be passed to EXPLAIN. Only used on
    values that come from our own database and configuration, never from a request."""
    def lit(v):
        if v is None:
            return "NULL"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return str(v)
        if isinstance(v, date):
            return "'" + v.isoformat() + "'"
        return "'" + str(v).replace("'", "''") + "'"
    return re.sub(r"(?<!:):([a-z_][a-z0-9_]*)", lambda m: lit(params[m.group(1)]) if m.group(1) in params else m.group(0), sql)


def explain_summary(plan_json) -> dict:
    """Execution time, planning time, node types and sequential scans from EXPLAIN (FORMAT JSON)."""
    doc = plan_json[0] if isinstance(plan_json, list) else plan_json
    nodes, seq = [], []

    def walk(node):
        nodes.append(node.get("Node Type", "?"))
        if node.get("Node Type") == "Seq Scan":
            seq.append({"relation": node.get("Relation Name"), "rows": node.get("Actual Rows")})
        for child in node.get("Plans", []) or []:
            walk(child)

    walk(doc["Plan"])
    return {"execution_ms": float(doc.get("Execution Time", np.nan)), "planning_ms": float(doc.get("Planning Time", np.nan)),
            "nodes": nodes, "seq_scans": seq}


def http_get(host: str, port: int, path: str, n: int, conn=None) -> dict:
    """Sequential keep-alive requests; returns client latencies, status counts and the server's own timing header."""
    conn = conn or http.client.HTTPConnection(host, port, timeout=15)
    lat, server, status = [], [], {}
    for _ in range(n):
        t0 = time.perf_counter()
        try:
            conn.request("GET", path)
            r = conn.getresponse()
            r.read()
            code = r.status
            h = r.getheader("X-Process-Time-ms")
            if h:
                server.append(float(h))
        except (OSError, http.client.HTTPException):          # connection problem: count it, reconnect, keep going
            code = -1
            conn.close()
            conn = http.client.HTTPConnection(host, port, timeout=15)
        lat.append((time.perf_counter() - t0) * 1000)
        status[code] = status.get(code, 0) + 1
    return {"latency_ms": lat, "server_ms": server, "status": status}


def http_load(host: str, port: int, path: str, total: int, workers: int) -> dict:
    """Concurrent load: `workers` threads, each with its own keep-alive connection, `total` requests in all."""
    per = [total // workers + (1 if i < total % workers else 0) for i in range(workers)]
    barrier = threading.Barrier(workers)

    def work(k):
        barrier.wait()
        return http_get(host, port, path, k)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        parts = list(ex.map(work, per))
    wall = time.perf_counter() - t0
    lat = [x for p in parts for x in p["latency_ms"]]
    status: dict = {}
    for p in parts:
        for k, v in p["status"].items():
            status[k] = status.get(k, 0) + v
    ok = status.get(200, 0)
    return {"requests": total, "workers": workers, "wall_s": wall, "throughput_rps": total / wall if wall > 0 else float("nan"),
            "errors": total - ok, "status": status, **{f"lat_{k}": v for k, v in percentiles(lat).items()}}


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ApiProcess:
    """The real API in its own process, so the load generator and server do not share an interpreter."""

    def __init__(self, env: dict | None = None):
        self.port = _free_port()
        self.env = {**os.environ, **(env or {})}
        self.proc = None

    def __enter__(self):
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "riskplatform.api.main:app", "--host", "127.0.0.1", "--port", str(self.port),
             "--log-level", "warning"], env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        deadline = time.time() + 40
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("API process exited: " + (self.proc.stderr.read().decode(errors="replace")[-500:] if self.proc.stderr else ""))
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
                c.request("GET", "/health")
                if c.getresponse().status == 200:
                    return self
            except (OSError, http.client.HTTPException):
                time.sleep(0.3)
        raise RuntimeError("API did not become healthy within 40 s")

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def api_section(model: str, n_seq: int, workers: int, total: int, env: dict) -> list[dict]:
    rows = []
    with ApiProcess(env) as api:
        for tmpl in ENDPOINTS:
            path = tmpl.format(model=model)
            probe = http_get("127.0.0.1", api.port, path, 1)
            code = next(iter(probe["status"]))
            if code != 200:
                rows.append({"path": path, "skipped": f"HTTP {code} (nothing to serve yet)"})
                continue
            seq = http_get("127.0.0.1", api.port, path, n_seq)
            load = http_load("127.0.0.1", api.port, path, total, workers)
            rows.append({"path": path, "seq": percentiles(seq["latency_ms"]), "server": percentiles(seq["server_ms"]), "load": load})
    return rows


RUNS_SQL = (
    "select pipeline_name, count(*) filter (where status = 'succeeded'), count(*) filter (where status = 'failed'), "
    "(array_agg(extract(epoch from finished_at - started_at) order by started_at desc) filter (where status = 'succeeded'))[1], "
    "percentile_cont(0.5) within group (order by extract(epoch from finished_at - started_at)) filter (where status = 'succeeded') "
    "from ops.pipeline_run group by pipeline_name order by pipeline_name")


def db_section(engine, cfg: dict, n: int, explain: bool = True) -> dict:
    from sqlalchemy import text

    from riskplatform.api.service import LATEST_FEATURES_SQL, PREDICTIONS_SQL, Repo
    from riskplatform.validation.store import label_name

    out: dict = {"reads": [], "plans": [], "tables": {}}
    with engine.connect() as c:
        out["server_version"] = c.execute(text("select version()")).scalar_one().split(",")[0]
        for tbl in ("mkt.price_daily", "feat.feature_value", "ml.label", "ml.prediction", "serve.result"):
            out["tables"][tbl] = int(c.execute(text(f"select count(*) from {tbl}")).scalar_one())
        mv = c.execute(text("select name, purpose from ml.model_version order by (purpose = 'walk_forward') desc, "
                            "(name = 'random_forest') desc limit 1")).fetchone()
    model, purpose = (mv[0], mv[1]) if mv else ("random_forest", "walk_forward")
    out["model"] = model
    repo = Repo(engine, cfg, ttl=0)                            # ttl 0: every call reads the database
    calls = {"health": repo.health, "results_index": repo.results_index, "result('model_comparison')": lambda: repo.result("model_comparison"),
             "models": repo.models, "latest_features": repo.latest_features,
             f"predictions({model}, 1000 rows)": lambda: repo.predictions(model, purpose, None, None, 1000, 0)}
    for name, fn in calls.items():
        try:
            out["reads"].append({"name": name, **percentiles(time_callable(fn, n))})
        except Exception as exc:  # noqa: BLE001  (a failing read is reported in the table, not fatal)
            out["reads"].append({"name": name, "error": f"{type(exc).__name__}: {exc}"[:200]})
    try:
        with engine.connect() as c:
            rows = c.execute(text(RUNS_SQL)).fetchall()
        out["runs"] = [{"pipeline": r[0], "n_ok": int(r[1]), "n_failed": int(r[2]), "latest_s": None if r[3] is None else float(r[3]),
                        "median_s": None if r[4] is None else float(r[4])} for r in rows]
    except Exception as exc:  # noqa: BLE001  (an unreadable run log is reported, not fatal)
        out["runs"] = []
        out["runs_error"] = f"{type(exc).__name__}: {exc}"[:200]
    if explain:
        t = cfg["target"]["asset"]
        stmts = {"predictions": inline_literals(PREDICTIONS_SQL, {"model": model, "purpose": purpose, "label": label_name(cfg), "start": None,
                                                                  "end": None, "limit": 1000, "offset": 0}),
                 "latest_features": inline_literals(LATEST_FEATURES_SQL, {"t": t})}
        for name, sql in stmts.items():
            try:
                with engine.connect() as c:
                    plan = c.execute(text("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + sql)).scalar_one()
                out["plans"].append({"name": name, **explain_summary(plan if not isinstance(plan, str) else json.loads(plan))})
            except Exception as exc:  # noqa: BLE001  (an unavailable plan is reported, not fatal)
                out["plans"].append({"name": name, "error": f"{type(exc).__name__}: {exc}"[:200]})
    return out


def render_markdown(r: dict) -> str:
    f = lambda x: "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"
    L = ["# Measured performance (generated by `riskplatform bench`)\n",
         (f"Measured {r['measured_utc']} on `{r['env']['platform']}`, Python {r['env']['python']}, {r['env']['cpus']} logical CPUs, "
         f"{r['db'].get('server_version', 'PostgreSQL')}. One uvicorn worker, loopback network, local database.\n")]
    d = r["db"]
    L.append("## Data volume\n\n| table | rows |\n|---|---|\n" + "\n".join(f"| {k} | {v:,} |" for k, v in d["tables"].items()) + "\n")
    L.append(f"## Database reads, cache off ({r['n_db']} calls each, ms)\n\n| read | p50 | p95 | p99 | max |\n|---|---|---|---|---|")
    for x in d["reads"]:
        L.append(f"| {x['name']} | " + (" | ".join(f(x[k]) for k in ("p50", "p95", "p99", "max")) if "error" not in x else f"error: {x['error']} | | |") + " |")
    L.append("\n## Recorded batch-run durations (from `ops.pipeline_run`, wall clock, seconds)\n")
    if d.get("runs_error"):
        L.append(f"Unavailable ({d['runs_error']}).")
    elif not d.get("runs"):
        L.append("No recorded runs.")
    else:
        L.append("| pipeline | succeeded | failed | latest | median |\n|---|---|---|---|---|")
        for x in d["runs"]:
            L.append(f"| {x['pipeline']} | {x['n_ok']} | {x['n_failed']} | {f(x['latest_s'])} | {f(x['median_s'])} |")
        L.append("\nThese are the durations of real runs on this machine, not a separate benchmark; a pipeline name appears once it has been run. "
                 "`walk_forward` records made before 2026-12-02 timed only the database write (about 12 s), not the model fitting; they distort the median, so read `latest` after a run made since.")
    L.append("\n## Query plans (EXPLAIN ANALYZE)\n")
    for p in d["plans"]:
        if "error" in p:
            L.append(f"- `{p['name']}`: unavailable ({p['error']})")
        else:
            seq = ", ".join(f"`{s['relation']}` ({s['rows']} rows)" for s in p["seq_scans"]) or "none"
            L.append(f"- `{p['name']}`: execution {f(p['execution_ms'])} ms, planning {f(p['planning_ms'])} ms; sequential scans: {seq}; nodes: {', '.join(dict.fromkeys(p['nodes']))}")
    for label, rows in r["api"].items():
        L.append(f"\n## API, {label}\n\nLatency in ms over {r['n_seq']} sequential requests (client side; `server` is the API's own time); "
                 f"load = {r['workers']} concurrent connections, {r['total']} requests.\n")
        L.append("| endpoint | p50 | p95 | p99 | server p50 | load p50 | load p95 | load p99 | requests/s | errors |\n|---|---|---|---|---|---|---|---|---|---|")
        for x in rows:
            if "skipped" in x:
                L.append(f"| `{x['path']}` | skipped: {x['skipped']} | | | | | | | | |")
                continue
            q, s, ld = x["seq"], x["server"], x["load"]
            L.append(f"| `{x['path']}` | {f(q['p50'])} | {f(q['p95'])} | {f(q['p99'])} | {f(s['p50'])} | {f(ld['lat_p50'])} | {f(ld['lat_p95'])} | "
                     f"{f(ld['lat_p99'])} | {ld['throughput_rps']:.0f} | {ld['errors']} |")
    L.append("\n## How to read this\n\n"
             "- Numbers describe this machine only. Client and server share the machine, so client latency includes load-generator overhead.\n"
             "- 'Cache off' sets the API cache to 0 so every request reads the database; 'cache on' uses the production 30 s cache.\n"
             "- One worker process handles requests here; a deployment would run several workers behind a load balancer, so requests/s "
             "is a single-worker figure, not a capacity claim.\n"
             "- No request runs a model: all served values are precomputed, which is why latency is dominated by one indexed read or a cache hit.\n"
             "- A sequential scan on a large table in the plans above would be a finding; small lookup tables are expected to scan.\n")
    return "\n".join(L) + "\n"


def run_bench(engine, cfg: dict, n: int = 200, n_seq: int = 200, workers: int = 16, total: int = 2000, api: bool = True,
              explain: bool = True) -> dict:
    db = db_section(engine, cfg, n, explain)
    res = {"measured_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
           "env": {"platform": platform.platform(), "python": platform.python_version(), "cpus": os.cpu_count()},
           "n_db": n, "n_seq": n_seq, "workers": workers, "total": total, "db": db, "api": {}}
    if api:
        res["api"]["cache off (every request reads the database)"] = api_section(db["model"], n_seq, workers, total, {"API_CACHE_TTL": "0"})
        res["api"]["cache on (30 s, as deployed)"] = api_section(db["model"], n_seq, workers, total, {"API_CACHE_TTL": "30"})
    return res
