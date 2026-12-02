import json
import threading
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from riskplatform.bench import (
    explain_summary,
    http_get,
    http_load,
    inline_literals,
    percentiles,
    render_markdown,
    time_callable,
)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        if self.path.startswith("/missing"):
            body, code = b"{}", 404
        else:
            body, code = b'{"ok": true}', 200
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Process-Time-ms", "1.50")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def _server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_percentiles_are_ordered_and_handle_empty_input():
    p = percentiles(list(range(1, 101)))
    assert p["n"] == 100 and p["p50"] == 50.5 and p["p50"] < p["p95"] < p["p99"] <= p["max"] == 100
    assert percentiles([])["n"] == 0 and np.isnan(percentiles([])["p50"])


def test_time_callable_runs_warmup_plus_n_and_returns_milliseconds():
    calls = []
    out = time_callable(lambda: calls.append(1), n=7, warmup=3)
    assert len(calls) == 10 and len(out) == 7 and all(x >= 0 for x in out)


def test_http_runner_counts_requests_status_and_server_time_against_a_real_socket():
    srv = _server()
    try:
        port = srv.server_address[1]
        seq = http_get("127.0.0.1", port, "/x", 25)
        assert len(seq["latency_ms"]) == 25 and seq["status"] == {200: 25} and seq["server_ms"] == [1.5] * 25
        load = http_load("127.0.0.1", port, "/x", total=203, workers=7)            # uneven split across workers
        assert load["requests"] == 203 and load["errors"] == 0 and load["status"] == {200: 203}
        assert load["lat_n"] == 203 and load["throughput_rps"] > 0 and load["lat_p50"] <= load["lat_p99"]
        bad = http_load("127.0.0.1", port, "/missing", total=20, workers=4)
        assert bad["errors"] == 20 and bad["status"] == {404: 20}                   # non-200 is an error, not a success
    finally:
        srv.shutdown()


def test_http_runner_survives_a_dead_server_and_counts_it_as_errors():
    srv = _server()
    port = srv.server_address[1]
    srv.shutdown()
    srv.server_close()
    out = http_get("127.0.0.1", port, "/x", 3)
    assert out["status"] == {-1: 3}


def test_inline_literals_quotes_strings_handles_none_dates_and_leaves_unknown_params():
    sql = "select 1 where a = :model and b is not distinct from :start and c = :n and d = :d and e = :other"
    got = inline_literals(sql, {"model": "o'brien", "start": None, "n": 5, "d": date(2020, 1, 2)})
    assert got == "select 1 where a = 'o''brien' and b is not distinct from NULL and c = 5 and d = '2020-01-02' and e = :other"


def test_explain_summary_finds_sequential_scans_and_times():
    plan = [{"Plan": {"Node Type": "Limit", "Plans": [{"Node Type": "Nested Loop", "Plans": [
        {"Node Type": "Index Scan", "Relation Name": "prediction"},
        {"Node Type": "Seq Scan", "Relation Name": "model_version", "Actual Rows": 12}]}]},
             "Planning Time": 0.4, "Execution Time": 3.2}]
    s = explain_summary(plan)
    assert s["execution_ms"] == 3.2 and s["planning_ms"] == 0.4
    assert s["seq_scans"] == [{"relation": "model_version", "rows": 12}] and "Index Scan" in s["nodes"]
    assert json.dumps(s)


def test_markdown_renders_every_section_and_marks_skipped_endpoints():
    q = percentiles([1, 2, 3])
    load = {"requests": 10, "workers": 2, "wall_s": 1.0, "throughput_rps": 10.0, "errors": 0, "status": {200: 10},
            **{f"lat_{k}": v for k, v in q.items()}}
    r = {"measured_utc": "2026-12-02 20:00 UTC", "env": {"platform": "test", "python": "3.14", "cpus": 8}, "n_db": 5, "n_seq": 5,
         "workers": 2, "total": 10,
         "db": {"server_version": "PostgreSQL 16", "tables": {"ml.prediction": 30000},
                "reads": [{"name": "models", **q}, {"name": "broken", "error": "boom"}],
                "runs": [{"pipeline": "walk_forward", "n_ok": 3, "n_failed": 1, "latest_s": 412.0, "median_s": 400.5},
                         {"pipeline": "never_done", "n_ok": 0, "n_failed": 1, "latest_s": None, "median_s": None}],
                "plans": [{"name": "predictions", "execution_ms": 2.0, "planning_ms": 0.3, "nodes": ["Limit", "Index Scan"], "seq_scans": []},
                          {"name": "latest_features", "error": "x"}]},
         "api": {"cache on": [{"path": "/health", "seq": q, "server": q, "load": load},
                              {"path": "/v1/signal/latest", "skipped": "HTTP 404 (nothing to serve yet)"}]}}
    md = render_markdown(r)
    for needle in ("Data volume", "30,000", "Database reads", "error: boom", "Query plans", "sequential scans: none",
                   "unavailable (x)", "Recorded batch-run durations", "timed only the database write", "| walk_forward | 3 | 1 | 412.00 | 400.50 |", "| never_done | 0 | 1 | n/a | n/a |", "API, cache on", "skipped: HTTP 404", "How to read this", "single-worker"):
        assert needle in md, needle
