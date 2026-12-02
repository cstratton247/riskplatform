import tempfile
from pathlib import Path

import pytest

from riskplatform.migrate import Migration, checksum, discover, plan


def _m(name, sql="select 1;"):
    return Migration(name, int(name[:3]), sql, checksum(sql.encode()))


def test_discover_orders_numerically_ignores_other_files_and_rejects_duplicates():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        d = Path(t)
        for n in ("010_later.sql", "002_second.sql", "001_first.sql"):
            (d / n).write_text("select 1;")
        (d / "notes.txt").write_text("x")
        (d / "bad_name.sql").write_text("x")
        assert [m.name for m in discover(d)] == ["001_first.sql", "002_second.sql", "010_later.sql"]
        (d / "002_dup.sql").write_text("select 2;")
        with pytest.raises(ValueError, match="same number"):
            discover(d)


def test_checksum_ignores_windows_line_endings():
    assert checksum(b"a\r\nb\r\n") == checksum(b"a\nb\n") and checksum(b"a") != checksum(b"b")


def test_plan_fresh_partial_and_complete():
    a = [_m("001_a.sql"), _m("002_b.sql"), _m("003_c.sql")]
    pending, problems = plan(a, {})
    assert [m.name for m in pending] == ["001_a.sql", "002_b.sql", "003_c.sql"] and not problems
    pending, problems = plan(a, {m.name: m.checksum for m in a[:2]})
    assert [m.name for m in pending] == ["003_c.sql"] and not problems
    assert plan(a, {m.name: m.checksum for m in a}) == ([], [])


def test_plan_reports_modified_missing_and_out_of_order_migrations():
    a = [_m("001_a.sql"), _m("002_b.sql"), _m("003_c.sql")]
    applied = {m.name: m.checksum for m in a}
    applied["002_b.sql"] = "different"
    assert any("002_b.sql was modified" in p for p in plan(a, applied)[1])
    applied = {a[0].name: a[0].checksum, "009_gone.sql": "x"}
    assert any("009_gone.sql was applied but is missing" in p for p in plan(a, applied)[1])
    # 003 applied, 002 never applied: 002 would run after a later migration
    applied = {a[0].name: a[0].checksum, a[2].name: a[2].checksum}
    pending, problems = plan(a, applied)
    assert any("002_b.sql is older" in p for p in problems) and [m.name for m in pending] == ["002_b.sql"]
