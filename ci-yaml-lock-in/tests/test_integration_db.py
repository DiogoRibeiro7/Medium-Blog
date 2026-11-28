"""Round-trip a summary through PostgreSQL. Runs only where CI provides a database."""

import os

import pytest

import tinystats as ts

pytestmark = pytest.mark.integration


@pytest.mark.skipif("DATABASE_URL" not in os.environ, reason="no DATABASE_URL")
def test_summary_round_trip():
    psycopg = pytest.importorskip("psycopg")
    stats = ts.summary([1, 2, 3, 4, 100])
    with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=10) as conn:
        conn.execute("CREATE TEMP TABLE s (k text PRIMARY KEY, v double precision)")
        for k, v in stats.items():
            conn.execute("INSERT INTO s VALUES (%s, %s)", (k, v))
        got = dict(conn.execute("SELECT k, v FROM s").fetchall())
    assert got == pytest.approx(stats)
