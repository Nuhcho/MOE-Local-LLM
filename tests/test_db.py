"""Dashboard database (bench/db.py, PostgreSQL) and the Grafana setup in grafana/.

Database tests use a throwaway schema in the compose Postgres (conftest.new_db) and skip
when it isn't running.
"""

import json
import re
import sqlite3
from pathlib import Path

import pytest
import yaml

from bench import db, suite

from .test_suite import run_suite, tiny  # noqa: F401  (module fixture)

ROOT = Path(__file__).resolve().parent.parent
GRAFANA = ROOT / "grafana"


# Function: fake_run
# Params:
#     tok_s (dict): variant name -> decode tok/s for every prompt.
# Returns:
#     (dict, list[dict], list[dict]): meta, summary rows, per-prompt rows shaped like the suite's:
#         "base" (predictor none) and "pred" (combined) on the same store, plus an hf variant.
# Description:
#     Suite-shaped results without running a model.
# Usage:
#     meta, summary, rows = fake_run({"base": 10, "pred": 12, "hf": 1})
def fake_run(tok_s):
    meta = {"started": "2026-11-19 00:37:30", "reference": "base", "variants": [], "prompts": 2,
            "prompts_file": "p.jsonl", "chat_template": False, "device": "cpu", "torch": "x"}
    spec = {"base": ("offload", "none", "S"), "pred": ("offload", "combined", "S"), "hf": ("hf", None, "H")}
    summary, rows = [], []
    for name, (kind, pred, src) in spec.items():
        summary.append({"variant": name, "kind": kind, "predictor": pred, "source": src, "format": "bfloat16",
                        "error": "", "decode_tok_s": tok_s[name], "kl": 0.0, "kv_gpu_gb": None,
                        "gb_read": None if kind == "hf" else 1.5})
        for pid, cat, correct in (("a", "facts", 1), ("b", "open", None)):
            rows.append({"variant": name, "prompt_id": pid, "category": cat, "prompt_tokens": 20, "new_tokens": 8,
                         "ttft_s": 0.5, "decode_s": 8 / tok_s[name], "decode_tok_s": tok_s[name],
                         "correct": correct, "kl": 0.0, "hit_rate": None if kind == "hf" else 0.5,
                         "gb_read": None if kind == "hf" else 0.75, "text": " 391\nQ: next", "_raw": {}})
    return meta, summary, rows


# Function: dump
# Params:
#     url (str): a dashboard database URL.
# Returns:
#     dict: table -> sorted list of row tuples.
# Description:
#     Whole-database snapshot for equality checks.
# Usage:
#     assert dump(a) == dump(b)
def dump(url):
    import psycopg

    with psycopg.connect(url) as con:
        return {t: sorted(con.execute(f"SELECT * FROM {t}").fetchall(), key=repr) for t in db.TABLES}


def q(url, sql, *args):
    import psycopg

    with psycopg.connect(url) as con:
        return con.execute(sql, args or None).fetchall()


def test_record_run_is_idempotent_and_keeps_types(new_db):
    url = new_db()
    meta, summary, rows = fake_run({"base": 10, "pred": 12, "hf": 1})
    db.record_run(url, "run1", meta, summary, rows)
    db.record_run(url, "run1", meta, summary, rows)  # after the next variant: replaces, never duplicates
    db.record_run(url, "run2", meta, summary[:1], rows[:2])
    assert q(url, "SELECT COUNT(*) FROM variants WHERE run_id='run1'") == [(3,)]
    assert q(url, "SELECT COUNT(*) FROM prompt_results") == [(8,)]
    assert q(url, "SELECT run_id FROM runs ORDER BY run_id") == [("run1",), ("run2",)]
    [(hit, text, correct)] = q(url, "SELECT hit_rate, text, correct FROM prompt_results "
                                    "WHERE run_id='run1' AND variant='hf' AND prompt_id='b'")
    assert hit is None and correct is None and text == " 391\nQ: next"  # NULLs stay NULL, text stays text
    [(ts, chat)] = q(url, "SELECT started_ts, chat_template FROM runs WHERE run_id='run1'")
    assert isinstance(ts, int) and ts > 1.7e9 and chat == 0
    assert [r[0] for r in q(url, "SELECT variant FROM variants WHERE run_id='run1' ORDER BY position")] == \
        ["base", "pred", "hf"]


def test_connect_adds_missing_columns(new_db):
    import psycopg

    url = new_db()
    with psycopg.connect(url) as con:
        con.execute("CREATE TABLE variants (run_id TEXT, position DOUBLE PRECISION, variant TEXT, "
                    "PRIMARY KEY (run_id, variant))")
    db.connect(url).close()
    cols = {r[0] for r in q(url, "SELECT column_name FROM information_schema.columns "
                                 "WHERE table_schema = current_schema() AND table_name = 'variants'")}
    assert set(db.TABLES["variants"][0]) <= cols


def test_values_fit_typed_columns():
    import numpy as np

    assert db._value("decode_tok_s", "") is None and db._value("decode_tok_s", "12.5") == 12.5
    assert db._value("correct", True) == 1.0 and db._value("kl", np.float32(0.5)) == 0.5
    assert db._value("prompts", np.int64(3)) == 3.0 and db._value("kl", "n/a") is None
    assert db._value("text", 391) == "391" and db._value("started_ts", 1.7e9) == 1700000000


def test_import_matches_record(new_db, tmp_path):
    rec, imp = new_db(), new_db()
    meta, summary, rows = fake_run({"base": 10, "pred": 12, "hf": 1})
    out = tmp_path / "suite-x"
    suite.write_results(out, summary, rows, [], meta, db=rec)
    assert db.import_dirs(imp, [out, tmp_path / "not-a-run"]) == ["suite-x"]
    assert dump(rec) == dump(imp)


def test_migrate_sqlite(new_db, tmp_path):
    old = tmp_path / "suite.db"  # shaped like the SQLite version's file, one column short
    meta, summary, rows = fake_run({"base": 10, "pred": 12, "hf": 1})
    con = sqlite3.connect(old)
    for t, (cols, pk) in db.TABLES.items():
        cols = [c for c in cols if c != "stall_s"]
        con.execute(f'CREATE TABLE {t} ({", ".join(chr(34) + c + chr(34) for c in cols)}, PRIMARY KEY ({", ".join(pk)}))')
        src = {"runs": [{"run_id": "old1", "started_ts": 1795000000, "started": meta["started"]}],
               "variants": [dict(r, run_id="old1", position=i) for i, r in enumerate(summary)],
               "prompt_results": [dict(r, run_id="old1", position=i) for i, r in enumerate(rows)]}[t]
        con.executemany(f'INSERT INTO {t} VALUES ({", ".join("?" * len(cols))})',
                        [[None if r.get(c) == "" else r.get(c) for c in cols] for r in src])
    con.commit()
    con.close()
    url = new_db()
    db.record_run(url, "old1", meta, summary[:1], rows[:1])  # an older copy gets replaced
    assert db.migrate_sqlite(old, url) == ["old1"]
    assert q(url, "SELECT COUNT(*) FROM variants") == [(3,)] and q(url, "SELECT COUNT(*) FROM prompt_results") == [(6,)]
    assert q(url, "SELECT text FROM prompt_results WHERE variant='hf' AND prompt_id='b'") == [(" 391\nQ: next",)]
    assert q(url, "SELECT COUNT(stall_s) FROM variants") == [(0,)]  # missing column -> NULL


def test_suite_writes_db(tiny, new_db, tmp_path, monkeypatch):  # noqa: F811
    url = new_db()
    monkeypatch.setattr(db, "DEFAULT_DB", url)  # the suite's default database
    out, summary, rows = run_suite(tiny, ["--limit", "1"], tmp_path / "res")
    assert q(url, "SELECT run_id FROM runs") == [("res",)]
    assert [r[0] for r in q(url, "SELECT variant FROM variants ORDER BY position")] == [s["variant"] for s in summary]
    assert q(url, "SELECT COUNT(*) FROM prompt_results") == [(len(rows),)]
    assert q(url, "SELECT predictor FROM variants WHERE variant='noprefetch'") == [("none",)]

    run_suite(tiny, ["--limit", "1", "--only", "kv0", "--no-db"], tmp_path / "x" / "res2")
    assert q(url, "SELECT COUNT(*) FROM runs") == [(1,)]
    own = new_db()
    run_suite(tiny, ["--limit", "1", "--only", "kv0", "--db", own], tmp_path / "y" / "res3")
    assert q(own, "SELECT run_id FROM runs") == [("res3",)] and q(url, "SELECT COUNT(*) FROM runs") == [(1,)]


def test_suite_keeps_going_without_postgres(tmp_path, capsys):
    meta, summary, rows = fake_run({"base": 10, "pred": 12, "hf": 1})
    suite.write_results(tmp_path / "suite-z", summary, rows, [], meta, db=db.DEFAULT_DB)  # unreachable in tests
    assert (tmp_path / "suite-z" / "summary.csv").exists()
    assert "dashboard database not written" in capsys.readouterr().out


def test_cli_import(new_db, tmp_path):
    from main import main

    url = new_db()
    meta, summary, rows = fake_run({"base": 10, "pred": 12, "hf": 1})
    suite.write_results(tmp_path / "suite-a", summary, rows, [], meta)
    assert main(["dashboard", "import", str(tmp_path / "suite-a"), "--db", url]) == ["suite-a"]
    assert dump(url)["variants"]


# ---- the Grafana dashboard ------------------------------------------------------------------------

# Function: grafana_sql
# Params:
#     sql (str): a query from the dashboard JSON.
#     variants (list[str]): what the multi-value $variant expands to.
# Returns:
#     str: the query with the dashboard variables replaced the way Grafana does.
# Description:
#     $run -> the run id, ${variant:sqlstring} -> 'a','b', $category -> the "All" value.
# Usage:
#     con.execute(grafana_sql(panel_sql, ["base", "pred"]))
def grafana_sql(sql, variants, category="__all"):
    sql = sql.replace("${variant:sqlstring}", ",".join(f"'{v}'" for v in variants))
    return sql.replace("$run", "run1").replace("$category", category)


def test_dashboard_queries_run(new_db):
    import psycopg

    url = new_db()
    dash = json.loads((GRAFANA / "dashboards" / "moe-suite.json").read_text(encoding="utf-8"))
    meta, summary, rows = fake_run({"base": 10, "pred": 12, "hf": 1})
    db.record_run(url, "run1", meta, summary, rows)
    con = psycopg.connect(url)
    run = lambda sql: con.execute(sql).fetchall()
    names = ["base", "pred", "hf"]

    for v in dash["templating"]["list"]:
        assert v["datasource"]["uid"] == "moe-suite"
        assert run(grafana_sql(v["query"], names)), v["name"]
    results = {}
    for p in dash["panels"]:
        for t in p["targets"]:
            assert t["datasource"] == {"type": "grafana-postgresql-datasource", "uid": "moe-suite"}
            assert t["rawQuery"] is True and t["format"] == "table" and t["editorMode"] == "code"
            results[p["title"]] = run(grafana_sql(t["rawSql"], names))
            assert results[p["title"]], p["title"]
            # nothing left for Grafana to fill in that the test didn't know about
            assert not re.search(r"\$\w", grafana_sql(t["rawSql"], names)), p["title"]

    assert results["Predictor speedup per prompt (%)"] == [("a", "pred vs base", 20.0), ("b", "pred vs base", 20.0)]
    assert results["Overall predictor speedup (%)"] == [("pred vs base", 20.0)]
    per_prompt = results["Decode tokens/s per prompt"]
    assert len(per_prompt) == 6 and per_prompt[0] == ("a", "base", 10.0)
    only_facts = run(grafana_sql(dash["panels"][0]["targets"][0]["rawSql"], ["pred"], "facts"))
    assert only_facts == [("a", "pred", 12.0)]
    con.close()


def test_grafana_config_is_consistent():
    from urllib.parse import urlparse

    compose = yaml.safe_load((GRAFANA / "docker-compose.yml").read_text(encoding="utf-8"))
    g, pg = compose["services"]["grafana"], compose["services"]["postgres"]
    assert g["ports"] == ["127.0.0.1:3000:3000"] and pg["ports"] == ["127.0.0.1:5434:5432"]  # local only
    assert "GF_INSTALL_PLUGINS" not in g["environment"]  # Postgres support is built in
    env = pg["environment"]
    default = urlparse(db.COMPOSE_URL)  # DEFAULT_DB is redirected during tests
    assert (default.username, default.password, default.port, default.path[1:]) == \
        (env["POSTGRES_USER"], env["POSTGRES_PASSWORD"], 5434, env["POSTGRES_DB"])

    ds = yaml.safe_load((GRAFANA / "provisioning" / "datasources" / "postgres.yml").read_text())["datasources"][0]
    assert ds["uid"] == "moe-suite" and ds["type"] == "grafana-postgresql-datasource"
    assert ds["url"] == "postgres:5432" and ds["user"] == env["POSTGRES_USER"]
    assert ds["jsonData"]["database"] == env["POSTGRES_DB"] and ds["secureJsonData"]["password"] == env["POSTGRES_PASSWORD"]

    mounts = dict(v.split(":")[:2] for v in g["volumes"])
    prov = yaml.safe_load((GRAFANA / "provisioning" / "dashboards" / "moe.yml").read_text())["providers"][0]
    assert prov["options"]["path"] == mounts["./dashboards"]
    dash = json.loads((GRAFANA / "dashboards" / "moe-suite.json").read_text(encoding="utf-8"))
    assert g["environment"]["GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH"] == f"{prov['options']['path']}/moe-suite.json"
    assert dash["uid"] == "moe-suite" and len({p["id"] for p in dash["panels"]}) == len(dash["panels"])


@pytest.mark.parametrize("bad", ["", "nope"])
def test_parse_and_epoch_edge_cases(bad):
    assert db._parse("decode_tok_s", "") is None and db._parse("decode_tok_s", "3") == 3
    assert db._parse("text", "391") == "391" and db._parse("kl", "1e-05") == 1e-05
    assert db._epoch(bad or None) is None
