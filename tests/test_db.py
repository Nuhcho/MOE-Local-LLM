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


# Suite results without running a model
def fake_run(tok_s):
    meta = {"started": "2026-11-19 00:37:30", "reference": "base", "variants": [], "prompts": 2,
            "prompts_file": "p.jsonl", "chat_template": False, "device": "cpu", "torch": "x"}
    spec = {"base": ("offload", "none", "S"), "pred": ("offload", "combined", "S"), "hf": ("hf", None, "H")}
    summary, rows = [], []
    for name, (kind, predictor, source) in spec.items():
        summary.append({"variant": name, "kind": kind, "predictor": predictor, "source": source, "format": "bfloat16",
                        "error": "", "decode_tok_s": tok_s[name], "kl": 0.0, "kv_gpu_gb": None,
                        "gb_read": None if kind == "hf" else 1.5})
        for prompt_id, category, correct in (("a", "facts", 1), ("b", "open", None)):
            rows.append({"variant": name, "prompt_id": prompt_id, "category": category, "prompt_tokens": 20,
                         "new_tokens": 8,
                         "ttft_s": 0.5, "decode_s": 8 / tok_s[name], "decode_tok_s": tok_s[name],
                         "correct": correct, "kl": 0.0, "hit_rate": None if kind == "hf" else 0.5,
                         "gb_read": None if kind == "hf" else 0.75, "text": " 391\nQ: next", "_raw": {}})
    return meta, summary, rows


# Everything in the database
def dump(url):
    import psycopg

    with psycopg.connect(url) as connection:
        return {table: sorted(connection.execute(f"SELECT * FROM {table}").fetchall(), key=repr) for table in db.TABLES}


def q(url, sql, *args):
    import psycopg

    with psycopg.connect(url) as connection:
        return connection.execute(sql, args or None).fetchall()


def test_record_run_is_idempotent_and_keeps_types(new_db):
    url = new_db()
    meta, summary, rows = fake_run({"base": 10, "pred": 12, "hf": 1})
    db.record_run(url, "run1", meta, summary, rows)
    db.record_run(url, "run1", meta, summary, rows)  # after the next variant: replaces, never duplicates
    db.record_run(url, "run2", meta, summary[:1], rows[:2])
    assert q(url, "SELECT COUNT(*) FROM variants WHERE run_id='run1'") == [(3,)]
    assert q(url, "SELECT COUNT(*) FROM prompt_results") == [(8,)]
    assert q(url, "SELECT run_id FROM runs ORDER BY run_id") == [("run1",), ("run2",)]
    [(hit_rate, text, correct)] = q(url, "SELECT hit_rate, text, correct FROM prompt_results "
                                    "WHERE run_id='run1' AND variant='hf' AND prompt_id='b'")
    assert hit_rate is None and correct is None and text == " 391\nQ: next"  # NULLs stay NULL, text stays text
    [(started_ts, chat)] = q(url, "SELECT started_ts, chat_template FROM runs WHERE run_id='run1'")
    assert isinstance(started_ts, int) and started_ts > 1.7e9 and chat == 0
    assert [row[0] for row in q(url, "SELECT variant FROM variants WHERE run_id='run1' ORDER BY position")] == \
        ["base", "pred", "hf"]


def test_connect_adds_missing_columns(new_db):
    import psycopg

    url = new_db()
    with psycopg.connect(url) as connection:
        connection.execute("CREATE TABLE variants (run_id TEXT, position DOUBLE PRECISION, variant TEXT, "
                           "PRIMARY KEY (run_id, variant))")
    db.connect(url).close()
    columns = {row[0] for row in q(url, "SELECT column_name FROM information_schema.columns "
                                 "WHERE table_schema = current_schema() AND table_name = 'variants'")}
    assert set(db.TABLES["variants"][0]) <= columns


def test_values_fit_typed_columns():
    import numpy as np

    assert db._value("decode_tok_s", "") is None and db._value("decode_tok_s", "12.5") == 12.5
    assert db._value("correct", True) == 1.0 and db._value("kl", np.float32(0.5)) == 0.5
    assert db._value("prompts", np.int64(3)) == 3.0 and db._value("kl", "n/a") is None
    assert db._value("text", 391) == "391" and db._value("started_ts", 1.7e9) == 1700000000


def test_import_matches_record(new_db, tmp_path):
    recorded, imported = new_db(), new_db()
    meta, summary, rows = fake_run({"base": 10, "pred": 12, "hf": 1})
    out = tmp_path / "suite-x"
    suite.write_results(out, summary, rows, [], meta, db=recorded)
    assert db.import_dirs(imported, [out, tmp_path / "not-a-run"]) == ["suite-x"]
    assert dump(recorded) == dump(imported)


def test_migrate_sqlite(new_db, tmp_path):
    old_file = tmp_path / "suite.db"  # shaped like the SQLite version's file, one column short
    meta, summary, rows = fake_run({"base": 10, "pred": 12, "hf": 1})
    connection = sqlite3.connect(old_file)
    for table, (columns, primary_key) in db.TABLES.items():
        columns = [column for column in columns if column != "stall_s"]
        names = ", ".join(f'"{column}"' for column in columns)
        connection.execute(f'CREATE TABLE {table} ({names}, PRIMARY KEY ({", ".join(primary_key)}))')
        source_rows = {"runs": [{"run_id": "old1", "started_ts": 1795000000, "started": meta["started"]}],
                       "variants": [dict(row, run_id="old1", position=index) for index, row in enumerate(summary)],
                       "prompt_results": [dict(row, run_id="old1", position=index) for index,
                                          row in enumerate(rows)]}[table]
        connection.executemany(f'INSERT INTO {table} VALUES ({", ".join("?" * len(columns))})',
                               [[None if row.get(column) == "" else row.get(column) for column in columns]
                                for row in source_rows])
    connection.commit()
    connection.close()
    url = new_db()
    db.record_run(url, "old1", meta, summary[:1], rows[:1])  # an older copy gets replaced
    assert db.migrate_sqlite(old_file, url) == ["old1"]
    assert q(url, "SELECT COUNT(*) FROM variants") == [(3,)] and q(url, "SELECT COUNT(*) FROM prompt_results") == [(6,)]
    assert q(url, "SELECT text FROM prompt_results WHERE variant='hf' AND prompt_id='b'") == [(" 391\nQ: next",)]
    assert q(url, "SELECT COUNT(stall_s) FROM variants") == [(0,)]  # missing column -> NULL


def test_suite_writes_db(tiny, new_db, tmp_path, monkeypatch):  # noqa: F811
    url = new_db()
    monkeypatch.setattr(db, "DEFAULT_DB", url)  # the suite's default database
    out, summary, rows = run_suite(tiny, ["--limit", "1"], tmp_path / "res")
    assert q(url, "SELECT run_id FROM runs") == [("res",)]
    assert [row[0] for row in q(url, "SELECT variant FROM variants ORDER BY position")] == [variant["variant"]
                                                                                            for variant in summary]
    assert q(url, "SELECT COUNT(*) FROM prompt_results") == [(len(rows),)]
    assert q(url, "SELECT predictor FROM variants WHERE variant='noprefetch'") == [("none",)]

    run_suite(tiny, ["--limit", "1", "--only", "kv0", "--no-db"], tmp_path / "x" / "res2")
    assert q(url, "SELECT COUNT(*) FROM runs") == [(1,)]
    other_url = new_db()
    run_suite(tiny, ["--limit", "1", "--only", "kv0", "--db", other_url], tmp_path / "y" / "res3")
    assert q(other_url, "SELECT run_id FROM runs") == [("res3",)] and q(url, "SELECT COUNT(*) FROM runs") == [(1,)]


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

# Fill in the dashboard's variables, as Grafana does
def grafana_sql(sql, variants, category="__all"):
    sql = sql.replace("${variant:sqlstring}", ",".join(f"'{variant}'" for variant in variants))
    return sql.replace("$run", "run1").replace("$category", category)


def test_dashboard_queries_run(new_db):
    import psycopg

    url = new_db()
    dashboard = json.loads((GRAFANA / "dashboards" / "moe-suite.json").read_text(encoding="utf-8"))
    meta, summary, rows = fake_run({"base": 10, "pred": 12, "hf": 1})
    db.record_run(url, "run1", meta, summary, rows)
    connection = psycopg.connect(url)
    run = lambda sql: connection.execute(sql).fetchall()
    names = ["base", "pred", "hf"]

    for variable in dashboard["templating"]["list"]:
        assert variable["datasource"]["uid"] == "moe-suite"
        assert run(grafana_sql(variable["query"], names)), variable["name"]
    results = {}
    for panel in dashboard["panels"]:
        for target in panel["targets"]:
            assert target["datasource"] == {"type": "grafana-postgresql-datasource", "uid": "moe-suite"}
            assert target["rawQuery"] is True and target["format"] == "table" and target["editorMode"] == "code"
            results[panel["title"]] = run(grafana_sql(target["rawSql"], names))
            assert results[panel["title"]], panel["title"]
            # nothing left for Grafana to fill in that the test didn't know about
            assert not re.search(r"\$\w", grafana_sql(target["rawSql"], names)), panel["title"]

    assert results["Predictor speedup per prompt (%)"] == [("a", "pred vs base", 20.0), ("b", "pred vs base", 20.0)]
    assert results["Overall predictor speedup (%)"] == [("pred vs base", 20.0)]
    per_prompt = results["Decode tokens/s per prompt"]
    assert len(per_prompt) == 6 and per_prompt[0] == ("a", "base", 10.0)
    only_facts = run(grafana_sql(dashboard["panels"][0]["targets"][0]["rawSql"], ["pred"], "facts"))
    assert only_facts == [("a", "pred", 12.0)]
    connection.close()


def test_grafana_config_is_consistent():
    from urllib.parse import urlparse

    compose = yaml.safe_load((GRAFANA / "docker-compose.yml").read_text(encoding="utf-8"))
    grafana, postgres = compose["services"]["grafana"], compose["services"]["postgres"]
    assert grafana["ports"] == ["127.0.0.1:3000:3000"] and postgres["ports"] == ["127.0.0.1:5434:5432"]  # local only
    assert "GF_INSTALL_PLUGINS" not in grafana["environment"]  # Postgres support is built in
    env = postgres["environment"]
    default = urlparse(db.COMPOSE_URL)  # DEFAULT_DB is redirected during tests
    assert (default.username, default.password, default.port, default.path[1:]) == \
        (env["POSTGRES_USER"], env["POSTGRES_PASSWORD"], 5434, env["POSTGRES_DB"])

    datasource_file = GRAFANA / "provisioning" / "datasources" / "postgres.yml"
    datasource = yaml.safe_load(datasource_file.read_text())["datasources"][0]
    assert datasource["uid"] == "moe-suite" and datasource["type"] == "grafana-postgresql-datasource"
    assert datasource["url"] == "postgres:5432" and datasource["user"] == env["POSTGRES_USER"]
    assert datasource["jsonData"]["database"] == env["POSTGRES_DB"]
    assert datasource["secureJsonData"]["password"] == env["POSTGRES_PASSWORD"]

    mounts = dict(volume.split(":")[:2] for volume in grafana["volumes"])
    provider = yaml.safe_load((GRAFANA / "provisioning" / "dashboards" / "moe.yml").read_text())["providers"][0]
    assert provider["options"]["path"] == mounts["./dashboards"]
    dashboard = json.loads((GRAFANA / "dashboards" / "moe-suite.json").read_text(encoding="utf-8"))
    home = grafana["environment"]["GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH"]
    assert home == f"{provider['options']['path']}/moe-suite.json"
    assert dashboard["uid"] == "moe-suite"
    assert len({panel["id"] for panel in dashboard["panels"]}) == len(dashboard["panels"])


@pytest.mark.parametrize("bad", ["", "nope"])
def test_parse_and_epoch_edge_cases(bad):
    assert db._parse("decode_tok_s", "") is None and db._parse("decode_tok_s", "3") == 3
    assert db._parse("text", "391") == "391" and db._parse("kl", "1e-05") == 1e-05
    assert db._epoch(bad or None) is None
