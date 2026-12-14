"""Dashboard database (bench/db.py) and the Grafana setup in grafana/."""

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
#
# Params:
#     tok_s (dict): variant name -> decode tok/s for every prompt.
#
# Returns:
#     (dict, list[dict], list[dict]): meta, summary rows, per-prompt rows shaped like the suite's:
#         "base" (predictor none) and "pred" (combined) on the same store, plus an hf variant.
#
# Description:
#     Suite-shaped results without running a model.
#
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
#
# Params:
#     path (Path): a dashboard database.
#
# Returns:
#     dict: table -> sorted list of row tuples.
#
# Description:
#     Whole-database snapshot for equality checks.
#
# Usage:
#     assert dump(a) == dump(b)
def dump(path):
    con = sqlite3.connect(path)
    try:
        return {t: sorted(con.execute(f"SELECT * FROM {t}").fetchall(), key=repr) for t in db.TABLES}
    finally:
        con.close()


def test_record_run_is_idempotent_and_keeps_types(tmp_path):
    f = tmp_path / "d" / "suite.db"
    meta, summary, rows = fake_run({"base": 10, "pred": 12, "hf": 1})
    db.record_run(f, "run1", meta, summary, rows)
    db.record_run(f, "run1", meta, summary, rows)  # after the next variant: replaces, never duplicates
    db.record_run(f, "run2", meta, summary[:1], rows[:2])
    con = sqlite3.connect(f)
    assert con.execute("SELECT COUNT(*) FROM variants WHERE run_id='run1'").fetchone() == (3,)
    assert con.execute("SELECT COUNT(*) FROM prompt_results").fetchone() == (8,)
    assert con.execute("SELECT run_id FROM runs ORDER BY run_id").fetchall() == [("run1",), ("run2",)]
    hit, text, correct = con.execute("SELECT hit_rate, text, correct FROM prompt_results "
                                     "WHERE run_id='run1' AND variant='hf' AND prompt_id='b'").fetchone()
    assert hit is None and correct is None and text == " 391\nQ: next"  # NULLs stay NULL, text stays text
    ts, chat = con.execute("SELECT started_ts, chat_template FROM runs WHERE run_id='run1'").fetchone()
    assert isinstance(ts, int) and ts > 1.7e9 and chat == 0
    assert [r[0] for r in con.execute("SELECT variant FROM variants WHERE run_id='run1' ORDER BY position")] == \
        ["base", "pred", "hf"]


def test_connect_adds_missing_columns(tmp_path):
    f = tmp_path / "old.db"
    con = sqlite3.connect(f)
    con.execute("CREATE TABLE variants (run_id TEXT, position REAL, variant TEXT, PRIMARY KEY (run_id, variant))")
    con.commit()
    con.close()
    con = db.connect(f)
    cols = {r[1] for r in con.execute("PRAGMA table_info(variants)")}
    assert set(db.TABLES["variants"][0]) <= cols
    con.close()


def test_import_matches_record(tmp_path):
    meta, summary, rows = fake_run({"base": 10, "pred": 12, "hf": 1})
    out = tmp_path / "suite-x"
    suite.write_results(out, summary, rows, [], meta, db=tmp_path / "rec.db")
    assert db.import_dirs(tmp_path / "imp.db", [out, tmp_path / "not-a-run"]) == ["suite-x"]
    assert dump(tmp_path / "rec.db") == dump(tmp_path / "imp.db")


def test_suite_writes_db(tiny, tmp_path):  # noqa: F811
    out, summary, rows = run_suite(tiny, ["--limit", "1"], tmp_path / "res")
    f = tmp_path / "suite.db"  # default: next to the results folder
    con = sqlite3.connect(f)
    assert con.execute("SELECT run_id FROM runs").fetchall() == [("res",)]
    assert [r[0] for r in con.execute("SELECT variant FROM variants ORDER BY position")] == \
        [s["variant"] for s in summary]
    assert con.execute("SELECT COUNT(*) FROM prompt_results").fetchone() == (len(rows),)
    assert con.execute("SELECT predictor FROM variants WHERE variant='noprefetch'").fetchone() == ("none",)
    con.close()

    run_suite(tiny, ["--limit", "1", "--only", "kv0", "--no-db"], tmp_path / "x" / "res")
    assert not (tmp_path / "x" / "suite.db").exists()
    run_suite(tiny, ["--limit", "1", "--only", "kv0", "--db", str(tmp_path / "own.db")], tmp_path / "y" / "res")
    assert (tmp_path / "own.db").exists() and not (tmp_path / "y" / "suite.db").exists()


def test_cli_import(tmp_path):
    from main import main

    meta, summary, rows = fake_run({"base": 10, "pred": 12, "hf": 1})
    suite.write_results(tmp_path / "suite-a", summary, rows, [], meta)
    assert main(["dashboard", "import", str(tmp_path / "suite-a"), "--db", str(tmp_path / "c.db")]) == ["suite-a"]
    assert dump(tmp_path / "c.db")["variants"]


# ---- the Grafana dashboard ------------------------------------------------------------------------

# Function: grafana_sql
#
# Params:
#     sql (str): a query from the dashboard JSON.
#     variants (list[str]): what the multi-value $variant expands to.
#
# Returns:
#     str: the query with the dashboard variables replaced the way Grafana does.
#
# Description:
#     $run -> the run id, ${variant:sqlstring} -> 'a','b', $category -> the "All" value.
#
# Usage:
#     con.execute(grafana_sql(panel_sql, ["base", "pred"]))
def grafana_sql(sql, variants, category="__all"):
    sql = sql.replace("${variant:sqlstring}", ",".join(f"'{v}'" for v in variants))
    return sql.replace("$run", "run1").replace("$category", category)


def test_dashboard_queries_run(tmp_path):
    dash = json.loads((GRAFANA / "dashboards" / "moe-suite.json").read_text(encoding="utf-8"))
    meta, summary, rows = fake_run({"base": 10, "pred": 12, "hf": 1})
    db.record_run(tmp_path / "s.db", "run1", meta, summary, rows)
    con = sqlite3.connect(tmp_path / "s.db")
    names = ["base", "pred", "hf"]

    for v in dash["templating"]["list"]:
        assert con.execute(grafana_sql(v["query"], names)).fetchall(), v["name"]
    results = {}
    for p in dash["panels"]:
        for t in p["targets"]:
            assert t["datasource"]["uid"] == "moe-suite" and t["queryText"] == t["rawQueryText"]
            results[p["title"]] = con.execute(grafana_sql(t["queryText"], names)).fetchall()
            assert results[p["title"]], p["title"]
            # nothing left for Grafana to fill in that the test didn't know about
            assert not re.search(r"\$\w", grafana_sql(t["queryText"], names)), p["title"]

    assert results["Predictor speedup per prompt (%)"] == [("a", "pred vs base", 20.0), ("b", "pred vs base", 20.0)]
    assert results["Overall predictor speedup (%)"] == [("pred vs base", 20.0)]
    per_prompt = results["Decode tokens/s per prompt"]
    assert len(per_prompt) == 6 and per_prompt[0] == ("a", "base", 10.0)
    only_facts = con.execute(grafana_sql(dash["panels"][0]["targets"][0]["queryText"], ["pred"], "facts")).fetchall()
    assert only_facts == [("a", "pred", 12.0)]


def test_grafana_config_is_consistent():
    compose = yaml.safe_load((GRAFANA / "docker-compose.yml").read_text(encoding="utf-8"))
    g = compose["services"]["grafana"]
    assert g["ports"] == ["127.0.0.1:3000:3000"]  # local only
    assert "frser-sqlite-datasource" in g["environment"]["GF_INSTALL_PLUGINS"]
    mounts = dict(v.split(":")[:2] for v in g["volumes"])
    assert mounts["../bench/results"] == "/var/lib/grafana/moe"
    assert (GRAFANA / "../bench/results").resolve() == (db.DEFAULT_DB.parent).resolve()

    ds = yaml.safe_load((GRAFANA / "provisioning" / "datasources" / "sqlite.yml").read_text())["datasources"][0]
    assert ds["uid"] == "moe-suite" and ds["type"] == "frser-sqlite-datasource"
    assert ds["jsonData"]["path"] == f"/var/lib/grafana/moe/{db.DEFAULT_DB.name}"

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
