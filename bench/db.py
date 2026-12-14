"""Suite results in one SQLite file, for the Grafana dashboard (grafana/).

  python main.py dashboard import                      # backfill every bench/results/suite-*/
  python main.py dashboard import bench/results/suite-20261119-003730 --db other.db
  docker compose -f grafana/docker-compose.yml up -d   # then open http://localhost:3000

The suite writes each run into <results dir>/suite.db (bench/results/suite.db by default)
after every variant, next to its CSVs, so the dashboard fills in while a run is going.

Tables (one run = one results folder; run_id = the folder name, e.g. suite-20261119-003730):
  runs            run_id, started_ts (unix seconds), started, device, prompts, prompts_file,
                  reference, chat_template, torch, config_json
  variants        run_id, position, + bench.suite.SUMMARY_COLS        (one row per variant)
  prompt_results  run_id, position, + bench.suite.PROMPT_COLS         (one row per variant x prompt)
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import time
from pathlib import Path

from bench.suite import HERE, PROMPT_COLS, SUMMARY_COLS

DEFAULT_DB = HERE / "results" / "suite.db"

# columns kept as text; every other suite column is a number (or NULL)
TEXT_COLS = {"variant", "kind", "format", "predictor", "gpu_budget", "error", "source",
             "prompt_id", "category", "text",
             "run_id", "started", "device", "prompts_file", "reference", "torch", "config_json"}

RUN_COLS = ["run_id", "started_ts", "started", "device", "prompts", "prompts_file", "reference",
            "chat_template", "torch", "config_json"]

# table -> (columns, primary key)
TABLES = {
    "runs": (RUN_COLS, ["run_id"]),
    "variants": (["run_id", "position", *SUMMARY_COLS], ["run_id", "variant"]),
    "prompt_results": (["run_id", "position", *PROMPT_COLS], ["run_id", "variant", "prompt_id"]),
}


# Function: _type
#
# Params:
#     col (str): column name.
#
# Returns:
#     str: its SQLite type: TEXT (TEXT_COLS), INTEGER (started_ts, Grafana's time axis) or REAL.
#
# Description:
#     Column types for CREATE TABLE.
#
# Usage:
#     _type("decode_tok_s")  -> "REAL"
def _type(col: str) -> str:
    return "TEXT" if col in TEXT_COLS else "INTEGER" if col == "started_ts" else "REAL"


# Function: connect
#
# Params:
#     db_path (str | Path): the SQLite file (created with its folder if missing).
#
# Returns:
#     sqlite3.Connection: with every table in TABLES present and holding all its columns.
#
# Description:
#     Creates missing tables, and adds columns that a newer suite version has but an older
#     database lacks (ALTER TABLE ADD COLUMN), so old databases keep working. Uses SQLite's
#     default rollback journal (not WAL): Grafana reads the file through a Docker bind mount,
#     where WAL's shared-memory file doesn't work.
#
# Usage:
#     con = connect("bench/results/suite.db")
def connect(db_path) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    for name, (cols, pk) in TABLES.items():
        decl = ", ".join(f'"{c}" {_type(c)}' for c in cols)
        con.execute(f'CREATE TABLE IF NOT EXISTS {name} ({decl}, PRIMARY KEY ({", ".join(pk)}))')
        have = {r[1] for r in con.execute(f"PRAGMA table_info({name})")}
        for c in cols:
            if c not in have:
                con.execute(f'ALTER TABLE {name} ADD COLUMN "{c}"')
    con.commit()
    return con


# Function: _insert
#
# Params:
#     con (sqlite3.Connection): open database.
#     table (str): table name (a key of TABLES).
#     rows (list[dict]): rows; missing columns and "" become NULL, extra keys are ignored.
#
# Returns:
#     None
#
# Description:
#     Inserts the rows with the table's column list from TABLES. "" (e.g. the suite's
#     error column of a variant that worked) is stored as NULL, the same as a CSV import.
#
# Usage:
#     _insert(con, "variants", [{"run_id": "r", "position": 0, "variant": "bf16"}])
def _insert(con, table: str, rows) -> None:
    cols = TABLES[table][0]
    sql = f'INSERT INTO {table} ({", ".join(chr(34) + c + chr(34) for c in cols)}) VALUES ({", ".join("?" * len(cols))})'
    con.executemany(sql, [[None if r.get(c) == "" else r.get(c) for c in cols] for r in rows])


# Function: _epoch
#
# Params:
#     started (str): "YYYY-MM-DD HH:MM:SS" in local time (the suite's meta["started"]).
#
# Returns:
#     int | None: unix seconds, or None if it doesn't parse.
#
# Description:
#     Grafana's time axis needs a number; the suite stores a readable string.
#
# Usage:
#     _epoch("2026-11-19 00:37:30")  -> 1795...
def _epoch(started):
    try:
        return int(time.mktime(time.strptime(started, "%Y-%m-%d %H:%M:%S")))
    except (TypeError, ValueError):
        return None


# Function: record_run
#
# Params:
#     db_path (str | Path): the SQLite file.
#     run_id (str): the run's id (its results folder name).
#     meta (dict): the suite's run settings (config.json).
#     summary (list[dict]): one row per variant (SUMMARY_COLS; failed variants too).
#     prompt_rows (list[dict]): one row per (variant, prompt) (PROMPT_COLS).
#
# Returns:
#     None
#
# Description:
#     Replaces everything stored for run_id with these rows, in one transaction: deleting
#     first makes it safe to call after every variant (the suite does), and readers see
#     either the old or the new state, never half. position keeps the suite's order
#     (reference first, prompts in file order) for the dashboard.
#
# Usage:
#     record_run("bench/results/suite.db", "suite-20261119-003730", meta, summary, rows)
def record_run(db_path, run_id: str, meta: dict, summary, prompt_rows) -> None:
    con = connect(db_path)
    try:
        with con:
            for table in TABLES:
                con.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))
            _insert(con, "runs", [{
                "run_id": run_id, "started_ts": _epoch(meta.get("started")), "started": meta.get("started"),
                "device": meta.get("device"), "prompts": meta.get("prompts"),
                "prompts_file": meta.get("prompts_file"), "reference": meta.get("reference"),
                "chat_template": None if meta.get("chat_template") is None else int(bool(meta["chat_template"])),
                "torch": meta.get("torch"), "config_json": json.dumps(meta)}])
            _insert(con, "variants", [dict(s, run_id=run_id, position=i) for i, s in enumerate(summary)])
            _insert(con, "prompt_results", [dict(r, run_id=run_id, position=i) for i, r in enumerate(prompt_rows)])
    finally:
        con.close()


# Function: _parse
#
# Params:
#     col (str): column name.
#     value (str): the CSV cell.
#
# Returns:
#     str | float | int | None: "" -> None; TEXT_COLS stay strings; others become int or float
#         (a cell that isn't a number stays a string).
#
# Description:
#     Undoes csv's everything-is-a-string, so imported runs match recorded ones.
#
# Usage:
#     _parse("decode_tok_s", "12.43")  -> 12.43
def _parse(col: str, value):
    if value is None or value == "":
        return None
    if col in TEXT_COLS:
        return value
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


# Function: load_dir
#
# Params:
#     out (str | Path): a suite results folder (config.json, summary.csv, prompts.csv).
#
# Returns:
#     (dict, list[dict], list[dict]): meta, summary rows, per-prompt rows.
#
# Description:
#     Reads a finished (or partial) run back from its files.
#
# Usage:
#     meta, summary, rows = load_dir("bench/results/suite-20261119-003730")
def load_dir(out):
    out = Path(out)
    meta = json.loads((out / "config.json").read_text(encoding="utf-8"))
    tables = []
    for name in ("summary.csv", "prompts.csv"):
        with open(out / name, encoding="utf-8", newline="") as f:
            tables.append([{k: _parse(k, v) for k, v in row.items()} for row in csv.DictReader(f)])
    return meta, tables[0], tables[1]


# Function: import_dirs
#
# Params:
#     db_path (str | Path): the SQLite file.
#     dirs (list[str | Path]): suite results folders; folders without config.json are skipped.
#
# Returns:
#     list[str]: the run ids imported.
#
# Description:
#     Backfills runs made before the suite wrote the database (or into another database).
#     Importing a run again replaces it.
#
# Usage:
#     import_dirs("bench/results/suite.db", sorted(Path("bench/results").glob("suite-*")))
def import_dirs(db_path, dirs) -> list[str]:
    done = []
    for d in map(Path, dirs):
        if not (d / "config.json").exists():
            continue
        meta, summary, rows = load_dir(d)
        record_run(db_path, d.name, meta, summary, rows)
        done.append(d.name)
    return done


# Function: main
#
# Params:
#     argv (list[str] | None): command-line arguments (None = sys.argv[1:]).
#
# Returns:
#     list[str]: the imported run ids.
#
# Description:
#     `dashboard import [DIR ...] [--db FILE]`: imports the given results folders (default:
#     every bench/results/suite-*) into the dashboard database, and says how to open Grafana.
#
# Usage:
#     python main.py dashboard import
def main(argv=None):
    p = argparse.ArgumentParser(prog="dashboard", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    imp = sub.add_parser("import", help="load suite results folders into the dashboard database")
    imp.add_argument("dirs", nargs="*", help="results folders (default: every bench/results/suite-*)")
    imp.add_argument("--db", default=str(DEFAULT_DB), help=f"database file (default {DEFAULT_DB})")
    args = p.parse_args(argv)
    dirs = args.dirs or sorted(p for p in (HERE / "results").glob("suite-*") if p.is_dir())
    done = import_dirs(args.db, dirs)
    print(f"imported {len(done)} run(s) into {args.db}: {', '.join(done) or '-'}")
    print("dashboard: docker compose -f grafana/docker-compose.yml up -d, then http://localhost:3000")
    return done


if __name__ == "__main__":
    main()
