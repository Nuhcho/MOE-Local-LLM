"""Suite results in PostgreSQL, for the Grafana dashboard (grafana/).

  docker compose -f grafana/docker-compose.yml up -d   # Postgres :5434 + Grafana :3000
  python main.py dashboard import                      # backfill every bench/results/suite-*/
  python main.py dashboard import bench/results/suite-20261119-003730 --db postgresql://...
  python main.py dashboard migrate-sqlite              # copy an old bench/results/suite.db

The suite writes each run into the database after every variant, next to its CSVs, so the
dashboard fills in while a run is going. The database is a libpq URL: --db, else the
MOE_DB_URL environment variable, else DEFAULT_DB (the compose file's Postgres, local only).
A schema can be chosen with ?options=-csearch_path%3D<schema> (the tests use their own).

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
import os
import sqlite3
import time
from pathlib import Path

from bench.suite import HERE, PROMPT_COLS, SUMMARY_COLS

# grafana/docker-compose.yml (bound to 127.0.0.1 only). Not "localhost": on Windows that tries
# ::1 first, which can hang instead of failing.
COMPOSE_URL = "postgresql://moe:moe@127.0.0.1:5434/moe"
DEFAULT_DB = os.environ.get("MOE_DB_URL", COMPOSE_URL)
OLD_SQLITE = HERE / "results" / "suite.db"  # where the SQLite version kept everything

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
# Params:
#     col (str): column name.
# Returns:
#     str: its Postgres type: TEXT (TEXT_COLS), BIGINT (started_ts, Grafana's time axis) or
#         DOUBLE PRECISION.
# Description:
#     Column types for CREATE TABLE.
# Usage:
#     _type("decode_tok_s")  -> "DOUBLE PRECISION"
def _type(col: str) -> str:
    return "TEXT" if col in TEXT_COLS else "BIGINT" if col == "started_ts" else "DOUBLE PRECISION"


# Function: _value
# Params:
#     col (str): column name.
#     v: the value from a suite row (or a CSV / SQLite import).
# Returns:
#     str | float | int | None: what goes into the column. "" -> NULL; numbers in numeric
#         columns become int/float (bools -> 0/1, numpy scalars -> Python); a numeric column's
#         value that isn't a number becomes NULL (Postgres, unlike SQLite, rejects it).
# Description:
#     Makes suite rows fit typed Postgres columns.
# Usage:
#     _value("decode_tok_s", "12.5")  -> 12.5
def _value(col: str, v):
    if v is None or v == "":
        return None
    if col in TEXT_COLS:
        return str(v)
    if col == "started_ts":
        return int(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# Function: connect
# Params:
#     db_url (str): libpq connection URL (e.g. DEFAULT_DB).
# Returns:
#     psycopg.Connection: with every table in TABLES present and holding all its columns.
# Description:
#     Creates missing tables, and adds columns that a newer suite version has but an older
#     database lacks (ALTER TABLE ADD COLUMN IF NOT EXISTS), so old databases keep working.
#     Tables live in the connection's current schema (normally public). Raises
#     psycopg.OperationalError if Postgres isn't running (start it with docker compose); gives
#     up after 5 s unless the URL sets connect_timeout.
# Usage:
#     con = connect(DEFAULT_DB)
def connect(db_url):
    import psycopg

    db_url = str(db_url)
    extra = {} if "connect_timeout" in db_url else {"connect_timeout": 5}
    con = psycopg.connect(db_url, **extra)
    with con.transaction():
        for name, (cols, pk) in TABLES.items():
            decl = ", ".join(f'"{c}" {_type(c)}' for c in cols)
            con.execute(f'CREATE TABLE IF NOT EXISTS {name} ({decl}, PRIMARY KEY ({", ".join(pk)}))')
            for c in cols:
                con.execute(f'ALTER TABLE {name} ADD COLUMN IF NOT EXISTS "{c}" {_type(c)}')
    return con


# Function: _insert
# Params:
#     con (psycopg.Connection): open database.
#     table (str): table name (a key of TABLES).
#     rows (list[dict]): rows; missing columns and "" become NULL, extra keys are ignored.
# Returns:
#     None
# Description:
#     Inserts the rows with the table's column list from TABLES, each value through _value.
# Usage:
#     _insert(con, "variants", [{"run_id": "r", "position": 0, "variant": "bf16"}])
def _insert(con, table: str, rows) -> None:
    cols = TABLES[table][0]
    sql = f'INSERT INTO {table} ({", ".join(chr(34) + c + chr(34) for c in cols)}) VALUES ({", ".join(["%s"] * len(cols))})'
    with con.cursor() as cur:
        cur.executemany(sql, [[_value(c, r.get(c)) for c in cols] for r in rows])


# Function: _epoch
# Params:
#     started (str): "YYYY-MM-DD HH:MM:SS" in local time (the suite's meta["started"]).
# Returns:
#     int | None: unix seconds, or None if it doesn't parse.
# Description:
#     Grafana's time axis needs a number; the suite stores a readable string.
# Usage:
#     _epoch("2026-11-19 00:37:30")  -> 1795...
def _epoch(started):
    try:
        return int(time.mktime(time.strptime(started, "%Y-%m-%d %H:%M:%S")))
    except (TypeError, ValueError):
        return None


# Function: record_run
# Params:
#     db_url (str): the database URL.
#     run_id (str): the run's id (its results folder name).
#     meta (dict): the suite's run settings (config.json).
#     summary (list[dict]): one row per variant (SUMMARY_COLS; failed variants too).
#     prompt_rows (list[dict]): one row per (variant, prompt) (PROMPT_COLS).
# Returns:
#     None
# Description:
#     Replaces everything stored for run_id with these rows, in one transaction: deleting
#     first makes it safe to call after every variant (the suite does), and readers see
#     either the old or the new state, never half. position keeps the suite's order
#     (reference first, prompts in file order) for the dashboard.
# Usage:
#     record_run(DEFAULT_DB, "suite-20261119-003730", meta, summary, rows)
def record_run(db_url, run_id: str, meta: dict, summary, prompt_rows) -> None:
    con = connect(db_url)
    try:
        with con.transaction():
            for table in TABLES:
                con.execute(f"DELETE FROM {table} WHERE run_id = %s", (run_id,))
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
# Params:
#     col (str): column name.
#     value (str): the CSV cell.
# Returns:
#     str | float | int | None: "" -> None; TEXT_COLS stay strings; others become int or float
#         (a cell that isn't a number stays a string).
# Description:
#     Undoes csv's everything-is-a-string, so imported runs match recorded ones.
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
# Params:
#     out (str | Path): a suite results folder (config.json, summary.csv, prompts.csv).
# Returns:
#     (dict, list[dict], list[dict]): meta, summary rows, per-prompt rows.
# Description:
#     Reads a finished (or partial) run back from its files.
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
# Params:
#     db_url (str): the database URL.
#     dirs (list[str | Path]): suite results folders; folders without config.json are skipped.
# Returns:
#     list[str]: the run ids imported.
# Description:
#     Backfills runs made before the suite wrote the database (or into another database).
#     Importing a run again replaces it.
# Usage:
#     import_dirs(DEFAULT_DB, sorted(Path("bench/results").glob("suite-*")))
def import_dirs(db_url, dirs) -> list[str]:
    done = []
    for d in map(Path, dirs):
        if not (d / "config.json").exists():
            continue
        meta, summary, rows = load_dir(d)
        record_run(db_url, d.name, meta, summary, rows)
        done.append(d.name)
    return done


# Function: migrate_sqlite
# Params:
#     sqlite_path (str | Path): a database written by the old SQLite version of this module.
#     db_url (str): the Postgres database.
# Returns:
#     list[str]: the run ids copied.
# Description:
#     Copies every run, row for row, replacing runs with the same id in Postgres (one
#     transaction per run). Columns the old file lacks become NULL.
# Usage:
#     migrate_sqlite("bench/results/suite.db", DEFAULT_DB)
def migrate_sqlite(sqlite_path, db_url) -> list[str]:
    src = sqlite3.connect(f"file:{Path(sqlite_path).as_posix()}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    con = connect(db_url)
    try:
        have = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        run_ids = [r[0] for r in src.execute("SELECT run_id FROM runs ORDER BY run_id")] if "runs" in have else []
        for run_id in run_ids:
            with con.transaction():
                for table in TABLES:
                    con.execute(f"DELETE FROM {table} WHERE run_id = %s", (run_id,))
                    if table in have:
                        rows = [dict(r) for r in src.execute(f"SELECT * FROM {table} WHERE run_id = ?", (run_id,))]
                        _insert(con, table, rows)
        return run_ids
    finally:
        con.close()
        src.close()


# Function: main
# Params:
#     argv (list[str] | None): command-line arguments (None = sys.argv[1:]).
# Returns:
#     list[str]: the imported (or migrated) run ids.
# Description:
#     `dashboard import [DIR ...] [--db URL]`: imports the given results folders (default:
#     every bench/results/suite-*) into the dashboard database.
#     `dashboard migrate-sqlite [FILE] [--db URL]`: copies an old SQLite suite.db (default
#     bench/results/suite.db) into it.
# Usage:
#     python main.py dashboard import
def main(argv=None):
    p = argparse.ArgumentParser(prog="dashboard", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    imp = sub.add_parser("import", help="load suite results folders into the dashboard database")
    imp.add_argument("dirs", nargs="*", help="results folders (default: every bench/results/suite-*)")
    mig = sub.add_parser("migrate-sqlite", help="copy an old SQLite suite.db into Postgres")
    mig.add_argument("file", nargs="?", default=str(OLD_SQLITE), help=f"SQLite file (default {OLD_SQLITE})")
    for sp in (imp, mig):
        sp.add_argument("--db", default=DEFAULT_DB, help="Postgres URL (default: $MOE_DB_URL or the compose database)")
    args = p.parse_args(argv)
    if args.cmd == "migrate-sqlite":
        done = migrate_sqlite(args.file, args.db)
        print(f"copied {len(done)} run(s) from {args.file}: {', '.join(done) or '-'}")
    else:
        dirs = args.dirs or sorted(p for p in (HERE / "results").glob("suite-*") if p.is_dir())
        done = import_dirs(args.db, dirs)
        print(f"imported {len(done)} run(s): {', '.join(done) or '-'}")
    print("dashboard: docker compose -f grafana/docker-compose.yml up -d, then http://localhost:3000")
    return done


if __name__ == "__main__":
    main()
