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

# The Postgres from grafana/docker-compose.yml. Not "localhost": on Windows that tries ::1 first and
# can hang.
COMPOSE_URL = "postgresql://moe:moe@127.0.0.1:5434/moe"
DEFAULT_DB = os.environ.get("MOE_DB_URL", COMPOSE_URL)
OLD_SQLITE = HERE / "results" / "suite.db"  # from before Postgres

# Columns kept as text. All others are numbers.
TEXT_COLS = {"variant", "kind", "format", "predictor", "gpu_budget", "error", "source",
             "prompt_id", "category", "text",
             "run_id", "started", "device", "prompts_file", "reference", "torch", "config_json"}

RUN_COLS = ["run_id", "started_ts", "started", "device", "prompts", "prompts_file", "reference",
            "chat_template", "torch", "config_json"]

# Columns and primary key of each table
TABLES = {
    "runs": (RUN_COLS, ["run_id"]),
    "variants": (["run_id", "position", *SUMMARY_COLS], ["run_id", "variant"]),
    "prompt_results": (["run_id", "position", *PROMPT_COLS], ["run_id", "variant", "prompt_id"]),
}


# Postgres type of a column
def _type(column: str) -> str:
    return "TEXT" if column in TEXT_COLS else "BIGINT" if column == "started_ts" else "DOUBLE PRECISION"


# A value that fits its column: a number, text or None
def _value(column: str, value):
    if value is None or value == "":
        return None
    if column in TEXT_COLS:
        return str(value)
    if column == "started_ts":
        return int(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# Open the database. Makes missing tables, and adds columns that an older database doesn't have.
def connect(db_url):
    import psycopg

    db_url = str(db_url)
    extra = {} if "connect_timeout" in db_url else {"connect_timeout": 5}
    connection = psycopg.connect(db_url, **extra)
    with connection.transaction():
        for name, (columns, primary_key) in TABLES.items():
            definitions = ", ".join(f'"{column}" {_type(column)}' for column in columns)
            key_columns = ", ".join(primary_key)
            connection.execute(f"CREATE TABLE IF NOT EXISTS {name} ({definitions}, PRIMARY KEY ({key_columns}))")
            for column in columns:
                connection.execute(f'ALTER TABLE {name} ADD COLUMN IF NOT EXISTS "{column}" {_type(column)}')
    return connection


# Insert rows (dicts) into a table
def _insert(connection, table: str, rows) -> None:
    columns = TABLES[table][0]
    names = ", ".join(f'"{column}"' for column in columns)
    placeholders = ", ".join(["%s"] * len(columns))
    sql = f"INSERT INTO {table} ({names}) VALUES ({placeholders})"
    with connection.cursor() as cursor:
        cursor.executemany(sql, [[_value(column, row.get(column)) for column in columns] for row in rows])


# The suite's start time as a number, which Grafana needs for its time axis
def _epoch(started):
    try:
        return int(time.mktime(time.strptime(started, "%Y-%m-%d %H:%M:%S")))
    except (TypeError, ValueError):
        return None


# Store a run, replacing what was stored for it. One transaction, so nobody sees half a run.
def record_run(db_url, run_id: str, meta: dict, summary, prompt_rows) -> None:
    connection = connect(db_url)
    try:
        with connection.transaction():
            for table in TABLES:
                connection.execute(f"DELETE FROM {table} WHERE run_id = %s", (run_id,))
            _insert(connection, "runs", [{
                "run_id": run_id, "started_ts": _epoch(meta.get("started")), "started": meta.get("started"),
                "device": meta.get("device"), "prompts": meta.get("prompts"),
                "prompts_file": meta.get("prompts_file"), "reference": meta.get("reference"),
                "chat_template": (None if meta.get("chat_template") is None
                                  else int(bool(meta["chat_template"]))),
                "torch": meta.get("torch"), "config_json": json.dumps(meta)}])
            _insert(connection, "variants", [dict(row, run_id=run_id, position=index)
                                             for index, row in enumerate(summary)])
            _insert(connection, "prompt_results", [dict(row, run_id=run_id, position=index)
                                                   for index, row in enumerate(prompt_rows)])
    finally:
        connection.close()


# A CSV value as text, number or None
def _parse(column: str, value):
    if value is None or value == "":
        return None
    if column in TEXT_COLS:
        return value
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


# Read a run back from its folder
def load_dir(out):
    out = Path(out)
    meta = json.loads((out / "config.json").read_text(encoding="utf-8"))
    tables = []
    for name in ("summary.csv", "prompts.csv"):
        with open(out / name, encoding="utf-8", newline="") as file:
            tables.append([{column: _parse(column, value) for column, value in row.items()}
                           for row in csv.DictReader(file)])
    return meta, tables[0], tables[1]


# Store the runs in these folders. Returns their names.
def import_dirs(db_url, dirs) -> list[str]:
    done = []
    for folder in map(Path, dirs):
        if not (folder / "config.json").exists():
            continue
        meta, summary, rows = load_dir(folder)
        record_run(db_url, folder.name, meta, summary, rows)
        done.append(folder.name)
    return done


# Copy all runs from the old SQLite file
def migrate_sqlite(sqlite_path, db_url) -> list[str]:
    old = sqlite3.connect(f"file:{Path(sqlite_path).as_posix()}?mode=ro", uri=True)
    old.row_factory = sqlite3.Row
    connection = connect(db_url)
    try:
        old_tables = {row[0] for row in old.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        run_ids = []
        if "runs" in old_tables:
            run_ids = [row[0] for row in old.execute("SELECT run_id FROM runs ORDER BY run_id")]
        for run_id in run_ids:
            with connection.transaction():
                for table in TABLES:
                    connection.execute(f"DELETE FROM {table} WHERE run_id = %s", (run_id,))
                    if table in old_tables:
                        rows = [dict(row)
                                for row in old.execute(f"SELECT * FROM {table} WHERE run_id = ?", (run_id,))]
                        _insert(connection, table, rows)
        return run_ids
    finally:
        connection.close()
        old.close()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dashboard", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="cmd", required=True)
    import_parser = commands.add_parser("import", help="load suite results folders into the dashboard database")
    import_parser.add_argument("dirs", nargs="*", help="results folders (default: every bench/results/suite-*)")
    migrate_parser = commands.add_parser("migrate-sqlite", help="copy an old SQLite suite.db into Postgres")
    migrate_parser.add_argument("file", nargs="?", default=str(OLD_SQLITE), help=f"SQLite file (default {OLD_SQLITE})")
    for command in (import_parser, migrate_parser):
        command.add_argument("--db", default=DEFAULT_DB,
                             help="Postgres URL (default: $MOE_DB_URL or the compose database)")
    args = parser.parse_args(argv)
    if args.cmd == "migrate-sqlite":
        done = migrate_sqlite(args.file, args.db)
        print(f"copied {len(done)} run(s) from {args.file}: {', '.join(done) or '-'}")
    else:
        dirs = args.dirs or sorted(path for path in (HERE / "results").glob("suite-*") if path.is_dir())
        done = import_dirs(args.db, dirs)
        print(f"imported {len(done)} run(s): {', '.join(done) or '-'}")
    print("dashboard: docker compose -f grafana/docker-compose.yml up -d, then http://localhost:3000")
    return done


if __name__ == "__main__":
    main()
