"""Migrate existing SQLite stores to PostgreSQL. Run from the project root with the old application stopped."""
from collections import defaultdict
from contextlib import closing
import os
from pathlib import Path
import sqlite3

from dotenv import load_dotenv
import psycopg
from psycopg import sql
from core import pg_storage as pg


def bootstrap():
    """Create the pgvector extension, application role, and manual index schema.

    OW_ADMIN_PASSWORD is only required for this first step; the application uses
    the unprivileged OW_PG_DSN afterwards.
    """
    opts = psycopg.conninfo.conninfo_to_dict(pg.dsn())
    if not opts.get("password"):
        raise ValueError("OW_PG_DSN must include the ow_app password")
    if not os.getenv("OW_ADMIN_PASSWORD"):
        raise ValueError("OW_ADMIN_PASSWORD is required to bootstrap PostgreSQL")
    database = opts.get("dbname") or "orderweave"
    with psycopg.connect(**dict(opts, user="ow_admin", password=os.environ["OW_ADMIN_PASSWORD"])) as db:
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        if not db.execute("SELECT 1 FROM pg_roles WHERE rolname='ow_app'").fetchone():
            db.execute(sql.SQL("CREATE ROLE ow_app LOGIN PASSWORD {}").format(sql.Literal(opts["password"])))
        db.execute(sql.SQL("GRANT CONNECT, CREATE ON DATABASE {} TO ow_app").format(sql.Identifier(database)))
        db.execute("CREATE SCHEMA IF NOT EXISTS manual_rag AUTHORIZATION ow_app")
        db.execute("ALTER SCHEMA manual_rag OWNER TO ow_app")


def copy_checkpoints(path, src):
    from langgraph.checkpoint.sqlite import SqliteSaver
    with closing(sqlite3.connect(":memory:")) as snapshot:
        src.backup(snapshot)
        old = SqliteSaver(snapshot)
        items = list(old.list(None))
    saver = pg.checkpoint(path)
    with closing(saver.conn) as db:
        if db.execute("select count(*) as n from checkpoints").fetchone()["n"] > len(items):
            raise ValueError("Destination contains newer checkpoints")
        with db.transaction():
            for item in reversed(items):
                saved = saver.get_tuple(item.config)
                if saved is None:
                    cfg = item.parent_config or {"configurable": {**item.config["configurable"], "checkpoint_id": None}}
                    saver.put(cfg, item.checkpoint.copy(), item.metadata, item.checkpoint["channel_versions"])
                    writes = defaultdict(list)
                    for task, key, val in item.pending_writes or ():
                        writes[task].append((key, val))
                    for task, pairs in writes.items():
                        saver.put_writes(item.config, pairs, task)
                saved = saver.get_tuple(item.config)
                if (not saved or saved.checkpoint["channel_values"] != item.checkpoint["channel_values"]
                        or len(saved.pending_writes or []) != len(item.pending_writes or [])):
                    raise ValueError(f"Checkpoint verification failed: {path}")
        print(path, len(items), "checkpoints")


def copy_tables(path, src):
    from mcp_tools.retail_store import RetailStore
    tables = [t for t, in src.execute("select name from sqlite_master where type='table' and name not like 'sqlite_%'")]
    if not tables:
        return
    with closing(pg.Connection(path)) as dst, dst.db.transaction():
        if "orders" in tables:
            RetailStore._create_schema(dst)
        total = 0
        for table in tables:
            ident = sql.Identifier(table)
            info = src.execute("SELECT name,type,\"notnull\",pk FROM pragma_table_info(?)", (table,)).fetchall()
            names = [r[0] for r in info]
            if "orders" not in tables:
                defs = []
                for name, typ, required, pk in info:
                    if typ not in {"REAL", "TEXT", "INTEGER"}:
                        raise ValueError(f"Unsupported SQLite column type for migration: {table}.{name} {typ}")
                    typ = {"REAL":"DOUBLE PRECISION","TEXT":"TEXT","INTEGER":"BIGINT"}[typ]
                    if table == "results" and name == "id":
                        typ = "BIGSERIAL"
                    defs.append(sql.SQL("{} {}").format(sql.Identifier(name), sql.SQL(typ + (" NOT NULL" if required else ""))))
                for idx, unique in src.execute("SELECT name,\"unique\" FROM pragma_index_list(?)", (table,)):
                    keys = [sql.Identifier(k) for k, in src.execute("SELECT name FROM pragma_index_info(?)", (idx,))]
                    if unique:
                        defs.append(sql.SQL("UNIQUE ({})").format(sql.SQL(",").join(keys)))
                if table == "results":
                    defs.append(sql.SQL("PRIMARY KEY(id)"))
                dst.db.execute(sql.SQL("CREATE TABLE IF NOT EXISTS {} ({})").format(ident,sql.SQL(",").join(defs)))
            cols = sql.SQL(",").join(map(sql.Identifier, names))
            original = src.execute('SELECT * FROM "' + table.replace('"','""') + '"').fetchall()
            with dst.db.cursor() as cur:
                if not cur.execute(sql.SQL("SELECT 1 FROM {} LIMIT 1").format(ident)).fetchone():
                    with cur.copy(sql.SQL("COPY {} ({}) FROM STDIN").format(ident, cols)) as cp:
                        for record in original:
                            cp.write_row(record)
                copied = cur.execute(sql.SQL("SELECT {} FROM {}").format(cols,ident)).fetchall()
                if sorted(original,key=repr) != sorted([tuple(r.values()) for r in copied],key=repr):
                    raise ValueError(f"Different destination data: {path} {table}")
                if table in ("retail_events","results") and original:
                    key = "event_id" if table == "retail_events" else "id"
                    cur.execute(f"SELECT setval(pg_get_serial_sequence('{table}','{key}'),max({key})) FROM {table}")
            total += len(original)
        print(path, total, "rows verified")


def sqlite_paths():
    paths = [*Path("data/retail").glob("*.db"), *Path("data/retail").glob("*.sqlite"),
             *Path("data/web-sessions").rglob("*.sqlite"),
             Path("evaluation/data/techmanualqa/rrf_lab.sqlite3")]
    return sorted({path.resolve() for path in paths if path.is_file()})


def migrate(paths=None):
    migrated = 0
    for path in sorted(paths if paths is not None else sqlite_paths()):
        path = Path(path).resolve()
        if not path.is_file():
            continue
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as src:
            tables = {name for name, in src.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )}
            if "checkpoints" in tables:
                copy_checkpoints(path, src)
            elif tables:
                src.execute("BEGIN")
                copy_tables(path, src)
            else:
                continue
            migrated += 1
    print(f"{migrated} SQLite stores migrated and verified")


if __name__ == "__main__":
    load_dotenv(".env")
    bootstrap()
    migrate()
