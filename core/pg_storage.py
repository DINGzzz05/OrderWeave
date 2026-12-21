"""PostgreSQL namespaces preserve the independent retail sandboxes and ledgers."""
import asyncio
import hashlib
import os
from pathlib import Path
import re
import sqlite3
from collections.abc import Mapping


def enabled():
    mode = os.getenv("OW_STORAGE", "sqlite").strip().lower() or "sqlite"
    if mode not in {"sqlite", "postgres"}:
        raise ValueError(f"OW_STORAGE must be sqlite or postgres, got {mode!r}")
    return mode == "postgres"


def dsn():
    value = os.getenv("OW_PG_DSN", "").strip()
    if not value:
        raise RuntimeError("OW_STORAGE=postgres requires OW_PG_DSN")
    return value


def schema(path):
    path = Path(path).resolve()
    try:
        name = path.relative_to(Path(__file__).resolve().parents[1]).as_posix()
    except ValueError:
        name = path.as_posix()
    return "ow_" + hashlib.sha256(os.path.normcase(name).encode()).hexdigest()[:24]


def raw(path, *, create=True):
    import psycopg
    from psycopg import sql
    db = psycopg.connect(dsn(), autocommit=True, prepare_threshold=None, connect_timeout=5)
    ns = schema(path)
    try:
        if create:
            db.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(ns)))
        # public 仅用于解析扩展类型（pgvector 等）；业务表仍首先命中本 namespace。
        db.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(ns)))
        db.execute("SET lock_timeout='15s'")
        return db
    except Exception:
        db.close()
        raise


def table_exists(path, table):
    """Check a store table without creating the schema or opening a write transaction."""
    import psycopg
    with psycopg.connect(dsn(), autocommit=True, connect_timeout=5) as db:
        return bool(db.execute(
            "SELECT 1 FROM pg_tables WHERE schemaname=%s AND tablename=%s",
            (schema(path), table),
        ).fetchone())


def rename_store(old_path, new_path):
    """Move an entire store schema when its SQLite-style folder is relocated."""
    import psycopg
    from psycopg import sql

    old_ns, new_ns = schema(old_path), schema(new_path)
    if old_ns == new_ns:
        return False
    with psycopg.connect(dsn(), autocommit=True) as db:
        if not db.execute("SELECT 1 FROM pg_namespace WHERE nspname=%s", (old_ns,)).fetchone():
            return False
        if db.execute("SELECT 1 FROM pg_namespace WHERE nspname=%s", (new_ns,)).fetchone():
            raise ValueError(f"Destination store schema already exists: {new_path}")
        db.execute(sql.SQL("ALTER SCHEMA {} RENAME TO {}").format(
            sql.Identifier(old_ns), sql.Identifier(new_ns)))
        return True


class Row(Mapping):
    """sqlite3.Row-like access while retaining duplicate result column names."""

    __slots__ = ("_names", "_values", "_index")

    def __init__(self, names, values):
        self._names = tuple(names)
        self._values = tuple(values)
        self._index = {}
        for index, name in enumerate(self._names):
            self._index.setdefault(name, index)

    def __getitem__(self, key):
        if isinstance(key, (int, slice)):
            return self._values[key]
        return self._values[self._index[key]]

    def __iter__(self):
        return iter(self._names)

    def __len__(self):
        return len(self._values)

    def keys(self):
        return list(self._names)

    def values(self):
        return self._values

    def items(self):
        return tuple(zip(self._names, self._values))


def rows(cur):
    names = [c.name for c in cur.description or ()]
    return lambda values: Row(names, values)


def statement(q):
    q = q.strip()
    if q.startswith("PRAGMA "):
        return "SELECT 1"
    if "FROM sqlite_master" in q:
        return "SELECT tablename AS name FROM pg_tables WHERE schemaname=current_schema() AND tablename='meta'"
    q = q.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "BIGSERIAL PRIMARY KEY")
    q = q.replace("id INTEGER PRIMARY KEY, benchmark", "id BIGSERIAL PRIMARY KEY, benchmark")
    q = q.replace(" REAL", " DOUBLE PRECISION")
    if q.startswith("INSERT OR IGNORE"):
        q = q.replace("INSERT OR IGNORE", "INSERT") + " ON CONFLICT DO NOTHING"
    if q.startswith("INSERT OR REPLACE INTO confirmation_decisions"):
        q = q.replace("INSERT OR REPLACE", "INSERT") + """
          ON CONFLICT(client_user_id,conv_id,turn,op_id) DO UPDATE SET approved=excluded.approved,
          source=excluded.source,reason=excluded.reason,created_at=excluded.created_at"""
    if "json_each" in q:
        q = q.replace("JOIN json_each(plan.payload_json, '$.goals') AS goal",
                      "CROSS JOIN LATERAL jsonb_array_elements(plan.payload_json::jsonb->'goals') AS goal")
        q = q.replace("JOIN json_each(plan.goals_json) AS goal",
                      "CROSS JOIN LATERAL jsonb_array_elements(plan.goals_json::jsonb) AS goal")
        q = q.replace("goal.value ->> '$.", "goal.value ->> '")
        q = q.replace("goal.value ->> 'turn'", "(goal.value ->> 'turn')::int")
        q = q.replace("json_each(:orders)", "jsonb_array_elements_text(:orders::jsonb)")
        q = q.replace("json_array_length(:orders)", "jsonb_array_length(:orders::jsonb)")
        q = q.replace("json_each(:terms)", "jsonb_array_elements_text(:terms::jsonb)")
        q = q.replace("instr(", "strpos(")
    q = re.sub(r"(?<!:):([A-Za-z_][A-Za-z0-9_]*)\b", r"%(\1)s", q)
    return q.replace("?", "%s")


class Connection:
    def __init__(self, path, readonly=False):
        self.db = raw(path, create=not readonly)
        self.db.row_factory = rows
        if readonly:
            self.db.execute("SET default_transaction_read_only=on")

    @property
    def in_transaction(self):
        return bool(self.db.info.transaction_status)

    def execute(self, q, args=None):
        import psycopg
        try:
            if q == "BEGIN IMMEDIATE":
                self.db.execute("BEGIN")
                # Existing read/check/write sequences require a common writer boundary.
                return self.db.execute("SELECT pg_advisory_xact_lock(hashtextextended(current_schema()::text,0))")
            return self.db.execute(statement(q), args)
        except psycopg.Error as exc:
            raise sqlite3.DatabaseError(f"Postgres {exc.sqlstate}: {exc.diag.message_primary}") from exc

    def executescript(self, script):
        with self.db.transaction():
            self.execute(script)

    def executemany(self, q, args):
        with self.db.transaction(), self.db.cursor() as cur:
            cur.executemany(statement(q), args)

    def commit(self):
        if self.in_transaction:
            self.db.execute("COMMIT")

    def rollback(self):
        if self.in_transaction:
            self.db.execute("ROLLBACK")

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, typ, exc, tb):
        if self.in_transaction:
            self.execute("ROLLBACK" if typ else "COMMIT")


def connect(path, *, readonly=False, **kw):
    if enabled():
        return Connection(path, readonly=readonly)
    return sqlite3.connect(path, **kw)


def checkpoint(path):
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row

    class Saver(PostgresSaver):
        # Windows Proactor loops cannot use psycopg AsyncConnection.
        async def aget_tuple(self, *args, **kw):
            return await asyncio.to_thread(self.get_tuple, *args, **kw)

        async def aput(self, *args, **kw):
            return await asyncio.to_thread(self.put, *args, **kw)

        async def aput_writes(self, *args, **kw):
            return await asyncio.to_thread(self.put_writes, *args, **kw)

        async def alist(self, *args, **kw):
            for item in await asyncio.to_thread(lambda: list(self.list(*args, **kw))):
                yield item

        async def acopy_thread(self, *args, **kw):
            return await asyncio.to_thread(self.copy_thread, *args, **kw)

        async def adelete_thread(self, *args, **kw):
            return await asyncio.to_thread(self.delete_thread, *args, **kw)

        async def adelete_for_runs(self, *args, **kw):
            return await asyncio.to_thread(self.delete_for_runs, *args, **kw)

        async def aprune(self, *args, **kw):
            return await asyncio.to_thread(self.prune, *args, **kw)

        async def aget_delta_channel_history(self, *, config, channels):
            return await asyncio.to_thread(
                self.get_delta_channel_history, config=config, channels=channels)

        async def close(self):
            await asyncio.to_thread(self.conn.close)

    db = raw(path)
    db.row_factory = dict_row
    saver = Saver(db)
    try:
        saver.setup()
        return saver
    except Exception:
        db.close()
        raise


def discard_temporary(folder):
    import tempfile
    folder = Path(folder).resolve()
    if folder.parent != Path(tempfile.gettempdir()).resolve() or not folder.name.startswith("orderweave-"):
        raise ValueError("Expected a temporary web sandbox")
    import psycopg
    with psycopg.connect(dsn()) as db:
        for name in ("retail.sqlite", "ledger.sqlite", "checkpoints.sqlite"):
            db.execute(f"DROP SCHEMA IF EXISTS {schema(folder / name)} CASCADE")
