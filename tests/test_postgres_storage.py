"""PostgreSQL backend parity checks. Opt in with ORDERWEAVE_TEST_PG_DSN (or run the suite in postgres mode)."""
from contextlib import closing
import asyncio
import os
from types import SimpleNamespace
from typing import TypedDict
import uuid

import pytest

from core import pg_storage

PG_DSN = os.getenv("ORDERWEAVE_TEST_PG_DSN") or (
    os.getenv("OW_PG_DSN") if os.getenv("OW_STORAGE", "").lower() == "postgres" else ""
)
pytestmark = pytest.mark.skipif(not PG_DSN, reason="requires a PostgreSQL test database")


@pytest.fixture
def postgres(tmp_path, monkeypatch):
    monkeypatch.setenv("OW_STORAGE", "postgres")
    monkeypatch.setenv("OW_PG_DSN", PG_DSN)
    created = []

    def track(path):
        path = tmp_path / path if not os.path.isabs(str(path)) else path
        created.append(path)
        return path

    yield track
    from psycopg import sql
    import psycopg

    with psycopg.connect(PG_DSN, autocommit=True) as db:
        for path in created:
            db.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(pg_storage.schema(path))))


def _store(path):
    from mcp_tools.retail_store import RetailStore

    store = RetailStore.__new__(RetailStore)
    store.db_path = path
    store.language = "en"
    with closing(store._connect()) as connection:
        store._create_schema(connection)
    return store


def test_store_state_is_isolated_per_schema(postgres):
    first_path = postgres("first.sqlite")
    second_path = postgres("second.sqlite")
    first, second = _store(first_path), _store(second_path)
    assert pg_storage.schema(first_path) != pg_storage.schema(second_path)

    first.begin_turn("u", "c")
    first.save_turn("u", "c", 1, "hello", "world", messages=[
        {"role": "user", "kind": "message", "content": [{"type": "text", "text": "hello"}]},
        {"role": "assistant", "kind": "message", "content": [{"type": "text", "text": "world"}]},
    ])
    first.save_task_facts("u", "c", [{"id": "f1", "text": "hello"}], 1)

    assert first.visible_history("u", "c") == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "world"},
    ]
    assert first.task_facts("u", "c")[0] == [{"id": "f1", "text": "hello"}]
    assert first.conversation_log("u", "c")[0]["content"][0]["text"] == "hello"
    assert second.visible_history("u", "c") == []
    assert second.conversation_log("u", "c") == []


def test_checkpoint_round_trips_across_reopen(postgres):
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.graph import END, START, StateGraph

    class State(TypedDict):
        value: int

    def increment(state):
        return {"value": state["value"] + 1}

    builder = StateGraph(State)
    builder.add_node("increment", increment)
    builder.add_edge(START, "increment")
    builder.add_edge("increment", END)
    path = postgres("checkpoints.sqlite")
    config = {"configurable": {"thread_id": "conversation"}}

    async def run():
        saver = await asyncio.to_thread(pg_storage.checkpoint, path)
        assert isinstance(saver, PostgresSaver)
        graph = builder.compile(checkpointer=saver)
        await graph.ainvoke({"value": 1}, config)
        await saver.close()

        reopened = await asyncio.to_thread(pg_storage.checkpoint, path)
        graph = builder.compile(checkpointer=reopened)
        try:
            snapshot = await graph.aget_state(config)
            assert snapshot.values == {"value": 2}
        finally:
            await reopened.close()

    asyncio.run(run())


def test_store_schema_can_follow_a_relocated_folder(postgres):
    old_path = postgres("old.sqlite")
    new_path = postgres("new.sqlite")
    store = _store(old_path)
    store.begin_turn("u", "c")
    assert pg_storage.rename_store(old_path, new_path)
    assert not pg_storage.table_exists(old_path, "sessions")
    store.db_path = new_path
    assert store.current_turn("u", "c") == 1


def test_rrf_leaderboard_supports_numeric_named_parameters(postgres):
    from api.rrf_lab import leaderboard

    path = postgres("rrf_lab.sqlite3")
    bench = SimpleNamespace(root=path.parent, key="test-benchmark")
    rows = leaderboard(bench, {
        "constant": 60, "bm25_percent": 50, "candidate_k": 10,
        "hit5": 4, "hit1": 2, "mrr": 0.5,
    })
    assert rows == [{"constant": 60, "bm25_percent": 50, "candidate_k": 10,
                     "hit5": 4, "hit1": 2, "mrr": 0.5}]


def test_sqlite_tables_migrate_idempotently(postgres, monkeypatch):
    import sqlite3

    from core import migrate_storage
    from evaluation.retail_ledger import RetailLedger

    path = postgres("ledger.sqlite")
    monkeypatch.setenv("OW_STORAGE", "sqlite")
    ledger = RetailLedger(path=path, budget_cny=1.0, input_price_cny_per_mtok=2,
                          output_price_cny_per_mtok=8, run_id="migration-test", model="fake")
    reservation = ledger.reserve("user", {"model": "fake", "max_tokens": 16, "messages": []})
    ledger.settle_failure(reservation, "offline", 1.0)

    monkeypatch.setenv("OW_STORAGE", "postgres")
    with closing(sqlite3.connect(path)) as source:
        migrate_storage.copy_tables(path, source)
        migrate_storage.copy_tables(path, source)
    with closing(pg_storage.connect(path, readonly=True)) as db:
        assert db.execute("SELECT status, error FROM entries").fetchone()["status"] == "failed"
        assert db.execute("SELECT count(*) FROM entries").fetchone()[0] == 1
    from evaluation.harness.session import ledger_cost

    assert ledger_cost(path)["stages"]["user"]["requests"] == 1


class _Encoder:
    dimension = 4
    index_tag = "postgres-storage-test"
    calls = 0

    def __call__(self, texts):
        type(self).calls += 1
        return [[1.0, 0.0, 0.0, 0.0] if "alpha" in text.lower() else [0.0, 1.0, 0.0, 0.0]
                for text in texts]


class _MemoryEncoder:
    tag = "postgres-memory-test"
    dimension = 4

    def encode_documents(self, texts):
        return [[1.0, 0.0, 0.0, 0.0] if "邮件" in text else [0.0, 1.0, 0.0, 0.0]
                for text in texts]

    def encode_query(self, text):
        return [1.0, 0.0, 0.0, 0.0] if "邮件" in text or "inbox" in text else [0.0, 1.0, 0.0, 0.0]

    def close(self):
        return None


class _MemoryClient:
    def __init__(self, ops):
        self.ops = ops
        self.messages = self

    async def create(self, **kwargs):
        from types import SimpleNamespace

        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=__import__("json").dumps(self.ops))],
        )


def test_long_term_memory_tables_outbox_and_pgvector_work(postgres):
    from memory.long_term import LongTermMemory

    path = postgres("memory.sqlite")
    ops = {
        "add": [
            {
                "kind": "preference",
                "subject": "contact",
                "value": "通过邮件联系",
                "quote": "我更喜欢通过邮件联系",
            }
        ]
    }
    memory = LongTermMemory(
        path,
        client=_MemoryClient(ops),
        model="fake",
        encoder=_MemoryEncoder(),
        worker_enabled=False,
        retry_backoff_seconds=0,
    )
    with memory.store._tx() as connection:
        memory.enqueue_turn(
            connection,
            owner="owner",
            client_user_id="u",
            conv_id="c",
            turn=1,
            message="我更喜欢通过邮件联系",
            reply="好的",
        )
    assert asyncio.run(memory.process_pending()) == 1
    assert memory.stats("owner")["items"]["active"] == 1
    assert memory.stats("owner")["episodes"] == 1
    entries = asyncio.run(memory.recall("owner", "other", "inbox"))
    assert any(entry.ref_type == "item" and "邮件" in entry.content for entry in entries)
    assert asyncio.run(memory.reindex("owner")) == {"items": 1, "episodes": 1}
    item_id = next(entry.ref_id for entry in entries if entry.ref_type == "item")
    assert asyncio.run(memory.forget("owner", item_id=item_id, actor="user")) == 1
    assert memory.stats("owner")["items"].get("active", 0) == 0
    assert asyncio.run(memory.recall("owner", "other", "inbox")) == []

    import psycopg
    from psycopg import sql

    with psycopg.connect(PG_DSN) as db:
        tables = [
            row[0]
            for row in db.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname=%s AND tablename LIKE 'memory_vec_%%'",
                (pg_storage.schema(path),),
            ).fetchall()
        ]
    assert tables
    asyncio.run(memory.close())


def test_pgvector_manual_index_cache_and_parent_children(postgres):
    from mcp_tools.manual_pipeline import expand, parent_store
    from mcp_tools.manual_retrieval import manual_collection
    import psycopg

    with psycopg.connect(PG_DSN) as db:
        if not db.execute("SELECT 1 FROM pg_namespace WHERE nspname='manual_rag'").fetchone():
            pytest.skip("manual_rag schema is not bootstrapped")

    rows = [
        {"doc_id": "test.pdf", "evidence_id": "test:1", "page": 1, "title": "Alpha",
         "content": "alpha instructions", "source_kind": "manual_pdf", "rerank_score": .9},
        {"doc_id": "test.pdf", "evidence_id": "test:2", "page": 1, "title": "Beta",
         "content": "beta instructions", "source_kind": "manual_pdf", "rerank_score": .8},
    ]
    encoder = _Encoder()
    index = manual_collection(rows, "127.0.0.1", 8002, build=True, cloud_embedding=encoder)
    parent_table = parent_store(None, rows)
    query = f"alpha instructions {uuid.uuid4().hex}"
    try:
        hits = index.search(query, "test.pdf", 2)
        assert [hit["evidence_id"] for hit in hits] == ["test:1", "test:2"]

        redis_url = os.getenv("REDIS_URL")
        if redis_url:
            import redis

            try:
                redis.Redis.from_url(redis_url, socket_connect_timeout=.5).ping()
            except redis.RedisError:
                redis_url = ""
        if redis_url:
            cached_query = f"alpha cached {uuid.uuid4().hex}"
            before = _Encoder.calls
            assert index.search(cached_query, "test.pdf", 2)[0]["evidence_id"] == "test:1"
            after_first = _Encoder.calls
            assert index.search(cached_query, "test.pdf", 2)[0]["evidence_id"] == "test:1"
            assert _Encoder.calls == after_first
            assert after_first == before + 1

        assert [row["evidence_id"] for row in expand(parent_table, [rows[0]])] == ["test:1", "test:2"]
    finally:
        from psycopg import sql

        with psycopg.connect(PG_DSN, autocommit=True) as db:
            for table in (index.name, parent_table):
                db.execute(sql.SQL("DROP TABLE IF EXISTS manual_rag.{}").format(sql.Identifier(table)))
