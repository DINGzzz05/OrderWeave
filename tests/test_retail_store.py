"""零售会话落库的最小测试：不依赖 tau2 公开种子。"""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.retail_agent import RetailService
from agents.retail_tools import retail_tools
from core.context_engine import ContextEngine
from evaluation.harness import config as harness_config
from mcp_tools.retail_client import RetailMCPClient, RetailMCPProtocolError
from mcp_tools.retail_store import RetailStore


def _store(tmp_path):
    store = RetailStore.__new__(RetailStore)
    store.db_path = tmp_path / "db.sqlite"
    store.language = "en"
    with store._connect() as connection:
        store._create_schema(connection)
    return store


def _rows():
    return [
        {"role": "user", "kind": "message", "content": [{"type": "text", "text": "user message"}]},
        {"role": "assistant", "kind": "message", "content": [{"type": "text", "text": "assistant reply"}]},
    ]


def test_save_turn_writes_visible_window_and_message_log_together(tmp_path):
    store = _store(tmp_path)
    store.begin_turn("u", "c")
    store.save_turn("u", "c", 1, "user message", "assistant reply", messages=_rows())

    assert store.visible_history("u", "c") == [
        {"role": "user", "content": "user message"},
        {"role": "assistant", "content": "assistant reply"},
    ]
    log = store.conversation_log("u", "c")
    assert [row["turn"] for row in log] == [1, 1]
    assert [row["role"] for row in log] == ["user", "assistant"]


def test_save_turn_rolls_back_both_writes_on_log_failure(tmp_path):
    store = _store(tmp_path)
    store.begin_turn("u", "c")
    circular = []
    circular.append(circular)
    with pytest.raises(ValueError):
        store.save_turn("u", "c", 1, "user message", "assistant reply",
                        messages=[{"role": "user", "kind": "message", "content": circular}])

    assert store.visible_history("u", "c") == []
    assert store.conversation_log("u", "c") == []


def test_cross_window_request_index_filters_by_scope_order_and_status(tmp_path):
    source_dir = tmp_path / "source"
    target_dir = tmp_path / "target"
    source_dir.mkdir()
    target_dir.mkdir()
    source, target = _store(source_dir), _store(target_dir)
    index = tmp_path / "request-index.sqlite"
    source.use_shared_request_index(index)
    target.use_shared_request_index(index)

    source.begin_turn("old-client", "old-chat")
    with source._tx() as connection:
        connection.execute("UPDATE sessions SET retail_user_id='customer'")
        connection.executemany(
            "INSERT INTO orders (order_id, user_id, status, payload) VALUES (?, ?, 'delivered', '{}')",
            [("#W1234567", "customer"), ("#W1234568", "customer"), ("#W1234569", "another-customer")],
        )
    source.save_request_plan("old-client", "old-chat", {"goals": [
        {"id": "R1", "kind": "return", "order_id": "#W1234567", "turn": 1, "status": "awaiting_confirmation"},
        {"id": "R2", "kind": "return", "order_id": "#W1234568", "turn": 2, "status": "done"},
        {"id": "R3", "kind": "return", "order_id": "#W1234569", "turn": 3, "status": "open"},
    ]}, 3)
    owner = RetailService._memory_owner("browser-scope", "customer")
    source.index_request_plan("old-client", "old-chat", "customer", owner)

    def lookup(message, scope=owner):
        return target.related_request_goals(scope, "new-client", "new-chat", message)

    assert lookup("继续上次那个") == [{
        "source_conv_id": "old-chat", "id": "R1", "kind": "return",
        "order_id": "#W1234567", "status": "awaiting_confirmation", "summary": None,
    }]
    assert [row["id"] for row in lookup("订单 W1234568 怎么样了")] == ["R2"]
    assert lookup("订单 W1234569 怎么样了") == []
    assert lookup("继续上次那个", scope="different-scope") == []
    assert lookup("你好") == []
    assert source.related_request_goals(owner, "old-client", "old-chat", "继续上次那个") == []

    target.begin_turn("new-client", "new-chat")
    with target._tx() as connection:
        connection.execute("UPDATE sessions SET retail_user_id='customer'")
    captured = {}

    async def extract(**kwargs):
        captured.update(json.loads(kwargs["messages"][0]["content"]))
        return SimpleNamespace(stop_reason="end_turn", content=["{}"])

    service = RetailService(
        target, None, plan_client=SimpleNamespace(messages=SimpleNamespace(create=extract)),
        context_engine=ContextEngine(target),
    )
    context = asyncio.run(service._prepare_turn(
        "继续上次那个", "new-client", "new-chat", memory_scope="browser-scope"))
    assert captured["checklist"] == []
    assert captured["other_conversations"]["items"][0]["order_id"] == "#W1234567"
    assert "id" not in captured["other_conversations"]["items"][0]
    assert context["request"].retail_plan == []
    agent = SimpleNamespace(_transient_blocks=lambda _: [])
    assert "#W1234567" in json.dumps(context["request"].context_view(agent, {}))
    assert "#W1234567" not in json.dumps(context["user_content"])

    source.save_request_plan("old-client", "old-chat", {"goals": []}, 4)
    source.index_request_plan("old-client", "old-chat", "customer", owner)
    assert lookup("继续上次那个") == []


@pytest.mark.skipif(not harness_config.SEED_PATH.is_file(), reason="缺少 τ² retail 公开种子")
def test_search_tools_over_stdio_share_request_index_and_enforce_scope(tmp_path):
    seed = harness_config.SEED_PATH
    index = tmp_path / "shared-requests.sqlite"
    source = RetailStore(tmp_path / "source.sqlite", seed, language="en")
    target = RetailStore(tmp_path / "target.sqlite", seed, language="en")
    source.use_shared_request_index(index)
    snapshot = source.business_snapshot()
    order = snapshot["orders"]["#W4689314"]
    order_id, user_id = order["order_id"], order["user_id"]
    email = snapshot["users"][user_id]["email"]
    source.begin_turn("old-client", "old-window")
    assert source.find_user_by_email("old-client", "old-window", email)["success"]
    source.save_request_plan("old-client", "old-window", {"goals": [
        {"id": "R1", "kind": "return", "order_id": order_id, "status": "done", "turn": 1,
         "summary": "Return the headset", "quote": "右耳断连"},
        {"id": "R2", "kind": "exchange", "order_id": order_id, "status": "open", "turn": 1},
    ]}, 1)
    source.index_request_plan("old-client", "old-window", user_id, RetailService._memory_owner("scope", user_id))
    target.begin_turn("new-client", "new-window")
    req = SimpleNamespace(user_id="new-client", conv_id="new-window", turn=1, request_id="test",
                          message="Find my old order.", retail_memory_scope="scope")
    client = RetailMCPClient(
        db_path=target.db_path, seed_path=seed, language="en", request_index_path=index,
        expected_specs=retail_tools(target), project_root=Path(__file__).resolve().parents[1],
    )

    async def run():
        await client.start()
        try:
            assert {"search_orders", "search_user_requests"} <= set(client.tools())
            for name in ("search_orders", "search_user_requests"):
                assert not (await client.call_tool(name, req, {}))["success"]
            assert target.find_user_by_email(req.user_id, req.conv_id, email)["success"]

            payment = order["payment_history"][0]["amount"]
            orders = await client.call_tool("search_orders", req, {
                "product_id": order["items"][0]["product_id"], "product_query": order["items"][0]["name"],
                "min_amount": payment, "max_amount": payment,
            })
            assert orders["success"]
            assert order_id in {row["order_id"] for row in orders["orders"]}
            assert all(snapshot["orders"][row["order_id"]]["user_id"] == user_id for row in orders["orders"])
            assert not (await client.call_tool("search_orders", req, {"min_amount": 200, "max_amount": 100}))["success"]

            first = await client.call_tool("search_user_requests", req, {"order_id": order_id, "limit": 1})
            assert len(first["requests"]) == 1 and first["has_more"]
            match = await client.call_tool("search_user_requests", req, {"kind": "return", "status": "done", "query": "断连"})
            assert [(row["id"], row["source_conv_id"]) for row in match["requests"]] == [("R1", "old-window")]
            with pytest.raises(RetailMCPProtocolError):
                await client.call_tool("search_user_requests", req, {"memory_scope": "scope"})
            req.retail_memory_scope = "other-scope"
            assert (await client.call_tool("search_user_requests", req, {}))["requests"] == []
            req.retail_memory_scope = None
            assert not (await client.call_tool("search_user_requests", req, {}))["success"]
        finally:
            await client.close()

    asyncio.run(run())
