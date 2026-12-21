"""Web 控制台机制检查：事件父子关系、快照差异与一轮 SSE 主路径；模型为脚本 Fake。"""
import asyncio
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

from agents.agent_loop import run_tool_loop
from agents.agent_orchestrator import AgentResponse, AgentType, RoutingDecision
from agents.retail_agent import RetailService
from agents.retail_support import SupportAnalysis, update_support_record
from agents.tools import AgentToolSpec
from api import web_console
from evaluation.retail_ledger import BudgetedClient, RetailLedger
from mcp_tools.retail_store import RetailStore
from monitor import live_events

EMAIL = "sofia.li7352@example.com"


def test_spans_nest_and_parallel_children_share_parent():
    events = []

    async def child(name):
        with live_events.span("step", name):
            await asyncio.sleep(0)
            live_events.emit("tool", name + "-tool")

    async def scenario():
        with live_events.capture(events.append):
            with live_events.span("node", "root"):
                await asyncio.gather(child("a"), child("b"))

    asyncio.run(scenario())
    root = events[0]["id"]
    starts = {e["name"]: e for e in events if e["type"] == "start"}
    assert starts["a"]["parent"] == root and starts["b"]["parent"] == root
    tools = {e["name"]: e["parent"] for e in events if e["type"] == "point"}
    assert tools == {"a-tool": starts["a"]["id"], "b-tool": starts["b"]["id"]}
    assert events[-1]["type"] == "end" and events[-1]["id"] == root


def test_no_sink_is_noop_and_sink_errors_never_propagate():
    with live_events.span("node", "x") as handle:
        assert handle.id is None

    def broken(_event):
        raise RuntimeError("boom")

    with live_events.capture(broken):
        live_events.emit("tool", "t")
        with live_events.span("node", "y"):
            pass


def test_diff_compares_new_business_rows_with_seed_and_tracks_state_rows():
    seed = {"orders": {"#W1": {"order_id": "#W1", "status": "pending", "items": [{"price": 1}]}}}
    previous = {"business": {"orders": {}}, "state": {"pending_actions": {}}}
    current = {"business": {"orders": {"#W1": {"order_id": "#W1", "status": "cancelled", "items": [{"price": 1}]}}},
               "state": {"pending_actions": {"op1": {"status": "displayed", "updated_at": "t1"}}}}
    changes = web_console.diff_snapshots(previous, current, lambda t, k: seed.get(t, {}).get(k))
    order = next(c for c in changes if c["table"] == "orders")
    assert order["fields"] == [{"path": "status", "before": "pending", "after": "cancelled"}]
    assert {"group": "state", "table": "pending_actions", "key": "op1", "op": "added"} in changes
    later = {**current, "state": {"pending_actions": {"op1": {"status": "consumed", "updated_at": "t2"}}}}
    fields = web_console.diff_snapshots(current, later, lambda t, k: None)[0]["fields"]
    assert fields == [{"path": "status", "before": "displayed", "after": "consumed"}]


def test_graph_spec_matches_compiled_workflow_nodes(tmp_path):
    from agents.retail_workflow import RetailWorkflow

    store = RetailStore(tmp_path / "db.sqlite", _seed())
    workflow = RetailWorkflow(SimpleNamespace(store=store, agent=SimpleNamespace()), tmp_path / "cp.sqlite")

    async def compiled_nodes():
        await workflow.start()
        try:
            return set(workflow._graph.get_graph().nodes)
        finally:
            await workflow.close()

    nodes = asyncio.run(compiled_nodes())
    assert "select_role" not in nodes
    for mode in ("single", "multi"):
        assert set(web_console.graph_spec(mode)["nodes"]) <= nodes


def test_text_confirmation_routes_through_billing_and_executes(tmp_path):
    store = RetailStore(tmp_path / "retail.sqlite", _seed(), language="en")
    order_id = "#W4689314"
    order = store.business_snapshot()["orders"][order_id]
    args = {"order_id": order_id, "item_ids": [order["items"][0]["item_id"]],
            "payment_method_id": order["payment_history"][0]["payment_method_id"]}
    calls = []

    async def prepare_route(req):
        calls.append("route")
        if req.turn == 2:
            assert req.retail_pending[0]["confirmation_approved"] is True
        return RoutingDecision(primary_agent=AgentType.BILLING)

    async def execute_role(req, role, *, allow_missing_fallback):
        calls.append(role.value)
        assert store.find_user_by_email(req.user_id, req.conv_id, EMAIL)["success"]
        result = store.write_action(req.user_id, req.conv_id, "return_delivered_order_items", args, req.message)
        return AgentResponse(role, result.get("display_text", "Return request submitted."), result["success"])

    async def judge(**kwargs):
        pending = store.active_pending("client", "conversation")
        decision = {"op_id": pending[0]["op_id"], "approved": True, "reason": "Explicit confirmation"}
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps({"decisions": [decision]}))])

    orchestrator = SimpleNamespace(prepare_route=prepare_route, execute_role=execute_role,
                                   should_fallback=lambda *_: False, finish_single=lambda _, __, response, ___: response)
    agent = SimpleNamespace(orchestrator=orchestrator, begin_turn=lambda _: 0,
                            finish_turn=lambda _, response, __: response)
    service = RetailService(store, agent, workflow_mode="langgraph",
                            confirmation_client=SimpleNamespace(messages=SimpleNamespace(create=judge)))

    async def run():
        try:
            first = await service.handle_turn("I want to return the first item.", "client", "conversation")
            assert first.workflow["next"] == ["wait_user"]
            return await service.handle_turn("Yes, please proceed.", "client", "conversation")
        finally:
            await service.workflow.close()

    result = asyncio.run(run())
    assert result.success
    assert result.workflow["node_path"] == [
        "wait_user", "resume_input", "prepare_state", "route_agent", "billing", "handoff_role",
        "compose_roles", "update_result",
    ]
    assert calls == ["route", "billing", "route", "billing"]
    assert store.business_snapshot()["orders"][order_id]["status"] == "return requested"
    assert not store.active_pending("client", "conversation")


def _seed():
    from evaluation.harness import config as cfg

    return cfg.SEED_PATH


class _Inner:
    """脚本模型：先调用查找用户工具，再给出文本回复。"""

    def __init__(self):
        self.calls = 0
        self.messages = self

    async def create(self, **_kwargs):
        self.calls += 1
        usage = SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=0,
                                cache_creation_input_tokens=0)
        if self.calls == 1:
            content = [SimpleNamespace(type="tool_use", id="tu1", name="find_user_id_by_email",
                                       input={"email": EMAIL})]
            return SimpleNamespace(content=content, usage=usage, stop_reason="tool_use")
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="Found your account.")],
                               usage=usage, stop_reason="end_turn")


class _Agent:
    agent_type = AgentType.RETAIL
    language = "en"
    max_tool_rounds = 3
    _model = "fake"
    profile = SimpleNamespace(max_tokens=256, temperature=0)

    def __init__(self, store, client):
        self.store, self._client = store, client

    @staticmethod
    def _knowledge_hit_count(_name, _value):
        return 0

    async def handle(self, req):
        tool = AgentToolSpec("find_user_id_by_email", "find user", {
            "type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]},
            lambda r, a: self.store.find_user_by_email(r.user_id, r.conv_id, a["email"]))
        out = await run_tool_loop(self, req, [{"role": "user", "content": req.message}],
                                  {tool.name: tool}, [], system="policy", stop_check=lambda r, e: False)
        return AgentResponse(agent_type=AgentType.RETAIL, content=out.content, success=True, latency_ms=0,
                             tools_used=out.tools_used, tool_traces=out.tool_traces)


def test_turn_streams_nodes_model_tool_and_db_change(tmp_path, monkeypatch):
    monkeypatch.setenv("ORDERWEAVE_WEB_RECORD", "true")
    async def factory(folder, mode, language):
        ledger = RetailLedger(path=folder / "ledger.sqlite", budget_cny=1.0, input_price_cny_per_mtok=2.0,
                              output_price_cny_per_mtok=8.0, run_id="test", model="fake")
        store = RetailStore(folder / "retail.sqlite", _seed(), language=language)
        agent = _Agent(store, BudgetedClient(_Inner(), ledger, "agent"))
        service = RetailService(store, agent, workflow_mode="langgraph", language=language,
                                checkpoint_path=folder / "cp.sqlite")

        async def close():
            await service.workflow.close()

        return SimpleNamespace(service=service, ledger=ledger, close=close)

    manager = web_console.SessionManager(tmp_path / "sessions", runtime_factory=factory)
    with TestClient(web_console.create_app(manager)) as client:
        created = client.post("/api/web/sessions", json={"mode": "single", "language": "en"}).json()
        assert created["snapshot"]["bound_user"] is None
        with client.stream("POST", f"/api/web/sessions/{created['id']}/turns",
                           json={"message": f"My email is {EMAIL}"}) as response:
            events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
        kinds = [(e["type"], e.get("kind"), e.get("name")) for e in events]
        assert kinds[0][0] == "turn_start" and kinds[-1][0] == "turn_end"
        assert ("start", "node", "prepare_state") in kinds and ("end", "node", "update_result") in kinds
        assert ("start", "model", "agent") in kinds and ("point", "tool", "find_user_id_by_email") in kinds
        seqs = [e["seq"] for e in events]
        assert seqs == sorted(seqs)
        db = next(e for e in events if e["type"] == "db")
        assert db["trigger"]["tool"] == "find_user_id_by_email"
        assert db["snapshot"]["bound_user"] == "sofia_li_9219"
        assert "#W4689314" in db["snapshot"]["business"]["orders"]
        assert events[-1]["response"] == "Found your account."
        assert events[-1]["cost_cny"] > 0
        # 回放文件与实时事件一致，可离线重放。
        replay = client.get(f"/api/web/replays/recorded/{created['id']}").text.splitlines()
        assert json.loads(replay[0])["type"] == "session" and len(replay) == len(events) + 1
        assert client.get(f"/api/web/sessions/{created['id']}/snapshots").json()["turns"] == [0, 1]


def test_button_confirmation_executes_only_selected_action_and_resumes(tmp_path, monkeypatch):
    monkeypatch.delenv("ORDERWEAVE_WEB_RECORD", raising=False)
    order_id = "#W4689314"
    prepared_ids = []

    async def factory(folder, mode, language):
        store = RetailStore(folder / "retail.sqlite", _seed(), language=language)

        async def prepare(req):
            assert not prepared_ids, "button confirmations must bypass the agent"
            assert store.find_user_by_email(req.user_id, req.conv_id, EMAIL)["success"]
            order = store.business_snapshot()["orders"][order_id]
            args = {"order_id": order_id, "item_ids": [order["items"][0]["item_id"]],
                    "payment_method_id": order["payment_history"][0]["payment_method_id"]}
            refund = store.write_action(req.user_id, req.conv_id, "return_delivered_order_items", args, req.message)
            address = store.write_action(req.user_id, req.conv_id, "modify_user_address", {
                "user_id": order["user_id"], "address1": "9 New Rd", "address2": "Apt 2",
                "city": "Boston", "state": "MA", "country": "USA", "zip": "02108",
            }, req.message)
            actions = [refund, address]
            assert all(action["success"] for action in actions), actions
            prepared_ids.extend(action["op_id"] for action in actions)
            reply = "\n\n".join(a["display_text"] for a in actions)
            support = update_support_record(
                None, SupportAnalysis(scope_state="active", return_flow_action="start"),
                req.message, req.turn, reply, [], store.active_pending(req.user_id, req.conv_id),
            )
            store.save_support_state(req.user_id, req.conv_id, support)
            return AgentResponse(AgentType.RETAIL, reply, True)

        service = RetailService(store, SimpleNamespace(handle=prepare), workflow_mode="langgraph",
                                checkpoint_path=folder / "cp.sqlite", support_enabled=True)
        ledger = SimpleNamespace(summary=lambda: {"spent_cny": 0.0})
        return SimpleNamespace(service=service, ledger=ledger, close=service.workflow.close)

    def events(response):
        assert response.status_code == 200, response.text
        return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]

    manager = web_console.SessionManager(tmp_path / "sessions", runtime_factory=factory)
    with TestClient(web_console.create_app(manager)) as client:
        session_id = client.post("/api/web/sessions", json={"mode": "single", "language": "en"}).json()["id"]
        base = f"/api/web/sessions/{session_id}"
        first = events(client.post(f"{base}/turns", json={"message": "Prepare a return and an address change."}))
        assert first[-1]["workflow"]["next"] == ["wait_user"]
        refund_id, address_id = prepared_ids
        ambiguous = events(client.post(f"{base}/turns", json={"message": "Yes, please proceed."}))
        assert ambiguous[-1]["workflow"]["node_path"] == [
            "wait_user", "resume_input", "prepare_state", "route_agent", "update_result",
        ]
        assert ambiguous[-1]["workflow"]["next"] == ["wait_user"]
        assert client.post(f"{base}/confirmations", json={"op_id": refund_id, "args": {}}).status_code == 422

        other_id = client.post("/api/web/sessions", json={"mode": "single", "language": "en"}).json()["id"]
        foreign = events(client.post(f"/api/web/sessions/{other_id}/confirmations", json={"op_id": refund_id}))
        assert not foreign[-1]["success"]

        request = {"op_id": refund_id, "client_request_id": "confirm-refund"}
        clicked = events(client.post(f"{base}/confirmations", json=request))
        assert events(client.post(f"{base}/confirmations", json=request)) == clicked
        assert client.post(f"{base}/confirmations", json={**request, "op_id": address_id}).status_code == 409
        assert client.post(f"{base}/turns", json={
            "message": "hello", "client_request_id": request["client_request_id"],
        }).status_code == 409
        assert clicked[0]["confirmation_op_id"] == refund_id
        assert clicked[-1]["success"] and clicked[-1]["workflow"]["resumed"]
        assert clicked[-1]["workflow"]["node_path"] == [
            "wait_user", "resume_input", "prepare_state", "route_agent", "confirm_action", "update_result",
        ]
        assert not any(e.get("kind") == "model" for e in clicked)
        duplicate = events(client.post(f"{base}/confirmations", json={"op_id": refund_id}))
        assert not duplicate[-1]["success"]

        session = manager.get(session_id)
        store = session.runtime.service.store
        assert store.business_snapshot()["orders"][order_id]["status"] == "return requested"
        assert [action["op_id"] for action in store.active_pending(session.client_id, session.conv_id)] == [address_id]
        written = [e for e in store.list_events(session.client_id, session.conv_id) if e["event_type"] == "return_requested"]
        assert [e["op_id"] for e in written] == [refund_id]
        decision = store.confirmation_decision(session.client_id, session.conv_id, 3, refund_id)
        assert decision["approved"] == 1 and decision["source"] == "structured_confirmation"
        support = store.load_support_state(session.client_id, session.conv_id)
        assert support["return_flow"]["status"] == "submitted"
        withdrawn = events(client.post(f"{base}/turns", json={"message": "撤回这笔待确认操作"}))
        assert withdrawn[-1]["success"]
        assert withdrawn[-1]["workflow"]["node_path"][-3:] == ["route_agent", "cancel_return", "update_result"]
        assert not store.active_pending(session.client_id, session.conv_id)
        assert not session.log_path.exists()
        assert client.get(f"/api/web/replays/recorded/{session_id}").status_code == 404
        assert all(item["source"] == "builtin" for item in client.get("/api/web/replays").json()["items"])
    assert not session.folder.exists()
