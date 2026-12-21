import asyncio
import json
import os
import uuid
from types import SimpleNamespace

import pytest

from agents.retail_agent import AgentType, RetailService, RetailTurnResult
from api import main
from core.turn_coordination import RedisConversationLocks, TurnConflict, TurnUnavailable, turn_digest
from mcp_tools import retail_store


@pytest.fixture
def make_store(tmp_path):
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({
        "users": {f"u{i}": {"user_id": f"u{i}"} for i in range(500)},
        "orders": {f"o{i}": {"order_id": f"o{i}", "user_id": "u0"} for i in range(1000)},
        "products": {f"p{i}": {"product_id": f"p{i}"} for i in range(50)},
    }), encoding="utf-8")

    def open_store():
        return retail_store.RetailStore(tmp_path / "retail.db", seed, expected_seed_sha256="")

    return open_store


def test_retail_chat_replays_completed_turn_through_new_service(make_store, monkeypatch):
    first = RetailService(make_store(), SimpleNamespace())
    second = RetailService(make_store(), SimpleNamespace())
    calls = []

    async def run(message, user, conv):
        calls.append(message)
        turn = first.store.begin_turn(user, conv)
        return RetailTurnResult("reply", True, AgentType.RETAIL, turn, 0, request_id="trace-id")

    async def scenario():
        monkeypatch.setattr(first, "_handle_turn_locked", run)
        monkeypatch.setattr(second, "_handle_turn_locked", run)
        monkeypatch.setattr(main, "_retail_runtime", SimpleNamespace(service=first))
        request = main.ChatRequest(message="hello", user_id="u", client_request_id="r")
        original = await main.chat(request)
        monkeypatch.setattr(main, "_retail_runtime", SimpleNamespace(service=second))
        assert await main.chat(request) == original
        assert await main.chat(request.model_copy(update={"conv_id": original.conv_id})) == original
        assert second.store.current_turn("u", original.conv_id) == 1
        with pytest.raises(main.HTTPException) as exc:
            await main.chat(request.model_copy(update={"message": "another message"}))
        assert exc.value.status_code == 409
        assert calls == ["hello"]

    asyncio.run(scenario())


def test_retail_interrupted_turn_cannot_reexecute(make_store, monkeypatch):
    service = RetailService(make_store(), SimpleNamespace())
    calls = []

    async def interrupt(*args):
        calls.append(args)
        raise asyncio.CancelledError

    async def scenario():
        monkeypatch.setattr(service, "_handle_turn_locked", interrupt)
        with pytest.raises(asyncio.CancelledError):
            await service.handle_turn("hello", "u", "c", client_request_id="r")
        with pytest.raises(TurnConflict, match="没有完成回执"):
            await service.handle_turn("hello", "u", "c", client_request_id="r")
        assert len(calls) == 1

    asyncio.run(scenario())


@pytest.mark.skipif(not os.getenv("ORDERWEAVE_TEST_REDIS_URL"), reason="requires a test Redis instance")
def test_redis_lease_serializes_workers_and_commits_one_receipt():
    async def scenario():
        namespace = f"test:{uuid.uuid4()}"
        url = os.environ["ORDERWEAVE_TEST_REDIS_URL"]
        left = RedisConversationLocks(url, namespace, lease_seconds=0.45, wait_seconds=0.2)
        right = RedisConversationLocks(url, namespace, lease_seconds=0.45, wait_seconds=0.2)
        history = f"history:{namespace}"
        cleanup = [history]
        try:
            async with left.hold("u", "c") as lease:
                cleanup.extend((lease.key, f"{lease.key}:receipt:{turn_digest('id')}"))
                assert await lease.claim("id", "fingerprint") is None
                # Wait beyond the initial lease while a separate pool can still lock another conversation.
                await asyncio.sleep(0.6)
                async with right.hold("u", "other"):
                    with pytest.raises(TurnUnavailable):
                        async with right.hold("u", "c"):
                            pytest.fail("second worker acquired the same live lease")
                await lease.commit_chat(history, ["user", "assistant"], "id", "fingerprint", {"reply": "ok"})
            async with right.hold("u", "c") as lease:
                assert await lease.claim("id", "fingerprint") == {"reply": "ok"}
                with pytest.raises(TurnConflict):
                    await lease.claim("id", "different")
                assert await right._redis.lrange(history, 0, -1) == ["assistant", "user"]

            with pytest.raises(TurnUnavailable, match="已失效"):
                async with left.hold("u", "c") as lease:
                    await right._redis.set(lease.key, "replacement", px=5000)
                    await asyncio.sleep(3)
                    pytest.fail("the former owner was not cancelled")
            assert await right._redis.get(lease.key) == "replacement"
        finally:
            await left._redis.delete(*cleanup)
            await left.close()
            await right.close()

    asyncio.run(scenario())
