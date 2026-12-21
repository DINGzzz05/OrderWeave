"""Redis conversation leases and whole-turn request receipts."""

import asyncio
import hashlib
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from redis.asyncio import Redis
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

_RENEW = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('PEXPIRE', KEYS[1], ARGV[2])
end
return 0
"""
_RELEASE = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""
_CLAIM = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] then return false end
local receipt = redis.call('GET', KEYS[2])
if receipt then return receipt end
redis.call('SET', KEYS[2], ARGV[2])
return ''
"""
_COMPLETE = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] then return 0 end
redis.call('LPUSH', KEYS[2], ARGV[2], ARGV[3])
redis.call('EXPIRE', KEYS[2], 86400)
if KEYS[3] then redis.call('SET', KEYS[3], ARGV[4]) end
return 1
"""


class TurnConflict(Exception):
    """The request ID belongs to another input or an interrupted execution."""


class TurnUnavailable(Exception):
    """The conversation lease could not be acquired or maintained."""


def turn_digest(*parts: str) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=True).encode()).hexdigest()


def conversation_id(user_id: str, conv_id: str | None, request_id: str | None) -> str:
    if conv_id:
        return conv_id
    if request_id:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, turn_digest("orderweave", user_id, request_id)))
    return str(uuid.uuid4())


def replay_receipt(fingerprint: str, saved_fingerprint: str, response):
    if fingerprint != saved_fingerprint:
        raise TurnConflict("client_request_id 已用于不同内容")
    if response is None:
        raise TurnConflict("该请求已开始但没有完成回执，请先核对业务状态")
    return response


class ConversationLease:
    def __init__(self, redis, key, token):
        self.redis = redis
        self.key = key
        self.token = token

    async def check(self):
        if await self.redis.get(self.key) != self.token:
            raise TurnUnavailable("会话锁已失效")

    async def claim(self, request_id, fingerprint):
        key = f"{self.key}:receipt:{turn_digest(request_id)}"
        saved = await self.redis.eval(_CLAIM, 2, self.key, key, self.token,
                                      json.dumps({"fingerprint": fingerprint}))
        if saved is None:
            raise TurnUnavailable("会话锁已失效")
        if saved:
            receipt = json.loads(saved)
            return replay_receipt(fingerprint, receipt["fingerprint"], receipt.get("response"))
        return None

    async def commit_chat(self, history_key, messages, request_id, fingerprint, response):
        keys = [self.key, history_key]
        args = [self.token, *messages]
        if request_id is not None:
            keys.append(f"{self.key}:receipt:{turn_digest(request_id)}")
            args.append(json.dumps({"fingerprint": fingerprint, "response": response}, ensure_ascii=True))
        if not await self.redis.eval(_COMPLETE, len(keys), *keys, *args):
            raise TurnUnavailable("会话锁已失效")


class RedisConversationLocks:
    def __init__(self, url: str, namespace: str, *, lease_seconds=60, wait_seconds=30):
        self._redis = Redis.from_url(url, decode_responses=True, socket_timeout=5,
                                    socket_connect_timeout=5)
        self._namespace = namespace
        self._lease_ms = int(lease_seconds * 1000)
        self._wait_seconds = wait_seconds

    @asynccontextmanager
    async def hold(self, user_id: str, conv_id: str):
        digest = turn_digest(self._namespace, user_id, conv_id)
        key = f"orderweave:turn:{{{digest}}}:lock"
        token = uuid.uuid4().hex
        deadline = time.monotonic() + self._wait_seconds
        try:
            while not await self._redis.set(key, token, nx=True, px=self._lease_ms):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TurnUnavailable("当前会话正在处理请求，请稍后重试")
                await asyncio.sleep(min(0.1, remaining))

            owner = asyncio.current_task()
            lost = False

            async def renew():
                nonlocal lost
                try:
                    while True:
                        await asyncio.sleep(self._lease_ms / 3000)
                        if not await self._redis.eval(_RENEW, 1, key, token, self._lease_ms):
                            break
                except RedisError:
                    logger.warning("Redis 会话锁续租失败")
                lost = True
                owner.cancel()

            renewal = asyncio.create_task(renew())
            try:
                yield ConversationLease(self._redis, key, token)
            except asyncio.CancelledError:
                if lost:
                    raise TurnUnavailable("会话锁已失效，本轮已中止") from None
                raise
            finally:
                renewal.cancel()
                await asyncio.gather(renewal, return_exceptions=True)
                try:
                    await self._redis.eval(_RELEASE, 1, key, token)
                except RedisError:
                    logger.warning("Redis 会话锁释放失败，将等待租约过期")
        except RedisError as ex:
            raise TurnUnavailable("会话协调服务暂不可用，请稍后重试") from ex

    async def close(self):
        await self._redis.aclose()
