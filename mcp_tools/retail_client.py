"""本地零售 MCP 客户端。

主程序在同一个事件循环内启动一个工具子进程，初始化后核对工具白名单，
再把 tools/call 包装成 AgentToolSpec。业务失败按原对象返回；超时、进程
退出或结果格式不符抛出传输／协议错误，仅重试白名单只读工具的瞬时故障，不改走本地直调。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sqlite3
from core import pg_storage
import sys
from collections import Counter
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, Optional, TextIO

import anyio
import mcp.types as types
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.exceptions import McpError

from agents.tools import AgentToolSpec
from agents.retail_tools import RETAIL_READ_ONLY_TOOLS
from mcp_tools.tool_manager import CircuitBreaker, CircuitState
from mcp_tools.retail_protocol import build_context_meta

logger = logging.getLogger(__name__)

PROTOCOL_ERROR_TIMEOUT = 408


class RetailMCPError(RuntimeError):
    """零售 MCP 客户端错误的基类。"""


class RetailMCPTransportError(RetailMCPError):
    """进程、管道或超时导致的调用失败。"""


class RetailMCPProtocolError(RetailMCPError):
    """工具发现或结果合同不符合约定。"""

    def __init__(self, message: str, code: Optional[int] = None):
        super().__init__(message)
        self.code = code


class RetailMCPUnavailable(RetailMCPError):
    """本次未发送，或只读工具已耗尽重试。"""


class RetailMCPClient:
    """一个运行时复用一个工具子进程和一个 MCP 会话。"""

    def __init__(
        self,
        *,
        db_path: str | Path,
        seed_path: str | Path,
        language: str,
        expected_specs: Dict[str, AgentToolSpec],
        project_root: str | Path,
        python_executable: Optional[str] = None,
        startup_timeout: float = 30.0,
        call_timeout: float = 30.0,
        stderr_log_path: Optional[str | Path] = None,
        request_index_path: Optional[str | Path] = None,
    ):
        self.db_path = Path(db_path).expanduser().resolve()
        self.seed_path = Path(seed_path).expanduser().resolve()
        self.request_index_path = Path(request_index_path).expanduser().resolve() if request_index_path else None
        self.language = str(language or "zh").lower()
        self.expected_specs = dict(expected_specs)
        self.project_root = Path(project_root).expanduser().resolve()
        self.python_executable = python_executable or sys.executable
        self.startup_timeout = max(1.0, float(startup_timeout))
        self.call_timeout = max(1.0, float(call_timeout))
        self.stderr_log_path = (
            Path(stderr_log_path).expanduser().resolve()
            if stderr_log_path is not None
            else None
        )
        self.call_count = 0
        self.protocol_version = ""
        self.server_name = ""
        self.server_version = ""

        self._session: Optional[ClientSession] = None
        self._session_cm: Any = None
        self._stdio_cm: Any = None
        self._stderr_handle: Optional[TextIO] = None
        self._tools: Dict[str, AgentToolSpec] = {}
        self._started = False
        self._closed = False
        self._ready = asyncio.Event()
        self._reconnect = asyncio.Event()
        self._stop = asyncio.Event()
        self._owner: Optional[asyncio.Task] = None
        self._startup: Optional[asyncio.Future] = None
        self._breakers = {name: CircuitBreaker() for name in expected_specs}
        self._counts = Counter()

    def stats(self):
        return {"connected": self._ready.is_set(), "calls": self.call_count,
                "retries": self._counts["retries"], "reconnects": self._counts["reconnects"],
                "fallbacks": self._counts["fallbacks"], "unknown": self._counts["unknown"],
                "tools": {name: {"state": b.state.value, "failures": b.fail_count}
                          for name, b in self._breakers.items()}}

    def _server_env(self) -> Dict[str, str]:
        """只传运行所需配置，不继承模型密钥或其他服务地址。"""
        return {
            **({"OW_STORAGE": "postgres", "OW_PG_DSN": pg_storage.dsn()} if pg_storage.enabled() else {}),
            "RETAIL_DB_PATH": str(self.db_path),
            "RETAIL_SEED_PATH": str(self.seed_path),
            "RETAIL_LANGUAGE": self.language,
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            **({"RETAIL_REQUEST_INDEX_PATH": str(self.request_index_path)} if self.request_index_path else {}),
        }

    async def start(self) -> None:
        """启动子进程并完成初始化与工具发现；失败时清理已开资源。"""
        if self._closed:
            raise RetailMCPTransportError("MCP 客户端已关闭，不能重新启动")
        if self._owner is None:
            self._startup = asyncio.get_running_loop().create_future()
            self._owner = asyncio.create_task(self._supervise(), name="retail-mcp-owner")
        await asyncio.shield(self._startup)

    async def _supervise(self):
        # AnyIO 的 stdio 和 session 作用域必须由同一个任务创建与退出。
        delay = 1
        while not self._closed:
            self._reconnect.clear()
            try:
                await self._connect()
                if self._closed:
                    return
                self._ready.set()
                if not self._startup.done():
                    self._startup.set_result(None)
                else:
                    self._counts["reconnects"] += 1
                delay = 1
                await self._reconnect.wait()
            except Exception as exc:
                if not self._startup.done():
                    self._startup.set_exception(exc)
                    return
                logger.warning("MCP 重连失败: %s", type(exc).__name__)
            finally:
                self._ready.clear()
                errors = await self._close_transport()
                if errors:
                    logger.warning("MCP 资源回收异常: %s", errors)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=delay)
            except asyncio.TimeoutError:
                delay = min(30, delay * 2)

    async def _connect(self):
        params = StdioServerParameters(
            command=self.python_executable,
            args=["-m", "mcp_tools.retail_server"],
            env=self._server_env(),
            cwd=str(self.project_root),
            encoding="utf-8",
        )
        # 会话上下文内部持有 anyio 任务组，不能用外层取消作用域包裹其
        # 进入过程；初始化与发现的超时由 ClientSession 的读取超时负责。
        try:
            if self.stderr_log_path is not None:
                self.stderr_log_path.parent.mkdir(
                    parents=True, exist_ok=True
                )
                self._stderr_handle = self.stderr_log_path.open(
                    "a", encoding="utf-8"
                )
            self._stdio_cm = stdio_client(
                params, errlog=self._stderr_handle or sys.stderr
            )
            read_stream, write_stream = await self._stdio_cm.__aenter__()
            self._session_cm = ClientSession(
                read_stream,
                write_stream,
                read_timeout_seconds=timedelta(seconds=self.startup_timeout),
            )
            self._session = await self._session_cm.__aenter__()
            initialized = await self._session.initialize()
            listed = await self._session.list_tools()
            self._tools = self._verify_tools(listed)
        except TimeoutError as ex:
            raise RetailMCPTransportError("MCP 工具服务启动超时") from ex
        except McpError as ex:
            code = getattr(ex.error, "code", None)
            if code == PROTOCOL_ERROR_TIMEOUT:
                raise RetailMCPTransportError(
                    "MCP 工具服务启动超时"
                ) from ex
            raise RetailMCPProtocolError(
                f"MCP 工具服务初始化失败: {ex}", code=code
            ) from ex
        except RetailMCPError:
            raise
        except Exception as ex:
            raise RetailMCPTransportError(
                f"MCP 工具服务启动失败: {type(ex).__name__}: {ex}"
            ) from ex

        self.protocol_version = str(initialized.protocolVersion)
        self.server_name = str(initialized.serverInfo.name)
        self.server_version = str(initialized.serverInfo.version or "")
        self._started = True

    def _verify_tools(
        self, listed: types.ListToolsResult
    ) -> Dict[str, AgentToolSpec]:
        """核对固定白名单、描述与 Schema 后映射回 AgentToolSpec。"""
        found = {tool.name: tool for tool in listed.tools}
        expected_names = set(self.expected_specs)
        if set(found) != expected_names:
            raise RetailMCPProtocolError(
                "MCP 工具白名单不一致: "
                f"{sorted(found)} != {sorted(expected_names)}"
            )

        specs: Dict[str, AgentToolSpec] = {}
        for name, expected in self.expected_specs.items():
            tool = found[name]
            if (tool.description or "") != expected.description:
                raise RetailMCPProtocolError(
                    f"MCP 工具 {name} 的描述与本地定义不一致"
                )
            if tool.inputSchema != expected.input_schema:
                raise RetailMCPProtocolError(
                    f"MCP 工具 {name} 的 Schema 与本地定义不一致"
                )

            async def handler(
                req: Any,
                args: Dict[str, Any],
                _name: str = name,
            ) -> Dict[str, Any]:
                try:
                    return await self.call_tool(_name, req, args)
                except RetailMCPUnavailable as exc:
                    return self._fallback(_name, str(exc))
                except RetailMCPProtocolError as exc:
                    if _name in RETAIL_READ_ONLY_TOOLS and exc.code != types.INVALID_PARAMS:
                        return self._fallback(_name, "invalid_tool_result")
                    raise

            specs[name] = AgentToolSpec(
                name=name,
                description=expected.description,
                input_schema=expected.input_schema,
                handler=handler,
                retry_safe=expected.retry_safe and name in RETAIL_READ_ONLY_TOOLS,
            )
        return specs

    def tools(self) -> Dict[str, AgentToolSpec]:
        """返回经协议发现并核对的工具定义。"""
        return dict(self._tools)

    def _fallback(self, name, reason):
        self._counts["fallbacks"] += 1
        zh = self.language != "en"
        if name in ("search_user_requests", "search_orders"):
            hint = "暂时无法搜索，请提供订单号以便核实。" if zh else "Search unavailable. Ask for the order number."
        elif name in RETAIL_READ_ONLY_TOOLS:
            hint = "暂时无法核实，请稍后查询。" if zh else "Unable to verify. Please check again later."
        else:
            hint = "本次调用未发送，请先核实业务状态。" if zh else "Call not sent. Verify the current status first."
        return {"success": False, "error_code": reason, "error": hint}

    def _journal(self, key, status):
        # 独立事务必须在发送前提交。只保存参数指纹，不记录邮箱、地址等原文。
        with closing(pg_storage.connect(self.db_path, timeout=2)) as db, db:
            if status == "unknown":
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT 1 FROM mcp_write_attempts WHERE client_user_id=? AND conv_id=? "
                              "AND turn=? AND status='unknown'", key[:3]).fetchone():
                    return "unknown"
                inserted = db.execute(
                    "INSERT INTO mcp_write_attempts(client_user_id,conv_id,turn,request_id,tool,fingerprint,status) "
                    "VALUES(?,?,?,?,?,?,'unknown') ON CONFLICT DO NOTHING", key)
                return "new" if inserted.rowcount else "duplicate"
            updated = db.execute(
                "UPDATE mcp_write_attempts SET status=?, updated_at=CURRENT_TIMESTAMP "
                "WHERE client_user_id=? AND conv_id=? AND turn=? AND request_id=? AND tool=? "
                "AND fingerprint=? AND status='unknown'", (status, *key))
            if updated.rowcount != 1:
                raise RetailMCPError("MCP 写入回执状态异常")

    async def call_tool(self, name: str, req: Any, args: Dict[str, Any]) -> Dict[str, Any]:
        if not self._started or self._closed:
            raise RetailMCPUnavailable("not_connected")
        if name not in self._tools:
            raise RetailMCPProtocolError(f"工具不在 MCP 白名单: {name}")
        safe = self._tools[name].retry_safe
        breaker = self._breakers[name]
        attempts = 3 if safe else 1
        for attempt in range(attempts):
            if breaker.state == CircuitState.OPEN and not self._ready.is_set():
                raise RetailMCPUnavailable("circuit_open")
            if not self._ready.is_set():
                if not safe or self._closed:
                    raise RetailMCPUnavailable("not_connected")
                try:
                    await asyncio.wait_for(self._ready.wait(), timeout=self.startup_timeout)
                except asyncio.TimeoutError:
                    raise RetailMCPUnavailable("reconnect_timeout") from None
            if self._closed or not self._ready.is_set() or self._session is None:
                raise RetailMCPUnavailable("not_connected")
            if not breaker.allow():
                raise RetailMCPUnavailable("circuit_open")
            generation = breaker.generation
            session = self._session
            try:
                if attempt:
                    self._counts["retries"] += 1
                result = await self._send(session, name, req, args, safe)
            except RetailMCPTransportError:
                breaker.record_failure(generation)
                if self._session is session:
                    self._ready.clear()
                    self._reconnect.set()
                if not safe:
                    raise
            except RetailMCPProtocolError as exc:
                # 参数、权限拒绝不算服务故障。服务内部错误才允许只读重试。
                if exc.code == types.INVALID_PARAMS:
                    breaker.record_success(generation)
                    raise
                breaker.record_failure(generation)
                if not safe or exc.code != types.INTERNAL_ERROR:
                    raise
            except (Exception, asyncio.CancelledError):
                if breaker.state == CircuitState.HALF_OPEN:
                    breaker.record_failure(generation)
                raise
            else:
                breaker.record_success(generation)
                return result
            if attempt + 1 < attempts and breaker.state != CircuitState.OPEN:
                await asyncio.sleep(0.25 * 2 ** attempt)
            else:
                break
        raise RetailMCPUnavailable("read_unavailable")

    async def _send(self, session, name, req, args, safe):
        meta = build_context_meta(
            client_user_id=req.user_id,
            conv_id=req.conv_id,
            request_id=req.request_id,
            turn=req.turn,
            message=req.message,
            language=self.language,
            memory_scope=getattr(req, "retail_memory_scope", None) if name == "search_user_requests" else None,
        )
        request = types.ClientRequest(
            types.CallToolRequest(
                method="tools/call",
                params=types.CallToolRequestParams(
                    name=name,
                    arguments=args,
                    _meta=meta,
                ),
            )
        )
        if not safe:
            digest = hashlib.sha256(json.dumps(args, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            key = (req.user_id, req.conv_id, req.turn, req.request_id, name, digest)
            try:
                marker = await asyncio.to_thread(self._journal, key, "unknown")
            except sqlite3.Error:
                raise RetailMCPUnavailable("journal_unavailable") from None
            if marker == "unknown":
                raise RetailMCPError("此前操作结果未核实，禁止重放")
            if marker == "duplicate":
                raise RetailMCPUnavailable("duplicate_operation")
            if self._closed or self._session is not session or not self._ready.is_set():
                await asyncio.to_thread(self._journal, key, "rejected")
                raise RetailMCPUnavailable("not_connected")
        try:
            payload = await self._exchange(session, request, name)
            if not safe:
                await asyncio.to_thread(self._journal, key, "success" if payload["success"] else "rejected")
            return payload
        except RetailMCPProtocolError as exc:
            if not safe and exc.code == types.INVALID_PARAMS:
                # 参数错误在服务端执行前被拒，不能留作未知写入。
                await asyncio.to_thread(self._journal, key, "rejected")
                return {"success": False, "error_code": "invalid_params", "error": str(exc)}
            if not safe:
                self._counts["unknown"] += 1
            raise
        except (Exception, asyncio.CancelledError):
            if not safe:
                self._counts["unknown"] += 1
            raise

    async def _exchange(self, session, request, name):
        self.call_count += 1
        try:
            result = await session.send_request(
                request,
                types.CallToolResult,
                request_read_timeout_seconds=timedelta(
                    seconds=self.call_timeout
                ),
            )
        except McpError as ex:
            code = getattr(ex.error, "code", None)
            if code in (PROTOCOL_ERROR_TIMEOUT, types.CONNECTION_CLOSED):
                raise RetailMCPTransportError(
                    f"工具调用超时或断开: {name}"
                ) from ex
            raise RetailMCPProtocolError(
                f"工具协议错误: {ex}", code=code
            ) from ex
        except (
            anyio.ClosedResourceError,
            anyio.BrokenResourceError,
            anyio.EndOfStream,
        ) as ex:
            raise RetailMCPTransportError(
                f"工具连接已失效: {type(ex).__name__}"
            ) from ex
        except RetailMCPError:
            raise
        except Exception as ex:
            raise RetailMCPTransportError(
                f"工具调用失败: {type(ex).__name__}: {ex}"
            ) from ex

        return self._validate_result(name, result)

    @staticmethod
    def _validate_result(
        name: str, result: types.CallToolResult
    ) -> Dict[str, Any]:
        """结构化结果、JSON 文本与 isError 必须互相一致。"""
        payload = result.structuredContent
        if not isinstance(payload, dict) or not isinstance(payload.get("success"), bool):
            raise RetailMCPProtocolError(
                f"工具 {name} 缺少结构化结果"
            )
        texts = [
            block.text
            for block in result.content
            if isinstance(block, types.TextContent)
        ]
        if len(texts) != 1:
            raise RetailMCPProtocolError(
                f"工具 {name} 的 JSON 文本数量不符"
            )
        try:
            parsed = json.loads(texts[0])
        except json.JSONDecodeError as ex:
            raise RetailMCPProtocolError(
                f"工具 {name} 的 JSON 文本无法解析"
            ) from ex
        if parsed != payload:
            raise RetailMCPProtocolError(
                f"工具 {name} 的结构化结果与 JSON 文本不一致"
            )
        business_failure = payload.get("success") is False
        if bool(result.isError) != business_failure:
            raise RetailMCPProtocolError(
                f"工具 {name} 的 isError 与业务结果不一致"
            )
        return payload

    async def _close_transport(self) -> list[str]:
        errors: list[str] = []
        if self._session_cm is not None:
            session_cm = self._session_cm
            self._session_cm = None
            self._session = None
            try:
                await session_cm.__aexit__(None, None, None)
            except Exception as ex:
                errors.append(f"关闭 MCP 会话失败: {type(ex).__name__}: {ex}")
        if self._stdio_cm is not None:
            stdio_cm = self._stdio_cm
            self._stdio_cm = None
            try:
                await stdio_cm.__aexit__(None, None, None)
            except Exception as ex:
                errors.append(f"关闭 MCP 子进程失败: {type(ex).__name__}: {ex}")
        if self._stderr_handle is not None:
            handle = self._stderr_handle
            self._stderr_handle = None
            try:
                handle.close()
            except Exception as ex:
                errors.append(f"关闭 MCP 日志失败: {type(ex).__name__}: {ex}")
        return errors

    async def close(self) -> None:
        """关闭会话与子进程；重复调用无副作用。"""
        if self._closed:
            return
        self._closed = True
        self._started = False
        self._stop.set()
        self._reconnect.set()
        if self._startup is not None and not self._startup.done():
            self._startup.cancel()
        if self._owner is not None:
            await asyncio.shield(self._owner)
        self._tools = {}
