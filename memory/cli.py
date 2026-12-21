"""长期记忆的运维命令。

示例：
    python -m memory.cli stats --owner <owner>
    python -m memory.cli list --owner <owner>
    python -m memory.cli forget --owner <owner> --id M...
    python -m memory.cli requeue-failed
    python -m memory.cli reindex --owner <owner> --embedding qwen

owner 可以由浏览器/API 端已经计算好的作用域提供，也可以用
--memory-scope 与 --retail-user-id 让命令按 request_memory_owner 推导。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from memory.embeddings import build_memory_encoder
from memory.long_term import LongTermMemory
from mcp_tools.retail_store import request_memory_owner

DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "retail" / "retail.db"


def _owner(args: argparse.Namespace) -> Optional[str]:
    if getattr(args, "owner", None):
        return str(args.owner)
    scope = getattr(args, "memory_scope", None)
    user = getattr(args, "retail_user_id", None)
    if scope and user:
        return request_memory_owner(scope, user)
    return None


def _db_path(args: argparse.Namespace) -> Path:
    return Path(
        getattr(args, "db_path", None)
        or os.getenv("RETAIL_DB_PATH")
        or DEFAULT_DB
    )


def _service(args: argparse.Namespace, *, encoder: Any = None) -> LongTermMemory:
    return LongTermMemory(
        _db_path(args),
        encoder=encoder,
        worker_enabled=False,
        extraction_enabled=False,
    )


def _emit(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def _require_owner(args: argparse.Namespace) -> str:
    owner = _owner(args)
    if not owner:
        raise SystemExit("需要 --owner，或同时提供 --memory-scope 与 --retail-user-id")
    return owner


def _add_owner_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--owner", help="记忆作用域 owner（已由 request_memory_owner 计算）")
    parser.add_argument("--memory-scope", dest="memory_scope", help="浏览器/API 记忆作用域")
    parser.add_argument("--retail-user-id", dest="retail_user_id", help="绑定后的零售用户 ID")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="memory", description="OrderWeave 长期记忆运维")
    parser.add_argument(
        "--db-path",
        default=None,
        help="业务库路径（SQLite 文件或 PostgreSQL 映射路径）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    stats = sub.add_parser("stats", help="查看条目/情景/队列计数")
    _add_owner_arguments(stats)

    listing = sub.add_parser("list", help="列出活动记忆条目")
    _add_owner_arguments(listing)
    listing.add_argument("--limit", type=int, default=100)

    forget = sub.add_parser("forget", help="显式遗忘条目（并清除来源情景与证据）")
    _add_owner_arguments(forget)
    forget.add_argument("--id", dest="item_id", help="记忆条目 ID")
    forget.add_argument("--kind", help="限定 kind")
    forget.add_argument("--query", help="限定匹配文本")
    forget.add_argument("--actor", default="user")

    requeue = sub.add_parser("requeue-failed", help="把永久失败的抽取任务重新排队")
    _add_owner_arguments(requeue)

    reindex = sub.add_parser("reindex", help="按当前向量模型重建检索向量")
    _add_owner_arguments(reindex)
    reindex.add_argument(
        "--embedding",
        default=None,
        help="qwen / minilm / none；默认读取 RETAIL_MEMORY_EMBEDDING_MODEL",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    load_dotenv(Path.cwd() / ".env", override=False)
    args = build_parser().parse_args(argv)
    if args.command == "stats":
        service = _service(args)
        _emit(service.stats(_owner(args)))
        return 0

    if args.command == "list":
        owner = _require_owner(args)
        service = _service(args)
        _emit(
            {
                "owner": owner,
                "items": service.store.list_items(owner, status="active", limit=args.limit),
                "episodes": service.stats(owner).get("episodes", 0),
            }
        )
        return 0

    if args.command == "forget":
        owner = _require_owner(args)
        if not (args.item_id or args.kind or args.query):
            raise SystemExit("forget 至少需要 --id、--kind 或 --query 之一，避免误删全部记忆")
        service = _service(args)
        count = asyncio.run(
            service.forget(
                owner,
                item_id=args.item_id,
                kind=args.kind,
                query=args.query,
                actor=args.actor,
            )
        )
        _emit({"owner": owner, "retracted": count})
        return 0

    if args.command == "requeue-failed":
        service = _service(args)
        _emit({"requeued": service.store.requeue_failed(_owner(args))})
        return 0

    if args.command == "reindex":
        owner = _owner(args)
        model = (
            args.embedding
            or os.getenv("RETAIL_MEMORY_EMBEDDING_MODEL", "")
            or os.getenv("RETAIL_EMBEDDING_MODEL", "qwen")
        )
        encoder = build_memory_encoder(model)
        if encoder is None:
            raise SystemExit("未找到可用的向量模型；请设置 --embedding qwen|minilm")
        service = _service(args, encoder=encoder)

        async def run() -> None:
            try:
                _emit(await service.reindex(owner))
            finally:
                await service.close()

        asyncio.run(run())
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
