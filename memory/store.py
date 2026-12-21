"""长期记忆的持久化存储。

所有表都位于业务库（SQLite 文件或同一 PostgreSQL schema）中，查询不依赖
SQLite 专有 JSON 函数。语义条目只接受通过 quote 校验的用户陈述；情景片段
是对话的派生摘要，二者共享检索索引但有不同的生命周期与可信度。
"""
from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterator, List, Optional, Sequence
import uuid

from core import pg_storage
from memory.extraction import (
    KINDS,
    MAX_QUOTE,
    is_sensitive,
    normalize_key,
    validate_candidate,
    validate_quote,
)
from memory.vector_index import MemoryVectorIndex

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_outbox (
    client_user_id TEXT NOT NULL,
    conv_id TEXT NOT NULL,
    turn INTEGER NOT NULL,
    owner TEXT NOT NULL,
    message TEXT NOT NULL,
    reply TEXT NOT NULL,
    state TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    available_at TEXT NOT NULL,
    lease_until TEXT,
    lease_id TEXT,
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (client_user_id, conv_id, turn)
);
CREATE INDEX IF NOT EXISTS idx_memory_outbox_owner ON memory_outbox(owner, state);
CREATE INDEX IF NOT EXISTS idx_memory_outbox_due ON memory_outbox(state, available_at);
CREATE TABLE IF NOT EXISTS memory_episode (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    conv_id TEXT NOT NULL,
    turn INTEGER NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT,
    UNIQUE (owner, conv_id, turn)
);
CREATE INDEX IF NOT EXISTS idx_memory_episode_owner ON memory_episode(owner, created_at);
CREATE TABLE IF NOT EXISTS memory_item (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    kind TEXT NOT NULL,
    subject TEXT NOT NULL,
    value TEXT NOT NULL,
    status TEXT NOT NULL,
    source_type TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 1.0,
    sensitivity TEXT NOT NULL DEFAULT 'normal',
    valid_from TEXT,
    valid_until TEXT,
    last_used_at TEXT,
    use_count INTEGER NOT NULL DEFAULT 0,
    supersedes TEXT,
    superseded_by TEXT,
    source_conv_id TEXT,
    source_turn INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_item_owner_status ON memory_item(owner, status);
CREATE INDEX IF NOT EXISTS idx_memory_item_subject ON memory_item(owner, kind, subject);
CREATE INDEX IF NOT EXISTS idx_memory_item_source ON memory_item(owner, source_conv_id, source_turn);
CREATE TABLE IF NOT EXISTS memory_evidence (
    id TEXT PRIMARY KEY,
    item_id TEXT NOT NULL,
    owner TEXT NOT NULL,
    conv_id TEXT NOT NULL,
    turn INTEGER NOT NULL,
    quote TEXT NOT NULL,
    message_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_evidence_item ON memory_evidence(item_id);
CREATE INDEX IF NOT EXISTS idx_memory_evidence_owner ON memory_evidence(owner);
CREATE TABLE IF NOT EXISTS memory_event (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    item_id TEXT,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    detail_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_event_owner ON memory_event(owner, created_at);
CREATE INDEX IF NOT EXISTS idx_memory_event_item ON memory_event(item_id);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def item_embedding_text(kind: str, subject: str, value: str) -> str:
    return f"{kind}: {subject}\n{value}"


def episode_id(owner: str, conv_id: str, turn: int) -> str:
    digest = hashlib.sha256(
        f"{owner}\0{conv_id}\0{int(turn)}".encode("utf-8")
    ).hexdigest()[:20]
    return "E" + digest


def _event_id() -> str:
    return "X" + uuid.uuid4().hex[:20]


def _as_dict(row: Any) -> Dict[str, Any]:
    return dict(row)


class MemoryStore:
    def __init__(self, db_path: Any):
        self.db_path = Path(db_path)
        with closing(self._connect()) as connection:
            self._create_schema(connection)

    # ── 连接与 schema ─────────────────────────────────────────────────────

    def _connect(self) -> sqlite3.Connection:
        if pg_storage.enabled():
            return pg_storage.Connection(self.db_path)
        connection = sqlite3.connect(
            str(self.db_path), timeout=30.0, isolation_level=None
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.execute("COMMIT")
        except Exception:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()

    @staticmethod
    def _create_schema(connection: Any) -> None:
        connection.executescript(SCHEMA)

    # ── 写入队列 ─────────────────────────────────────────────────────────

    def enqueue_turn(
        self,
        connection: Any,
        *,
        owner: str,
        client_user_id: str,
        conv_id: str,
        turn: int,
        message: str,
        reply: str,
        now: Optional[str] = None,
    ) -> None:
        timestamp = now or now_iso()
        connection.execute(
            "INSERT INTO memory_outbox (client_user_id, conv_id, turn, owner, message, reply, "
            "state, attempts, available_at, lease_until, lease_id, last_error, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 'pending', 0, ?, NULL, NULL, NULL, ?, ?) "
            "ON CONFLICT (client_user_id, conv_id, turn) DO NOTHING",
            (
                str(client_user_id),
                str(conv_id),
                int(turn),
                str(owner),
                str(message or "")[:8000],
                str(reply or "")[:8000],
                timestamp,
                timestamp,
                timestamp,
            ),
        )

    def claim_outbox(
        self,
        *,
        now: Optional[str] = None,
        lease_seconds: int = 120,
        limit: int = 8,
        owner: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        timestamp = now or now_iso()
        lease_until = (
            datetime.now(timezone.utc) + timedelta(seconds=max(1, int(lease_seconds)))
        ).isoformat()
        with self._tx() as connection:
            sql = (
                "SELECT client_user_id, conv_id, turn, owner, message, reply, state, attempts, "
                "available_at, lease_until, lease_id, last_error, created_at, updated_at "
                "FROM memory_outbox "
                "WHERE state IN ('pending', 'processing') AND available_at <= ? "
                "AND (lease_until IS NULL OR lease_until <= ?) "
            )
            params: List[Any] = [timestamp, timestamp]
            if owner is not None:
                sql += "AND owner=? "
                params.append(owner)
            sql += "ORDER BY created_at, client_user_id, conv_id, turn LIMIT ?"
            params.append(max(1, int(limit)))
            rows = connection.execute(sql, tuple(params)).fetchall()
            claimed: List[Dict[str, Any]] = []
            for row in rows:
                data = _as_dict(row)
                lease_id = uuid.uuid4().hex
                updated = connection.execute(
                    "UPDATE memory_outbox SET state='processing', attempts=attempts+1, "
                    "lease_until=?, lease_id=?, updated_at=? "
                    "WHERE client_user_id=? AND conv_id=? AND turn=? "
                    "AND state IN ('pending', 'processing') AND available_at <= ? "
                    "AND (lease_until IS NULL OR lease_until <= ?)",
                    (
                        lease_until,
                        lease_id,
                        timestamp,
                        data["client_user_id"],
                        data["conv_id"],
                        data["turn"],
                        timestamp,
                        timestamp,
                    ),
                )
                if updated.rowcount != 1:
                    continue
                data["attempts"] = int(data["attempts"] or 0) + 1
                data["lease_id"] = lease_id
                data["lease_until"] = lease_until
                data["state"] = "processing"
                claimed.append(data)
            return claimed

    def finish_outbox(
        self,
        connection: Any,
        *,
        client_user_id: str,
        conv_id: str,
        turn: int,
        lease_id: str,
        state: str,
        last_error: Optional[str] = None,
        available_at: Optional[str] = None,
        now: Optional[str] = None,
    ) -> int:
        timestamp = now or now_iso()
        cursor = connection.execute(
            "UPDATE memory_outbox SET state=?, lease_until=NULL, lease_id=NULL, "
            "last_error=?, available_at=COALESCE(?, available_at), updated_at=? "
            "WHERE client_user_id=? AND conv_id=? AND turn=? "
            "AND state='processing' AND lease_id=?",
            (
                state,
                None if last_error is None else str(last_error)[:2000],
                available_at,
                timestamp,
                str(client_user_id),
                str(conv_id),
                int(turn),
                str(lease_id),
            ),
        )
        return int(cursor.rowcount or 0)

    def requeue_failed(self, owner: Optional[str] = None) -> int:
        timestamp = now_iso()
        with self._tx() as connection:
            sql = (
                "UPDATE memory_outbox SET state='pending', attempts=0, available_at=?, "
                "lease_until=NULL, lease_id=NULL, last_error=NULL, updated_at=? "
                "WHERE state='failed'"
            )
            params: List[Any] = [timestamp, timestamp]
            if owner is not None:
                sql += " AND owner=?"
                params.append(owner)
            cursor = connection.execute(sql, tuple(params))
            return int(cursor.rowcount or 0)

    # ── 读取候选 ─────────────────────────────────────────────────────────

    @staticmethod
    def _item_filter(include_sensitive: bool) -> str:
        return "" if include_sensitive else "AND sensitivity <> 'sensitive' "

    def active_items(
        self,
        owner: str,
        *,
        now: Optional[str] = None,
        connection: Any = None,
        include_sensitive: bool = False,
        limit: Optional[int] = 200,
    ) -> List[Dict[str, Any]]:
        timestamp = now or now_iso()
        sql = (
            "SELECT * FROM memory_item WHERE owner=? AND status='active' "
            "AND (valid_from IS NULL OR valid_from <= ?) "
            "AND (valid_until IS NULL OR valid_until > ?) "
            + self._item_filter(include_sensitive)
            + "ORDER BY updated_at DESC, id"
        )
        params: List[Any] = [owner, timestamp, timestamp]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        if connection is not None:
            return [_as_dict(row) for row in connection.execute(sql, tuple(params)).fetchall()]
        with closing(self._connect()) as local:
            return [_as_dict(row) for row in local.execute(sql, tuple(params)).fetchall()]

    def stable_profile_items(
        self,
        owner: str,
        *,
        now: Optional[str] = None,
        limit: int = 3,
    ) -> List[Dict[str, Any]]:
        timestamp = now or now_iso()
        sql = (
            "SELECT * FROM memory_item WHERE owner=? AND status='active' "
            "AND kind IN ('preference', 'entity') "
            "AND (valid_from IS NULL OR valid_from <= ?) "
            "AND (valid_until IS NULL OR valid_until > ?) "
            "AND sensitivity <> 'sensitive' "
            "ORDER BY updated_at DESC, id LIMIT ?"
        )
        with closing(self._connect()) as connection:
            return [
                _as_dict(row)
                for row in connection.execute(
                    sql, (owner, timestamp, timestamp, max(1, int(limit)))
                ).fetchall()
            ]

    def episodes(
        self,
        owner: str,
        *,
        current_conv: Optional[str] = None,
        now: Optional[str] = None,
        limit: int = 300,
    ) -> List[Dict[str, Any]]:
        timestamp = now or now_iso()
        sql = (
            "SELECT * FROM memory_episode WHERE owner=? "
            "AND (expires_at IS NULL OR expires_at > ?) "
        )
        params: List[Any] = [owner, timestamp]
        if current_conv is not None:
            sql += "AND conv_id <> ? "
            params.append(current_conv)
        sql += "ORDER BY created_at DESC, id LIMIT ?"
        params.append(max(1, int(limit)))
        with closing(self._connect()) as connection:
            return [
                _as_dict(row)
                for row in connection.execute(sql, tuple(params)).fetchall()
            ]

    # ── 情景、证据、事件 ─────────────────────────────────────────────────

    def upsert_episode(
        self,
        connection: Any,
        *,
        owner: str,
        conv_id: str,
        turn: int,
        content: str,
        created_at: str,
        expires_at: Optional[str],
    ) -> str:
        identifier = episode_id(owner, conv_id, turn)
        connection.execute(
            "INSERT INTO memory_episode (id, owner, conv_id, turn, content, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (id) DO UPDATE SET content=excluded.content, expires_at=excluded.expires_at",
            (identifier, owner, conv_id, int(turn), content, created_at, expires_at),
        )
        return identifier

    def add_evidence(
        self,
        connection: Any,
        *,
        item_id: str,
        owner: str,
        conv_id: str,
        turn: int,
        quote: str,
        message_hash: str,
        now: str,
    ) -> str:
        identifier = "V" + hashlib.sha256(
            f"{item_id}\0{conv_id}\0{int(turn)}\0{quote}".encode("utf-8")
        ).hexdigest()[:20]
        connection.execute(
            "INSERT INTO memory_evidence (id, item_id, owner, conv_id, turn, quote, message_hash, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (id) DO NOTHING",
            (
                identifier,
                item_id,
                owner,
                conv_id,
                int(turn),
                quote[:MAX_QUOTE],
                message_hash,
                now,
            ),
        )
        return identifier

    def log_event(
        self,
        connection: Any,
        *,
        owner: str,
        item_id: Optional[str],
        action: str,
        actor: str,
        detail: Dict[str, Any],
        now: str,
    ) -> None:
        connection.execute(
            "INSERT INTO memory_event (id, owner, item_id, action, actor, detail_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                _event_id(),
                owner,
                item_id,
                action,
                actor,
                json.dumps(detail, ensure_ascii=False, default=str)[:8000],
                now,
            ),
        )

    # ── 语义记忆增量 ─────────────────────────────────────────────────────

    def apply_ops(
        self,
        connection: Any,
        *,
        owner: str,
        ops: Dict[str, Any],
        message: str,
        message_hash: str,
        conv_id: str,
        turn: int,
        now: str,
        embeddings: Optional[Dict[str, Sequence[float]]] = None,
        vector_index: Optional[MemoryVectorIndex] = None,
        max_active: int = 80,
    ) -> Dict[str, Any]:
        """在既有事务中应用模型提出的增量并强制确定性不变量。"""
        embeddings = embeddings or {}
        active_rows = self.active_items(
            owner,
            now=now,
            connection=connection,
            include_sensitive=True,
            limit=None,
        )
        active = {row["id"]: row for row in active_rows}
        accepted: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []

        def reject(action: str, reason: str) -> None:
            rejected.append({"action": action, "reason": reason})

        def evidence(item_id: str, quote: str) -> None:
            self.add_evidence(
                connection,
                item_id=item_id,
                owner=owner,
                conv_id=conv_id,
                turn=turn,
                quote=quote,
                message_hash=message_hash,
                now=now,
            )

        def event(item_id: Optional[str], action: str, detail: Dict[str, Any], actor: str = "system") -> None:
            self.log_event(
                connection,
                owner=owner,
                item_id=item_id,
                action=action,
                actor=actor,
                detail=detail,
                now=now,
            )

        def retire(old: Dict[str, Any], status: str, new_id: Optional[str] = None) -> None:
            if status == "superseded":
                connection.execute(
                    "UPDATE memory_item SET status='superseded', superseded_by=?, updated_at=? "
                    "WHERE id=? AND owner=?",
                    (new_id, now, old["id"], owner),
                )
                event(old["id"], "superseded", {"by": new_id}, actor="system")
            else:
                connection.execute(
                    "UPDATE memory_item SET status=?, updated_at=? WHERE id=? AND owner=?",
                    (status, now, old["id"], owner),
                )
                event(old["id"], status, {}, actor="system")
            if vector_index is not None:
                vector_index.delete(connection, "item", old["id"])
            active.pop(old["id"], None)

        def create(
            kind: str,
            subject: str,
            value: str,
            quote: str,
            *,
            action: str,
            target_id: Optional[str] = None,
        ) -> str:
            normalized_subject = normalize_key(subject)
            normalized_value = normalize_key(value)
            # 同一事实再次被陈述时只追加证据，不制造重复条目。
            for current in list(active.values()):
                if (
                    current["kind"] == kind
                    and normalize_key(current["subject"]) == normalized_subject
                    and normalize_key(current["value"]) == normalized_value
                ):
                    evidence(current["id"], quote)
                    connection.execute(
                        "UPDATE memory_item SET updated_at=? WHERE id=? AND owner=?",
                        (now, current["id"], owner),
                    )
                    event(current["id"], "evidence_added", {"quote_turn": turn})
                    accepted.append({"action": action, "id": current["id"], "deduped": True})
                    return current["id"]

            # 一个 (owner, kind, subject) 只保留一个有效值；新陈述取代旧值。
            previous = [
                current
                for current in active.values()
                if current["kind"] == kind
                and normalize_key(current["subject"]) == normalized_subject
            ]
            if action == "supersede" and target_id not in active:
                raise KeyError("target is no longer active")
            supersedes = target_id or (previous[0]["id"] if previous else None)
            identifier = "M" + uuid.uuid4().hex[:20]
            for old in previous:
                retire(old, "superseded", identifier)
            connection.execute(
                "INSERT INTO memory_item (id, owner, kind, subject, value, status, source_type, "
                "confidence, sensitivity, valid_from, valid_until, last_used_at, use_count, "
                "supersedes, superseded_by, source_conv_id, source_turn, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, 'active', 'user_stated', 1.0, 'normal', ?, NULL, "
                "NULL, 0, ?, NULL, ?, ?, ?, ?)",
                (
                    identifier,
                    owner,
                    kind,
                    subject,
                    value,
                    now,
                    supersedes,
                    conv_id,
                    int(turn),
                    now,
                    now,
                ),
            )
            evidence(identifier, quote)
            event(
                identifier,
                "supersede" if supersedes else "add",
                {"kind": kind, "subject": subject, "supersedes": supersedes},
            )
            vector = embeddings.get(item_embedding_text(kind, subject, value))
            if vector_index is not None and vector is not None:
                vector_index.upsert(
                    connection,
                    ref_type="item",
                    ref_id=identifier,
                    owner=owner,
                    vector=vector,
                )
            active[identifier] = {
                "id": identifier,
                "owner": owner,
                "kind": kind,
                "subject": subject,
                "value": value,
                "status": "active",
                "last_used_at": None,
                "updated_at": now,
            }
            accepted.append({"action": action, "id": identifier, "supersedes": supersedes})
            return identifier

        operations: List[tuple[str, Any]] = []
        for name in ("add", "supersede", "retract"):
            raw = ops.get(name) or []
            if not isinstance(raw, list):
                reject(name, "not_a_list")
                continue
            operations.extend((name, item) for item in raw)
        for action, op in operations[:12]:
            if not isinstance(op, dict):
                reject(action, "malformed")
                continue
            quote = validate_quote(op.get("quote"), message)
            if not quote:
                reject(action, "quote_not_in_message")
                continue
            if is_sensitive(quote):
                reject(action, "sensitive_quote")
                continue
            if action == "retract":
                target = active.get(str(op.get("id") or ""))
                if target is None:
                    reject(action, "unknown_or_inactive_fact")
                    continue
                evidence(target["id"], quote)
                retire(target, "retracted")
                accepted.append({"action": "retract", "id": target["id"]})
                continue
            if action == "add":
                kind = str(op.get("kind") or "")
                if kind not in KINDS:
                    reject(action, "bad_kind")
                    continue
                candidate = validate_candidate(op.get("subject"), op.get("value"))
                if candidate is None:
                    reject(action, "bad_or_sensitive_value")
                    continue
                subject, value = candidate
                create(kind, subject, value, quote, action="add")
                continue
            if action == "supersede":
                target = active.get(str(op.get("id") or ""))
                if target is None:
                    reject(action, "unknown_or_inactive_fact")
                    continue
                candidate = validate_candidate(target["subject"], op.get("value"))
                if candidate is None:
                    reject(action, "bad_or_sensitive_value")
                    continue
                subject, value = candidate
                try:
                    create(
                        target["kind"],
                        subject,
                        value,
                        quote,
                        action="supersede",
                        target_id=target["id"],
                    )
                except KeyError:
                    reject(action, "unknown_or_inactive_fact")

        # 容量上限：只淘汰最久未更新的有效条目，不让 owner 的记忆无界增长。
        if max_active and len(active) > max_active:
            ordered = sorted(
                active.values(),
                key=lambda item: (item.get("updated_at") or "", item["id"]),
            )
            for old in ordered[: len(active) - max_active]:
                retire(old, "expired")
                accepted.append({"action": "expire", "id": old["id"]})

        for rejection in rejected:
            event(None, "reject", dict(rejection))
        return {"accepted": accepted, "rejected": rejected}

    # ── 维护与查询 ───────────────────────────────────────────────────────

    def prune_expired_episodes(
        self,
        *,
        now: Optional[str] = None,
        limit: int = 100,
        vector_index: Optional[MemoryVectorIndex] = None,
    ) -> int:
        timestamp = now or now_iso()
        with self._tx() as connection:
            rows = connection.execute(
                "SELECT id, owner FROM memory_episode "
                "WHERE expires_at IS NOT NULL AND expires_at <= ? LIMIT ?",
                (timestamp, max(1, int(limit))),
            ).fetchall()
            for row in rows:
                if vector_index is not None:
                    vector_index.delete(connection, "episode", row[0])
                connection.execute(
                    "DELETE FROM memory_episode WHERE id=? AND owner=?",
                    (row[0], row[1]),
                )
            return len(rows)

    def trim_episodes(
        self,
        connection: Any,
        *,
        owner: str,
        keep: int,
        vector_index: Optional[MemoryVectorIndex] = None,
    ) -> int:
        if keep <= 0:
            return 0
        rows = connection.execute(
            "SELECT id FROM memory_episode WHERE owner=? ORDER BY created_at DESC, id DESC",
            (owner,),
        ).fetchall()
        excess = rows[max(1, int(keep)) :]
        for row in excess:
            if vector_index is not None:
                vector_index.delete(connection, "episode", row[0])
            connection.execute(
                "DELETE FROM memory_episode WHERE id=? AND owner=?", (row[0], owner)
            )
        return len(excess)

    def delete_episodes_for_turns(
        self,
        connection: Any,
        *,
        owner: str,
        turns: Sequence[tuple[str, int]],
        vector_index: Optional[MemoryVectorIndex] = None,
    ) -> List[str]:
        deleted: List[str] = []
        for conv_id, turn in {(str(conv), int(turn)) for conv, turn in turns}:
            row = connection.execute(
                "SELECT id FROM memory_episode WHERE owner=? AND conv_id=? AND turn=?",
                (owner, conv_id, int(turn)),
            ).fetchone()
            if row is None:
                continue
            if vector_index is not None:
                vector_index.delete(connection, "episode", row[0])
            connection.execute(
                "DELETE FROM memory_episode WHERE id=? AND owner=?", (row[0], owner)
            )
            deleted.append(str(row[0]))
        return deleted

    def delete_vectors(self, ref_type: str, ref_id: str) -> None:
        """删除所有模型标签下的向量；用于用户显式遗忘。"""
        with closing(self._connect()) as connection:
            if pg_storage.enabled():
                tables = connection.execute(
                    "SELECT tablename FROM pg_tables WHERE schemaname=current_schema() "
                    "AND tablename LIKE 'memory_vec_%'"
                ).fetchall()
                for (table,) in tables:
                    connection.execute(
                        f"DELETE FROM {table} WHERE ref_type=? AND ref_id=?",
                        (ref_type, ref_id),
                    )
            else:
                connection.execute(
                    "DELETE FROM memory_vector WHERE ref_type=? AND ref_id=?",
                    (ref_type, ref_id),
                )

    def touch_items(self, owner: str, ids: Sequence[str], now: Optional[str] = None) -> None:
        identifiers = [str(item) for item in ids if item]
        if not identifiers:
            return
        timestamp = now or now_iso()
        placeholders = ",".join("?" for _ in identifiers)
        with self._tx() as connection:
            connection.execute(
                "UPDATE memory_item SET last_used_at=?, use_count=use_count+1 "
                f"WHERE owner=? AND id IN ({placeholders})",
                (timestamp, owner, *identifiers),
            )

    def list_items(
        self,
        owner: str,
        *,
        status: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM memory_item WHERE owner=?"
        params: List[Any] = [owner]
        if status:
            sql += " AND status=?"
            params.append(status)
        sql += " ORDER BY updated_at DESC, id LIMIT ?"
        params.append(max(1, int(limit)))
        with closing(self._connect()) as connection:
            return [
                _as_dict(row)
                for row in connection.execute(sql, tuple(params)).fetchall()
            ]

    def list_episodes(self, owner: str, *, limit: int = 50) -> List[Dict[str, Any]]:
        with closing(self._connect()) as connection:
            return [
                _as_dict(row)
                for row in connection.execute(
                    "SELECT * FROM memory_episode WHERE owner=? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (owner, max(1, int(limit))),
                ).fetchall()
            ]

    def indexable_rows(self, owner: Optional[str] = None) -> Dict[str, List[Dict[str, Any]]]:
        timestamp = now_iso()
        items_sql = (
            "SELECT * FROM memory_item WHERE status='active' "
            "AND sensitivity <> 'sensitive' "
            "AND (valid_until IS NULL OR valid_until > ?)"
        )
        episode_sql = (
            "SELECT * FROM memory_episode "
            "WHERE (expires_at IS NULL OR expires_at > ?)"
        )
        item_params: List[Any] = [timestamp]
        episode_params: List[Any] = [timestamp]
        if owner is not None:
            items_sql += " AND owner=?"
            episode_sql += " AND owner=?"
            item_params.append(owner)
            episode_params.append(owner)
        with closing(self._connect()) as connection:
            return {
                "items": [
                    _as_dict(row)
                    for row in connection.execute(items_sql, tuple(item_params)).fetchall()
                ],
                "episodes": [
                    _as_dict(row)
                    for row in connection.execute(
                        episode_sql, tuple(episode_params)
                    ).fetchall()
                ],
            }

    def stats(self, owner: Optional[str] = None) -> Dict[str, Any]:
        with closing(self._connect()) as connection:
            result: Dict[str, Any] = {"items": {}, "episodes": 0, "outbox": {}}
            item_sql = "SELECT status, COUNT(*) AS n FROM memory_item"
            episode_sql = "SELECT COUNT(*) FROM memory_episode"
            outbox_sql = "SELECT state, COUNT(*) AS n FROM memory_outbox"
            params: List[Any] = []
            if owner is not None:
                item_sql += " WHERE owner=?"
                episode_sql += " WHERE owner=?"
                outbox_sql += " WHERE owner=?"
                params = [owner]
            for row in connection.execute(item_sql + " GROUP BY status", tuple(params)).fetchall():
                result["items"][str(row[0])] = int(row[1])
            for row in connection.execute(episode_sql, tuple(params)).fetchall():
                result["episodes"] = int(row[0])
            for row in connection.execute(outbox_sql + " GROUP BY state", tuple(params)).fetchall():
                result["outbox"][str(row[0])] = int(row[1])
            return result
