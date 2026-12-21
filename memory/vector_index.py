"""派生记忆向量索引。

索引不是事实源：条目或情景以业务库中的行存在，向量只用于召回。
SQLite 把向量存为 JSON 并在 Python 内做精确余弦计算；PostgreSQL 使用
pgvector 做同一语义的精确扫描。向量表可以按模型/维度重建。
"""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
import math
from typing import Any, Iterable, List, Optional, Sequence

from core import pg_storage


def _unit(vector: Sequence[float], dimension: int) -> List[float]:
    values = [float(value) for value in vector]
    if len(values) != dimension:
        raise ValueError(f"向量维度不符: {len(values)} != {dimension}")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("向量包含非有限值")
    norm = math.sqrt(math.fsum(value * value for value in values))
    if norm <= 0:
        raise ValueError("向量范数为零")
    return [value / norm for value in values]


def _vector_literal(vector: Sequence[float]) -> str:
    return "[" + ",".join(f"{value:.9g}" for value in vector) + "]"


class MemoryVectorIndex:
    """按模型标签隔离的派生向量索引。"""

    def __init__(self, db_path: Any, *, tag: str, dimension: int):
        self.db_path = db_path
        self.tag = str(tag or "none")
        self.dimension = int(dimension)
        if self.dimension <= 0:
            raise ValueError("向量维度必须为正数")
        digest = hashlib.sha256(f"{self.tag}:{self.dimension}".encode()).hexdigest()[:16]
        # PostgreSQL 的 vector(dim) 列类型必须固定，按模型标签建表；
        # SQLite 则共用一张表，用 tag 列区分。
        self._table = f"memory_vec_{digest}"

    def ensure_schema(self, connection: Any) -> None:
        if pg_storage.enabled():
            connection.execute(
                f"CREATE TABLE IF NOT EXISTS {self._table} ("
                "ref_type TEXT NOT NULL, ref_id TEXT NOT NULL, owner TEXT NOT NULL, "
                f"embedding vector({self.dimension}) NOT NULL, "
                "PRIMARY KEY (ref_type, ref_id))"
            )
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{self._table}_owner "
                f"ON {self._table}(owner, ref_type)"
            )
        else:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS memory_vector ("
                "ref_type TEXT NOT NULL, ref_id TEXT NOT NULL, owner TEXT NOT NULL, "
                "tag TEXT NOT NULL, dim INTEGER NOT NULL, embedding TEXT NOT NULL, "
                "PRIMARY KEY (ref_type, ref_id))"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_vector_owner "
                "ON memory_vector(owner, tag, ref_type)"
            )

    def upsert(
        self,
        connection: Any,
        *,
        ref_type: str,
        ref_id: str,
        owner: str,
        vector: Sequence[float],
    ) -> None:
        values = _unit(vector, self.dimension)
        if pg_storage.enabled():
            connection.execute(
                f"INSERT INTO {self._table} (ref_type, ref_id, owner, embedding) "
                "VALUES (?, ?, ?, ?::vector) "
                "ON CONFLICT (ref_type, ref_id) DO UPDATE SET "
                "owner=excluded.owner, embedding=excluded.embedding",
                (ref_type, ref_id, owner, _vector_literal(values)),
            )
        else:
            connection.execute(
                "INSERT INTO memory_vector (ref_type, ref_id, owner, tag, dim, embedding) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (ref_type, ref_id) DO UPDATE SET "
                "owner=excluded.owner, tag=excluded.tag, dim=excluded.dim, "
                "embedding=excluded.embedding",
                (
                    ref_type,
                    ref_id,
                    owner,
                    self.tag,
                    self.dimension,
                    json.dumps(values, separators=(",", ":")),
                ),
            )

    def delete(self, connection: Any, ref_type: str, ref_id: str) -> None:
        if pg_storage.enabled():
            connection.execute(
                f"DELETE FROM {self._table} WHERE ref_type=? AND ref_id=?",
                (ref_type, ref_id),
            )
        else:
            connection.execute(
                "DELETE FROM memory_vector WHERE ref_type=? AND ref_id=?",
                (ref_type, ref_id),
            )

    def clear(self, owner: Optional[str] = None) -> None:
        """清空当前模型的派生向量；随后可只从业务表重建。"""
        with closing(pg_storage.connect(self.db_path, timeout=30.0)) as connection:
            if pg_storage.enabled():
                sql = f"DELETE FROM {self._table}"
                params: tuple[Any, ...] = ()
                if owner is not None:
                    sql += " WHERE owner=?"
                    params = (owner,)
                connection.execute(sql, params)
            else:
                sql = "DELETE FROM memory_vector WHERE tag=? AND dim=?"
                params = [self.tag, self.dimension]
                if owner is not None:
                    sql += " AND owner=?"
                    params.append(owner)
                connection.execute(sql, tuple(params))

    def search(
        self,
        owner: str,
        query: Sequence[float],
        *,
        ref_types: Iterable[str] = ("item", "episode"),
        limit: int = 100,
    ) -> List[dict[str, Any]]:
        """返回当前模型下的余弦相似度；调用方负责再与活动候选取交集。"""
        query_values = _unit(query, self.dimension)
        types = [str(value) for value in ref_types]
        if not types or limit <= 0:
            return []
        placeholders = ",".join("?" for _ in types)
        try:
            with closing(pg_storage.connect(self.db_path, timeout=30.0)) as connection:
                if pg_storage.enabled():
                    literal = _vector_literal(query_values)
                    rows = connection.execute(
                        f"SELECT ref_id, ref_type, 1 - (embedding <=> ?::vector) AS score "
                        f"FROM {self._table} "
                        f"WHERE owner=? AND ref_type IN ({placeholders}) "
                        "ORDER BY embedding <=> ?::vector LIMIT ?",
                        (literal, owner, *types, literal, int(limit)),
                    ).fetchall()
                    return [
                        {"ref_id": row[0], "ref_type": row[1], "score": float(row[2])}
                        for row in rows
                    ]
                rows = connection.execute(
                    "SELECT ref_type, ref_id, embedding FROM memory_vector "
                    f"WHERE owner=? AND tag=? AND ref_type IN ({placeholders})",
                    (owner, self.tag, *types),
                ).fetchall()
        except Exception:
            return []
        scored = []
        for row in rows:
            try:
                stored = json.loads(row[2])
                if len(stored) != self.dimension:
                    continue
                score = math.fsum(a * b for a, b in zip(query_values, stored))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            scored.append({"ref_id": row[1], "ref_type": row[0], "score": float(score)})
        scored.sort(key=lambda item: (-item["score"], item["ref_type"], item["ref_id"]))
        return scored[: int(limit)]
