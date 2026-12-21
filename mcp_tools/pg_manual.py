"""Immutable manual revisions with per-document cosine HNSW and bounded Redis cache."""
import hashlib
import json
import os
from functools import lru_cache

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
from pgvector.psycopg import register_vector
import numpy as np
import redis

from core.pg_storage import dsn


@lru_cache(maxsize=1)
def cache():
    return redis.Redis.from_url(os.environ["REDIS_URL"], socket_connect_timeout=.5, socket_timeout=.5)


def embedding(encoder, text, tag):
    key = "orderweave:embedding:" + hashlib.sha256((tag + "\0" + text).encode()).hexdigest()
    try:
        data = cache().get(key)
        if data:
            vec = np.frombuffer(data, dtype="<f4")
            if len(vec) == getattr(encoder, "dimension", 384) and np.isfinite(vec).all():
                return vec
    except (redis.RedisError, ValueError, KeyError):
        pass
    vec = np.asarray(encoder([text])[0], dtype="<f4")
    try:
        cache().setex(key, 3600, vec.tobytes())
    except (redis.RedisError, ValueError, KeyError):
        pass
    return vec


def revision(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]


def parents(rows):
    table = "parents_v2_" + revision(rows)
    with psycopg.connect(dsn(), options="-c search_path=manual_rag,public") as db:
        db.execute("select pg_advisory_xact_lock(hashtextextended(%s,0))", (table,))
        if not db.execute("SELECT to_regclass(%s)", (table,)).fetchone()[0]:
            from mcp_tools.manual_pipeline import parent_records
            db.execute(f"CREATE TABLE {table}(id text PRIMARY KEY,parent int,pos int,body jsonb NOT NULL)")
            with db.cursor().copy(f"COPY {table} FROM STDIN") as cp:
                for key, parent, pos, row in parent_records(rows):
                    cp.write_row((key, parent, pos, Jsonb(row)))
            db.execute(f"CREATE INDEX ON {table}(parent,pos)")
        if db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] != len(rows):
            raise ValueError("Incomplete parent index")
    return table


def siblings(table, ids):
    from psycopg import sql
    with psycopg.connect(dsn(), options="-c search_path=manual_rag,public") as db:
        result = db.execute(sql.SQL("""
          WITH wanted AS (SELECT parent,min(array_position(%s::text[],id)) AS priority
                          FROM {t} WHERE id=ANY(%s) GROUP BY parent)
          SELECT body FROM {t} JOIN wanted USING(parent) ORDER BY priority,pos
        """).format(t=sql.Identifier(table)), (ids,ids)).fetchall()
    return [row[0] for row in result]


class ManualIndex:
    def __init__(self, rows, encoder, build=False):
        self.tag = getattr(encoder, "index_tag", "minilm")
        self.dim = int(getattr(encoder, "dimension", 384))
        self.name = "manual_" + hashlib.sha256((self.tag+revision(rows)).encode()).hexdigest()[:28]
        self.encoder = encoder
        self.rows = {r["evidence_id"]: r for r in rows}
        if len(self.rows) != len(rows):
            raise ValueError("Duplicate manual id")
        if build:
            self.build(rows)
        if self.count() != len(rows):
            raise ValueError("Incomplete pgvector index")

    def count(self):
        with psycopg.connect(dsn(), options="-c search_path=manual_rag,public") as db:
            return db.execute(f"SELECT count(*) FROM {self.name}").fetchone()[0]

    def encode(self):
        if self.encoder is None:
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
            self.encoder = ONNXMiniLM_L6_V2()
        return self.encoder

    def build(self, rows):
        with psycopg.connect(dsn(), options="-c search_path=manual_rag,public") as db:
            db.execute("select pg_advisory_xact_lock(hashtextextended(%s,0))", (self.name,))
            if db.execute("SELECT to_regclass(%s)", (self.name,)).fetchone()[0]:
                return
            register_vector(db)
            # HNSW index construction otherwise requests a large shared-memory segment,
            # which can exceed Docker's default 64 MB /dev/shm on local installations.
            db.execute("SET LOCAL max_parallel_maintenance_workers = 0")
            db.execute(f"CREATE TABLE {self.name}(id text PRIMARY KEY,doc_id text NOT NULL, embedding vector({self.dim}) NOT NULL)")
            with db.cursor().copy(f"COPY {self.name} FROM STDIN") as cp:
                for i in range(0,len(rows),128):
                    batch = rows[i:i+128]
                    vecs = self.encode()([f"{r['title']}\n{r['content']}" for r in batch])
                    for r, vec in zip(batch, vecs, strict=True):
                        cp.write_row((r["evidence_id"], r["doc_id"], np.asarray(vec,dtype=np.float32)))
            for doc in sorted({r["doc_id"] for r in rows}):
                db.execute(sql.SQL("CREATE INDEX ON {} USING hnsw (embedding vector_cosine_ops) WHERE doc_id={}").format(
                    sql.Identifier(self.name), sql.Literal(doc)))
            db.execute(f"ANALYZE {self.name}")

    def search(self, query, doc, k):
        vec = embedding(self.encode(), query, self.tag)
        with psycopg.connect(dsn(), options="-c search_path=manual_rag,public", prepare_threshold=None) as db:
            register_vector(db)
            db.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(min(1000,max(80,k))),))
            where = "WHERE doc_id=%s" if doc else ""
            params = (vec,doc,k) if doc else (vec,k)
            data = db.execute(f"SELECT id,embedding <=> %s AS distance FROM {self.name} {where} ORDER BY distance LIMIT %s",
                              params).fetchall()
        return [dict(self.rows[key], score=1-distance, dense_score=1-distance, retrieval_mode="dense")
                for key,distance in data]
