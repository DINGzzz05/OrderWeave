"""长期记忆使用的向量编码适配器。

复用项目已有的 Qwen 本地推理进程或 MiniLM ONNX 模型，但把查询与文档接口、
模型标签和维度统一成长期记忆索引需要的形状。向量失败时由调用方降级为词法
检索，不阻断会话。
"""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import threading
from typing import Any, Callable, List, Optional, Sequence

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_EMBEDDING_CACHE = _PROJECT_ROOT / "data" / "chroma_cache"
QWEN_DIMENSION = 1024
MINILM_DIMENSION = 384


def _unit(vector: Sequence[Any], dimension: int) -> List[float]:
    values = [float(value) for value in vector]
    if len(values) != dimension:
        raise ValueError(f"向量维度不符: {len(values)} != {dimension}")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("向量包含非有限值")
    norm = math.sqrt(math.fsum(value * value for value in values))
    if norm <= 0:
        raise ValueError("向量范数为零")
    return [value / norm for value in values]


class MemoryEncoder:
    """线程安全的文档/查询编码器；可声明是否拥有底层推理进程。"""

    def __init__(
        self,
        encode: Callable[[List[str]], Any],
        *,
        tag: str,
        dimension: int,
        query_encode: Optional[Callable[[str], Any]] = None,
        close: Optional[Callable[[], None]] = None,
        owned: bool = True,
    ):
        self.tag = str(tag)
        self.dimension = int(dimension)
        self._encode = encode
        self._query_encode = query_encode
        self._close = close
        self._owned = bool(owned)
        self._lock = threading.Lock()

    def encode_documents(self, texts: Sequence[str]) -> List[List[float]]:
        values = [str(text or "") for text in texts]
        if not values:
            return []
        with self._lock:
            raw = self._encode(values)
        vectors = list(raw)
        if len(vectors) != len(values):
            raise ValueError("向量数量与文本数量不符")
        return [_unit(vector, self.dimension) for vector in vectors]

    def encode_query(self, text: str) -> List[float]:
        value = str(text or "").strip()
        if not value:
            raise ValueError("查询不能为空")
        with self._lock:
            if self._query_encode is not None:
                raw = self._query_encode(value)
                return _unit(list(raw), self.dimension)
            raw = self._encode([value])
        vectors = list(raw)
        if len(vectors) != 1:
            raise ValueError("查询向量数量不符")
        return _unit(vectors[0], self.dimension)

    def close(self) -> None:
        if not self._owned or self._close is None:
            return
        with self._lock:
            if not self._owned:
                return
            try:
                self._close()
            finally:
                self._owned = False


def _qwen(shared: Any = None) -> Optional[MemoryEncoder]:
    from mcp_tools.qwen_embedding import (
        IDENTITY,
        MODEL_FILES,
        ROOT,
        QwenEmbeddingFunction,
    )

    if shared is not None:
        function = shared
        owned = False
    else:
        model_path = ROOT / "data" / "models" / "qwen3-embedding-0.6b"
        missing = [
            name
            for name in MODEL_FILES
            if not (model_path / name).is_file()
        ]
        if missing:
            logger.warning(
                "Qwen 记忆向量模型文件不完整，跳过向量索引: %s",
                ", ".join(sorted(missing)),
            )
            return None
        function = QwenEmbeddingFunction()
        owned = True
    return MemoryEncoder(
        lambda texts: function(texts),
        tag="qwen3-embedding-0.6b-" + IDENTITY[:12],
        dimension=QWEN_DIMENSION,
        query_encode=lambda query: function.encode_query(query),
        close=getattr(function, "close", None),
        owned=owned,
    )


def _minilm() -> Optional[MemoryEncoder]:
    try:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
    except Exception as ex:  # pragma: no cover - 依赖缺失时降级
        logger.warning("MiniLM 不可用，长期记忆只使用词法检索: %s", ex)
        return None

    cache = (
        Path(os.getenv("CHROMA_EMBEDDING_CACHE") or str(_DEFAULT_EMBEDDING_CACHE))
        .expanduser()
        .resolve()
        / "onnx_models"
        / ONNXMiniLM_L6_V2.MODEL_NAME
    )
    required = ("config.json", "model.onnx", "tokenizer.json")
    if not all((cache / "onnx" / name).is_file() for name in required):
        logger.warning("MiniLM 模型缓存不存在，长期记忆只使用词法检索: %s", cache)
        return None

    class _CachedMiniLM(ONNXMiniLM_L6_V2):
        DOWNLOAD_PATH = cache

    function = _CachedMiniLM()
    return MemoryEncoder(
        lambda texts: function(texts),
        tag="all-MiniLM-L6-v2-384",
        dimension=MINILM_DIMENSION,
        close=getattr(function, "close", None),
        owned=True,
    )


def build_memory_encoder(
    model: str,
    *,
    shared: Any = None,
) -> Optional[MemoryEncoder]:
    """按 qwen / minilm / none 构造编码器；未知值抛错，缺失依赖返回 None。"""
    name = str(model or "").strip().lower()
    if name in {"", "none", "off"}:
        return None
    if name == "qwen":
        try:
            return _qwen(shared if shared is not None else None)
        except Exception as ex:
            logger.warning("Qwen 记忆编码器不可用，长期记忆只使用词法检索: %s", ex)
            return None
    if name == "minilm":
        try:
            return _minilm()
        except Exception as ex:
            logger.warning("MiniLM 记忆编码器不可用，长期记忆只使用词法检索: %s", ex)
            return None
    raise ValueError("长期记忆向量模型只能是 qwen、minilm 或 none: " + name)
