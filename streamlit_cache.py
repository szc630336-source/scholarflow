from __future__ import annotations

import time
from typing import Any

import streamlit as st

from database.chunk_repository import count_document_chunks
from database.embedding_repository import count_chunk_embeddings
from database.paper_repository import count_papers
from database.rag_eval_repository import get_eval_summary
from database.streamlit_agent_repository import get_agent_persistence_summary
from rag_agent_tools import list_pdf_documents_tool


# 某些项目版本中高层函数的名称可能是get_rag_eval_summary。
try:
    from rag_evaluation_service import get_rag_eval_summary
except ImportError:  # pragma: no cover - 兼容旧项目结构
    get_rag_eval_summary = get_eval_summary


def cache_bucket(ttl_seconds: int) -> int:
    """用时间桶实现可配置TTL，同时限制缓存条目数量。"""

    clean_ttl = max(1, int(ttl_seconds))
    return int(time.time() // clean_ttl)


@st.cache_data(show_spinner=False, max_entries=32)
def cached_pdf_statuses(_bucket: int) -> dict[str, Any]:
    return dict(list_pdf_documents_tool(limit=50))


@st.cache_data(show_spinner=False, max_entries=32)
def cached_rag_summary(_bucket: int) -> dict[str, Any]:
    return dict(get_rag_eval_summary())


@st.cache_data(show_spinner=False, max_entries=32)
def cached_agent_summary(_bucket: int) -> dict[str, Any]:
    return dict(get_agent_persistence_summary())


@st.cache_data(show_spinner=False, max_entries=32)
def cached_home_counts(_bucket: int) -> dict[str, int | None]:
    def safe_count(function: Any) -> int | None:
        try:
            return int(function())
        except Exception:
            return None

    return {
        "paper_count": safe_count(count_papers),
        "chunk_count": safe_count(count_document_chunks),
        "embedding_count": safe_count(count_chunk_embeddings),
    }


def clear_scholarflow_caches() -> None:
    cached_pdf_statuses.clear()
    cached_rag_summary.clear()
    cached_agent_summary.clear()
    cached_home_counts.clear()