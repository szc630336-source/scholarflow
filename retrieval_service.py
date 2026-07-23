from __future__ import annotations

import math
from typing import Any

from database.chunk_repository import (
    keyword_search_chunks,
)
from database.embedding_repository import (
    list_chunks_with_embeddings,
)
from embedding_client import (
    create_embedding_model,
    get_embedding_settings,
)
from embedding_service import (
    embed_query,
)


def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
) -> float:
    """计算两个向量的余弦相似度。"""

    if len(vector_a) != len(vector_b):
        raise ValueError(
            "两个向量的维度不一致。"
        )

    dot_product = sum(
        value_a * value_b
        for value_a, value_b
        in zip(
            vector_a,
            vector_b,
            strict=True,
        )
    )

    norm_a = math.sqrt(
        sum(
            value * value
            for value in vector_a
        )
    )

    norm_b = math.sqrt(
        sum(
            value * value
            for value in vector_b
        )
    )

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (
        norm_a * norm_b
    )


def semantic_search_chunks(
    query: str,
    document_id: int | None = None,
    limit: int = 5,
    minimum_score: float | None = None,
) -> list[dict[str, Any]]:
    """使用向量余弦相似度检索PDF文本块。"""

    query = query.strip()

    if not query:
        raise ValueError(
            "检索问题不能为空。"
        )

    if limit < 1 or limit > 50:
        raise ValueError(
            "检索数量必须在1到50之间。"
        )

    if (
        minimum_score is not None
        and (
            minimum_score < -1
            or minimum_score > 1
        )
    ):
        raise ValueError(
            "minimum_score必须在-1到1之间。"
        )

    settings = get_embedding_settings()

    encoder = create_embedding_model(
        settings
    )

    query_embedding = embed_query(
        query=query,
        settings=settings,
        encoder=encoder,
    )

    chunks = list_chunks_with_embeddings(
        embedding_model=(
            settings.model
        ),
        document_id=document_id,
    )

    if not chunks:
        raise ValueError(
            "当前没有可用于语义检索的向量。"
            "请先运行向量生成程序。"
        )

    results: list[
        dict[str, Any]
    ] = []

    for chunk in chunks:
        chunk_embedding = chunk[
            "embedding"
        ]

        if len(chunk_embedding) != len(
            query_embedding
        ):
            continue

        score = cosine_similarity(
            query_embedding,
            chunk_embedding,
        )

        if (
            minimum_score is not None
            and score < minimum_score
        ):
            continue

        results.append(
            {
                "chunk_id": (
                    chunk["chunk_id"]
                ),
                "document_id": (
                    chunk["document_id"]
                ),
                "document_title": (
                    chunk[
                        "document_title"
                    ]
                ),
                "original_filename": (
                    chunk[
                        "original_filename"
                    ]
                ),
                "chunk_index": (
                    chunk["chunk_index"]
                ),
                "section_title": (
                    chunk[
                        "section_title"
                    ]
                ),
                "start_page": (
                    chunk["start_page"]
                ),
                "end_page": (
                    chunk["end_page"]
                ),
                "page_numbers": (
                    chunk["page_numbers"]
                ),
                "content": (
                    chunk["content"]
                ),
                "semantic_score": (
                    score
                ),
                "embedding_model": (
                    settings.model
                ),
                "retrieval_method": (
                    "cosine_semantic"
                ),
            }
        )

    results.sort(
        key=lambda result: (
            result["semantic_score"],
            -result["chunk_id"],
        ),
        reverse=True,
    )

    return results[:limit]


def hybrid_search_chunks(
    query: str,
    document_id: int | None = None,
    limit: int = 5,
    candidate_limit: int = 20,
    keyword_weight: float = 1.0,
    semantic_weight: float = 1.0,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """
    使用RRF融合关键词检索和语义检索。

    每种检索先产生独立排序，
    再依据排名位置进行融合。
    """

    if limit < 1 or limit > 50:
        raise ValueError(
            "limit必须在1到50之间。"
        )

    if candidate_limit < limit:
        raise ValueError(
            "candidate_limit不能小于limit。"
        )

    if candidate_limit > 100:
        raise ValueError(
            "candidate_limit不能超过100。"
        )

    if keyword_weight < 0:
        raise ValueError(
            "keyword_weight不能小于0。"
        )

    if semantic_weight < 0:
        raise ValueError(
            "semantic_weight不能小于0。"
        )

    if (
        keyword_weight == 0
        and semantic_weight == 0
    ):
        raise ValueError(
            "两种检索权重不能同时为0。"
        )

    if rrf_k < 1:
        raise ValueError(
            "rrf_k必须大于0。"
        )

    keyword_results = (
        keyword_search_chunks(
            query=query,
            document_id=document_id,
            limit=candidate_limit,
        )
    )

    semantic_results = (
        semantic_search_chunks(
            query=query,
            document_id=document_id,
            limit=candidate_limit,
        )
    )

    merged: dict[
        int,
        dict[str, Any],
    ] = {}

    for rank, result in enumerate(
        keyword_results,
        start=1,
    ):
        chunk_id = int(
            result["chunk_id"]
        )

        entry = merged.setdefault(
            chunk_id,
            {
                **result,
                "hybrid_score": 0.0,
                "keyword_rank_position": None,
                "semantic_rank_position": None,
                "semantic_score": None,
                "keyword_rank_value": None,
            },
        )

        entry["keyword_rank_position"] = (
            rank
        )

        entry["keyword_rank_value"] = (
            result.get(
                "keyword_rank"
            )
        )

        entry["hybrid_score"] += (
            keyword_weight
            / (rrf_k + rank)
        )

    for rank, result in enumerate(
        semantic_results,
        start=1,
    ):
        chunk_id = int(
            result["chunk_id"]
        )

        entry = merged.setdefault(
            chunk_id,
            {
                **result,
                "hybrid_score": 0.0,
                "keyword_rank_position": None,
                "semantic_rank_position": None,
                "semantic_score": None,
                "keyword_rank_value": None,
            },
        )

        # 同一个文本块在关键词结果中已存在时，
        # 保留原始正文和定位信息，
        # 补充语义检索字段。
        entry["semantic_rank_position"] = (
            rank
        )

        entry["semantic_score"] = (
            result["semantic_score"]
        )

        entry["hybrid_score"] += (
            semantic_weight
            / (rrf_k + rank)
        )

    ranked_results = list(
        merged.values()
    )

    ranked_results.sort(
        key=lambda result: (
            result["hybrid_score"],
            result.get(
                "semantic_score"
            )
            if result.get(
                "semantic_score"
            )
            is not None
            else -1.0,
        ),
        reverse=True,
    )

    final_results = (
        ranked_results[:limit]
    )

    for result in final_results:
        result["retrieval_method"] = (
            "hybrid_rrf"
        )

    return final_results