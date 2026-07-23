from __future__ import annotations

from typing import Any

from sentence_transformers import (
    SentenceTransformer,
)

from database.embedding_repository import (
    count_chunk_embeddings,
    list_chunks_for_embedding,
    save_chunk_embeddings,
)
from database.pdf_repository import (
    get_pdf_document,
)
from embedding_client import (
    EmbeddingSettings,
    create_embedding_model,
    get_embedding_settings,
)


def build_chunk_embedding_text(
    section_title: str | None,
    content: str,
) -> str:
    """
    构造E5文档文本。

    E5检索模型要求文档使用passage:前缀。
    """

    content = content.strip()

    if not content:
        raise ValueError(
            "文本块正文不能为空。"
        )

    if section_title:
        return (
            f"passage: Section: "
            f"{section_title}\n\n"
            f"{content}"
        )

    return (
        f"passage: {content}"
    )


def request_embeddings(
    encoder: SentenceTransformer,
    texts: list[str],
    batch_size: int,
    normalize_embeddings: bool = True,
) -> list[list[float]]:
    """使用本地模型批量生成向量。"""

    if not texts:
        return []

    vectors_array = encoder.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=(
            normalize_embeddings
        ),
        show_progress_bar=False,
    )

    vectors = [
        [
            float(value)
            for value in vector
        ]
        for vector in vectors_array
    ]

    if len(vectors) != len(texts):
        raise RuntimeError(
            "本地模型返回的向量数量"
            "与输入文本数量不一致。"
        )

    dimensions = {
        len(vector)
        for vector in vectors
    }

    if len(dimensions) != 1:
        raise RuntimeError(
            "本地模型返回的向量维度不一致。"
        )

    return vectors


def embed_query(
    query: str,
    settings: EmbeddingSettings | None = None,
    encoder: SentenceTransformer | None = None,
) -> list[float]:
    """
    为检索问题生成向量。

    E5检索模型要求问题使用query:前缀。
    """

    query = query.strip()

    if not query:
        raise ValueError(
            "查询文本不能为空。"
        )

    actual_settings = (
        settings
        or get_embedding_settings()
    )

    actual_encoder = (
        encoder
        or create_embedding_model(
            actual_settings
        )
    )

    vectors = request_embeddings(
        encoder=actual_encoder,
        texts=[
            f"query: {query}"
        ],
        batch_size=(
            actual_settings.batch_size
        ),
        normalize_embeddings=(
            actual_settings
            .normalize_embeddings
        ),
    )

    return vectors[0]


def generate_document_embeddings(
    document_id: int,
    force: bool = False,
) -> dict[str, Any]:
    """为一份PDF的全部文本块生成本地向量。"""

    if document_id < 1:
        raise ValueError(
            "document_id必须大于0。"
        )

    document = get_pdf_document(
        document_id
    )

    if document is None:
        raise ValueError(
            f"没有找到文档ID为"
            f"{document_id}的PDF。"
        )

    settings = get_embedding_settings()

    encoder = create_embedding_model(
        settings
    )

    chunks = list_chunks_for_embedding(
        embedding_model=settings.model,
        document_id=document_id,
        force=force,
        limit=100000,
    )

    before_count = count_chunk_embeddings(
        embedding_model=settings.model,
        document_id=document_id,
    )

    if not chunks:
        return {
            "document_id": document_id,
            "document_title": (
                document.get("title")
            ),
            "embedding_model": (
                settings.model
            ),
            "processed_count": 0,
            "saved_count": 0,
            "embedding_dimensions": None,
            "existing_embedding_count": (
                before_count
            ),
            "final_embedding_count": (
                before_count
            ),
            "force": force,
            "message": (
                "该文档的文本块已经全部具有"
                "当前模型生成的向量。"
            ),
        }

    batch_size = settings.batch_size

    saved_count = 0
    embedding_dimensions: int | None = None

    total_batches = (
        len(chunks)
        + batch_size
        - 1
    ) // batch_size

    for batch_start in range(
        0,
        len(chunks),
        batch_size,
    ):
        batch_chunks = chunks[
            batch_start:
            batch_start + batch_size
        ]

        batch_number = (
            batch_start
            // batch_size
            + 1
        )

        print(
            f"\n正在生成第"
            f"{batch_number}/{total_batches}"
            f"批本地向量……"
        )

        texts = [
            build_chunk_embedding_text(
                section_title=(
                    chunk[
                        "section_title"
                    ]
                ),
                content=chunk["content"],
            )
            for chunk in batch_chunks
        ]

        vectors = request_embeddings(
            encoder=encoder,
            texts=texts,
            batch_size=batch_size,
            normalize_embeddings=(
                settings
                .normalize_embeddings
            ),
        )

        current_dimensions = len(
            vectors[0]
        )

        if embedding_dimensions is None:
            embedding_dimensions = (
                current_dimensions
            )

        elif (
            current_dimensions
            != embedding_dimensions
        ):
            raise RuntimeError(
                "不同批次返回了不同维度的向量。"
            )

        records = [
            (
                chunk["id"],
                vector,
            )
            for chunk, vector in zip(
                batch_chunks,
                vectors,
                strict=True,
            )
        ]

        saved_count += save_chunk_embeddings(
            embedding_model=(
                settings.model
            ),
            records=records,
        )

        print(
            f"本批保存："
            f"{len(records)}个向量"
        )

    after_count = count_chunk_embeddings(
        embedding_model=settings.model,
        document_id=document_id,
    )

    return {
        "document_id": document_id,
        "document_title": (
            document.get("title")
        ),
        "embedding_model": (
            settings.model
        ),
        "batch_size": batch_size,
        "processed_count": len(
            chunks
        ),
        "saved_count": saved_count,
        "embedding_dimensions": (
            embedding_dimensions
        ),
        "existing_embedding_count": (
            before_count
        ),
        "final_embedding_count": (
            after_count
        ),
        "force": force,
        "message": (
            f"已在本地为{saved_count}个"
            "文本块生成并保存向量。"
        ),
    }