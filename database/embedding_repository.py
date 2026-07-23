from __future__ import annotations

import json
from contextlib import closing
from typing import Any

from database.chunk_repository import (
    init_chunk_tables,
)
from database.connection import (
    get_connection,
)


def list_chunks_for_embedding(
    embedding_model: str,
    document_id: int | None = None,
    force: bool = False,
    limit: int = 10000,
) -> list[dict[str, Any]]:
    """
    查询需要生成向量的文本块。

    force=False时，只处理：
    1. 还没有向量的文本块；
    2. 向量模型发生变化的文本块。
    """

    init_chunk_tables()

    if limit < 1 or limit > 100000:
        raise ValueError(
            "查询数量必须在1到100000之间。"
        )

    sql = """
        SELECT
            id,
            document_id,
            chunk_index,
            section_title,
            start_page,
            end_page,
            content,
            content_hash,
            embedding_model,
            embedding_dimensions,
            embedding_json
        FROM document_chunks
        WHERE 1 = 1
    """

    parameters: list[Any] = []

    if document_id is not None:
        sql += """
            AND document_id = ?
        """

        parameters.append(
            document_id
        )

    if not force:
        sql += """
            AND (
                embedding_json IS NULL
                OR embedding_model IS NULL
                OR embedding_model <> ?
            )
        """

        parameters.append(
            embedding_model
        )

    sql += """
        ORDER BY document_id ASC, chunk_index ASC
        LIMIT ?;
    """

    parameters.append(
        limit
    )

    with closing(
        get_connection()
    ) as connection:
        rows = connection.execute(
            sql,
            parameters,
        ).fetchall()

    return [
        {
            "id": row["id"],
            "document_id": (
                row["document_id"]
            ),
            "chunk_index": (
                row["chunk_index"]
            ),
            "section_title": (
                row["section_title"]
            ),
            "start_page": (
                row["start_page"]
            ),
            "end_page": (
                row["end_page"]
            ),
            "content": row["content"],
            "content_hash": (
                row["content_hash"]
            ),
            "embedding_model": (
                row["embedding_model"]
            ),
            "embedding_dimensions": (
                row[
                    "embedding_dimensions"
                ]
            ),
            "has_embedding": (
                row["embedding_json"]
                is not None
            ),
        }
        for row in rows
    ]


def save_chunk_embeddings(
    embedding_model: str,
    records: list[
        tuple[int, list[float]]
    ],
) -> int:
    """
    批量保存文本块向量。

    records格式：
    [
        (chunk_id, embedding),
        ...
    ]
    """

    init_chunk_tables()

    if not records:
        return 0

    dimensions: set[int] = set()

    prepared_records: list[
        tuple[
            str,
            int,
            str,
            int,
        ]
    ] = []

    for chunk_id, embedding in records:
        if chunk_id < 1:
            raise ValueError(
                "chunk_id必须大于0。"
            )

        if not embedding:
            raise ValueError(
                f"文本块{chunk_id}的向量为空。"
            )

        numeric_embedding = [
            float(value)
            for value in embedding
        ]

        dimension = len(
            numeric_embedding
        )

        dimensions.add(
            dimension
        )

        embedding_json = json.dumps(
            numeric_embedding,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        prepared_records.append(
            (
                embedding_model,
                dimension,
                embedding_json,
                chunk_id,
            )
        )

    if len(dimensions) != 1:
        raise ValueError(
            "同一批次的向量维度不一致。"
        )

    with closing(
        get_connection()
    ) as connection:
        try:
            updated_count = 0

            for record in prepared_records:
                cursor = connection.execute(
                    """
                    UPDATE document_chunks
                    SET
                        embedding_model = ?,
                        embedding_dimensions = ?,
                        embedding_json = ?,
                        embedding_updated_at =
                            CURRENT_TIMESTAMP,
                        updated_at =
                            CURRENT_TIMESTAMP
                    WHERE id = ?;
                    """,
                    record,
                )

                if cursor.rowcount != 1:
                    raise ValueError(
                        f"没有找到文本块ID："
                        f"{record[3]}"
                    )

                updated_count += 1

            connection.commit()

            return updated_count

        except Exception:
            connection.rollback()
            raise


def list_chunks_with_embeddings(
    embedding_model: str,
    document_id: int | None = None,
) -> list[dict[str, Any]]:
    """读取已经生成指定模型向量的文本块。"""

    init_chunk_tables()

    sql = """
        SELECT
            dc.id,
            dc.document_id,
            dc.chunk_index,
            dc.section_title,
            dc.start_page,
            dc.end_page,
            dc.page_numbers_json,
            dc.content,
            dc.embedding_model,
            dc.embedding_dimensions,
            dc.embedding_json,
            pd.title AS document_title,
            pd.original_filename
        FROM document_chunks AS dc
        JOIN pdf_documents AS pd
            ON pd.id = dc.document_id
        WHERE
            dc.embedding_json IS NOT NULL
            AND dc.embedding_model = ?
    """

    parameters: list[Any] = [
        embedding_model
    ]

    if document_id is not None:
        sql += """
            AND dc.document_id = ?
        """

        parameters.append(
            document_id
        )

    sql += """
        ORDER BY
            dc.document_id ASC,
            dc.chunk_index ASC;
    """

    with closing(
        get_connection()
    ) as connection:
        rows = connection.execute(
            sql,
            parameters,
        ).fetchall()

    results: list[
        dict[str, Any]
    ] = []

    for row in rows:
        try:
            embedding = json.loads(
                row["embedding_json"]
            )

        except json.JSONDecodeError:
            continue

        if not isinstance(
            embedding,
            list,
        ):
            continue

        try:
            numeric_embedding = [
                float(value)
                for value in embedding
            ]

        except (
            TypeError,
            ValueError,
        ):
            continue

        expected_dimensions = row[
            "embedding_dimensions"
        ]

        if (
            expected_dimensions is not None
            and len(numeric_embedding)
            != expected_dimensions
        ):
            continue

        try:
            page_numbers = json.loads(
                row["page_numbers_json"]
            )

        except json.JSONDecodeError:
            page_numbers = []

        results.append(
            {
                "chunk_id": row["id"],
                "document_id": (
                    row["document_id"]
                ),
                "document_title": (
                    row["document_title"]
                ),
                "original_filename": (
                    row[
                        "original_filename"
                    ]
                ),
                "chunk_index": (
                    row["chunk_index"]
                ),
                "section_title": (
                    row["section_title"]
                ),
                "start_page": (
                    row["start_page"]
                ),
                "end_page": (
                    row["end_page"]
                ),
                "page_numbers": (
                    page_numbers
                ),
                "content": row["content"],
                "embedding_model": (
                    row["embedding_model"]
                ),
                "embedding_dimensions": (
                    expected_dimensions
                ),
                "embedding": (
                    numeric_embedding
                ),
            }
        )

    return results


def count_chunk_embeddings(
    embedding_model: str | None = None,
    document_id: int | None = None,
) -> int:
    """统计已经生成向量的文本块数量。"""

    init_chunk_tables()

    sql = """
        SELECT COUNT(*) AS embedding_count
        FROM document_chunks
        WHERE embedding_json IS NOT NULL
    """

    parameters: list[Any] = []

    if embedding_model is not None:
        sql += """
            AND embedding_model = ?
        """

        parameters.append(
            embedding_model
        )

    if document_id is not None:
        sql += """
            AND document_id = ?
        """

        parameters.append(
            document_id
        )

    with closing(
        get_connection()
    ) as connection:
        row = connection.execute(
            sql,
            parameters,
        ).fetchone()

    return int(
        row["embedding_count"]
    )