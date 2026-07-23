from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from typing import Any

from chunk_models import (
    DocumentChunk,
)
from database.connection import (
    get_connection,
)
from database.pdf_repository import (
    init_pdf_tables,
)


def init_chunk_tables() -> None:
    """
    初始化文本块数据表和关键词索引。

    document_chunks是正式业务表。
    document_chunks_fts是SQLite FTS5全文索引。
    """

    init_pdf_tables()

    schema_sql = """
    CREATE TABLE IF NOT EXISTS document_chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,

        document_id INTEGER NOT NULL,

        chunk_index INTEGER NOT NULL,

        section_title TEXT,

        start_page INTEGER NOT NULL,

        end_page INTEGER NOT NULL,

        page_numbers_json TEXT NOT NULL,

        content TEXT NOT NULL,

        char_count INTEGER NOT NULL,

        word_count INTEGER NOT NULL,

        estimated_tokens INTEGER NOT NULL,

        content_hash TEXT NOT NULL,

        chunk_method TEXT NOT NULL,

        chunking_version TEXT NOT NULL,

        embedding_model TEXT,

        embedding_dimensions INTEGER,

        embedding_json TEXT,

        embedding_updated_at TEXT,

        created_at TEXT NOT NULL
            DEFAULT CURRENT_TIMESTAMP,

        updated_at TEXT NOT NULL
            DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (document_id)
            REFERENCES pdf_documents(id)
            ON DELETE CASCADE,

        UNIQUE (
            document_id,
            chunk_index
        ),

        CHECK (chunk_index >= 1),

        CHECK (start_page >= 1),

        CHECK (end_page >= start_page),

        CHECK (char_count >= 1),

        CHECK (word_count >= 0),

        CHECK (estimated_tokens >= 1),

        CHECK (
            chunk_method IN (
                'section_paragraph'
            )
        ),

        CHECK (
            embedding_dimensions IS NULL
            OR embedding_dimensions >= 1
        )
    );


    CREATE INDEX IF NOT EXISTS
        idx_document_chunks_document
    ON document_chunks(
        document_id,
        chunk_index
    );


    CREATE INDEX IF NOT EXISTS
        idx_document_chunks_pages
    ON document_chunks(
        document_id,
        start_page,
        end_page
    );


    CREATE INDEX IF NOT EXISTS
        idx_document_chunks_hash
    ON document_chunks(
        content_hash
    );
    """

    with closing(
        get_connection()
    ) as connection:
        connection.executescript(
            schema_sql
        )

        # 某些Python或SQLite环境可能没有编译FTS5。
        # 业务表仍然可以正常使用，
        # 关键词检索会自动退化为LIKE检索。
        try:
            connection.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS
                    document_chunks_fts
                USING fts5(
                    content,
                    section_title,
                    document_id UNINDEXED,
                    tokenize = 'unicode61 remove_diacritics 2'
                );
                """
            )

        except sqlite3.OperationalError:
            pass

        connection.commit()


def is_fts5_enabled(
    connection: sqlite3.Connection,
) -> bool:
    """判断当前数据库是否存在FTS5索引表。"""

    row = connection.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE
            type = 'table'
            AND name = 'document_chunks_fts';
        """
    ).fetchone()

    return row is not None


def save_document_chunks(
    document_id: int,
    chunks: list[DocumentChunk],
) -> list[int]:
    """
    保存一份PDF的全部文本块。

    再次执行分块时，
    会替换该文档之前的分块和关键词索引。
    """

    init_chunk_tables()

    for chunk in chunks:
        if chunk.document_id != (
            document_id
        ):
            raise ValueError(
                "文本块document_id不一致。"
            )

    with closing(
        get_connection()
    ) as connection:
        try:
            document_row = (
                connection.execute(
                    """
                    SELECT id
                    FROM pdf_documents
                    WHERE id = ?;
                    """,
                    (document_id,),
                ).fetchone()
            )

            if document_row is None:
                raise ValueError(
                    "没有找到对应的PDF文档。"
                )

            fts_enabled = (
                is_fts5_enabled(
                    connection
                )
            )

            if fts_enabled:
                connection.execute(
                    """
                    DELETE FROM
                        document_chunks_fts
                    WHERE document_id = ?;
                    """,
                    (document_id,),
                )

            connection.execute(
                """
                DELETE FROM document_chunks
                WHERE document_id = ?;
                """,
                (document_id,),
            )

            saved_ids: list[int] = []

            for chunk in chunks:
                cursor = connection.execute(
                    """
                    INSERT INTO document_chunks (
                        document_id,
                        chunk_index,
                        section_title,
                        start_page,
                        end_page,
                        page_numbers_json,
                        content,
                        char_count,
                        word_count,
                        estimated_tokens,
                        content_hash,
                        chunk_method,
                        chunking_version
                    )
                    VALUES (
                        ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?
                    );
                    """,
                    (
                        chunk.document_id,
                        chunk.chunk_index,
                        chunk.section_title,
                        chunk.start_page,
                        chunk.end_page,
                        json.dumps(
                            chunk.page_numbers,
                            ensure_ascii=False,
                        ),
                        chunk.content,
                        chunk.char_count,
                        chunk.word_count,
                        chunk.estimated_tokens,
                        chunk.content_hash,
                        chunk.chunk_method,
                        chunk.chunking_version,
                    ),
                )

                chunk_id = int(
                    cursor.lastrowid
                )

                saved_ids.append(
                    chunk_id
                )

                if fts_enabled:
                    connection.execute(
                        """
                        INSERT INTO
                            document_chunks_fts (
                                rowid,
                                content,
                                section_title,
                                document_id
                            )
                        VALUES (?, ?, ?, ?);
                        """,
                        (
                            chunk_id,
                            chunk.content,
                            (
                                chunk.section_title
                                or ""
                            ),
                            document_id,
                        ),
                    )

            connection.commit()

            return saved_ids

        except Exception:
            connection.rollback()
            raise


def count_document_chunks(
    document_id: int | None = None,
) -> int:
    """统计文本块数量。"""

    init_chunk_tables()

    sql = """
        SELECT COUNT(*) AS chunk_count
        FROM document_chunks
    """

    parameters: tuple[Any, ...] = ()

    if document_id is not None:
        sql += """
            WHERE document_id = ?
        """

        parameters = (
            document_id,
        )

    with closing(
        get_connection()
    ) as connection:
        row = connection.execute(
            sql,
            parameters,
        ).fetchone()

    return int(
        row["chunk_count"]
    )


def list_document_chunks(
    document_id: int,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """读取一份PDF的文本块。"""

    init_chunk_tables()

    if limit < 1 or limit > 1000:
        raise ValueError(
            "查询数量必须在1到1000之间。"
        )

    with closing(
        get_connection()
    ) as connection:
        rows = connection.execute(
            """
            SELECT
                id,
                document_id,
                chunk_index,
                section_title,
                start_page,
                end_page,
                page_numbers_json,
                content,
                char_count,
                word_count,
                estimated_tokens,
                content_hash,
                chunk_method,
                chunking_version,
                embedding_model,
                embedding_dimensions,
                embedding_updated_at,
                created_at,
                updated_at
            FROM document_chunks
            WHERE document_id = ?
            ORDER BY chunk_index ASC
            LIMIT ?;
            """,
            (
                document_id,
                limit,
            ),
        ).fetchall()

    results: list[
        dict[str, Any]
    ] = []

    for row in rows:
        try:
            page_numbers = json.loads(
                row[
                    "page_numbers_json"
                ]
            )

        except json.JSONDecodeError:
            page_numbers = []

        results.append(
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
                "page_numbers": (
                    page_numbers
                ),
                "content": row["content"],
                "char_count": (
                    row["char_count"]
                ),
                "word_count": (
                    row["word_count"]
                ),
                "estimated_tokens": (
                    row[
                        "estimated_tokens"
                    ]
                ),
                "content_hash": (
                    row["content_hash"]
                ),
                "chunk_method": (
                    row["chunk_method"]
                ),
                "chunking_version": (
                    row[
                        "chunking_version"
                    ]
                ),
                "embedding_model": (
                    row[
                        "embedding_model"
                    ]
                ),
                "embedding_dimensions": (
                    row[
                        "embedding_dimensions"
                    ]
                ),
                "embedding_updated_at": (
                    row[
                        "embedding_updated_at"
                    ]
                ),
                "created_at": (
                    row["created_at"]
                ),
                "updated_at": (
                    row["updated_at"]
                ),
            }
        )

    return results


def get_document_chunk(
    chunk_id: int,
) -> dict[str, Any] | None:
    """按照文本块ID读取单个文本块。"""

    init_chunk_tables()

    with closing(
        get_connection()
    ) as connection:
        row = connection.execute(
            """
            SELECT
                dc.*,
                pd.title AS document_title,
                pd.original_filename
            FROM document_chunks AS dc
            JOIN pdf_documents AS pd
                ON pd.id = dc.document_id
            WHERE dc.id = ?;
            """,
            (chunk_id,),
        ).fetchone()

    if row is None:
        return None

    try:
        page_numbers = json.loads(
            row["page_numbers_json"]
        )

    except json.JSONDecodeError:
        page_numbers = []

    return {
        "id": row["id"],
        "document_id": (
            row["document_id"]
        ),
        "document_title": (
            row["document_title"]
        ),
        "original_filename": (
            row["original_filename"]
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
        "char_count": (
            row["char_count"]
        ),
        "word_count": (
            row["word_count"]
        ),
        "estimated_tokens": (
            row["estimated_tokens"]
        ),
        "content_hash": (
            row["content_hash"]
        ),
        "chunk_method": (
            row["chunk_method"]
        ),
        "chunking_version": (
            row["chunking_version"]
        ),
    }


def build_search_tokens(
    query: str,
) -> list[str]:
    """从用户检索词中提取安全关键词。"""

    query = query.strip().casefold()

    if not query:
        return []

    tokens = re.findall(
        r"[a-z0-9]+"
        r"(?:[-_][a-z0-9]+)*"
        r"|"
        r"[\u4e00-\u9fff]+",
        query,
    )

    unique_tokens: list[str] = []

    for token in tokens:
        if token not in unique_tokens:
            unique_tokens.append(
                token
            )

    return unique_tokens


def build_fts_query(
    tokens: list[str],
    operator: str,
) -> str:
    """生成安全的FTS5 MATCH表达式。"""

    if operator not in {
        "AND",
        "OR",
    }:
        raise ValueError(
            "FTS操作符只能是AND或OR。"
        )

    safe_tokens = [
        token.replace(
            '"',
            "",
        )
        for token in tokens
        if token.strip()
    ]

    return f" {operator} ".join(
        f'"{token}"'
        for token in safe_tokens
    )


def search_with_fts(
    connection: sqlite3.Connection,
    tokens: list[str],
    document_id: int | None,
    limit: int,
) -> list[dict[str, Any]]:
    """使用SQLite FTS5执行全文检索。"""

    def execute_match(
        match_query: str,
    ) -> list[sqlite3.Row]:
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
                dc.char_count,
                dc.word_count,
                dc.estimated_tokens,
                pd.title AS document_title,
                pd.original_filename,
                bm25(
                    document_chunks_fts
                ) AS keyword_rank
            FROM document_chunks_fts
            JOIN document_chunks AS dc
                ON dc.id =
                   document_chunks_fts.rowid
            JOIN pdf_documents AS pd
                ON pd.id = dc.document_id
            WHERE
                document_chunks_fts
                MATCH ?
        """

        parameters: list[
            Any
        ] = [
            match_query
        ]

        if document_id is not None:
            sql += """
                AND dc.document_id = ?
            """

            parameters.append(
                document_id
            )

        sql += """
            ORDER BY keyword_rank ASC
            LIMIT ?;
        """

        parameters.append(
            limit
        )

        return connection.execute(
            sql,
            parameters,
        ).fetchall()

    # 先要求所有关键词同时出现。
    rows = execute_match(
        build_fts_query(
            tokens=tokens,
            operator="AND",
        )
    )

    # 严格检索没有结果时，
    # 再扩大为任一关键词出现。
    if (
        not rows
        and len(tokens) > 1
    ):
        rows = execute_match(
            build_fts_query(
                tokens=tokens,
                operator="OR",
            )
        )

    results: list[
        dict[str, Any]
    ] = []

    for row in rows:
        try:
            page_numbers = json.loads(
                row[
                    "page_numbers_json"
                ]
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
                "content": (
                    row["content"]
                ),
                "char_count": (
                    row["char_count"]
                ),
                "word_count": (
                    row["word_count"]
                ),
                "estimated_tokens": (
                    row[
                        "estimated_tokens"
                    ]
                ),
                "keyword_rank": (
                    row["keyword_rank"]
                ),
                "retrieval_method": (
                    "sqlite_fts5"
                ),
            }
        )

    return results


def search_with_like(
    connection: sqlite3.Connection,
    tokens: list[str],
    document_id: int | None,
    limit: int,
) -> list[dict[str, Any]]:
    """
    FTS5不可用时使用LIKE检索。

    该方式速度和排序质量都弱于FTS5，
    但可以作为兼容性保底。
    """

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
            dc.char_count,
            dc.word_count,
            dc.estimated_tokens,
            pd.title AS document_title,
            pd.original_filename
        FROM document_chunks AS dc
        JOIN pdf_documents AS pd
            ON pd.id = dc.document_id
    """

    parameters: list[Any] = []

    if document_id is not None:
        sql += """
            WHERE dc.document_id = ?
        """

        parameters.append(
            document_id
        )

    sql += """
        ORDER BY dc.id ASC
        LIMIT 2000;
    """

    rows = connection.execute(
        sql,
        parameters,
    ).fetchall()

    scored_results: list[
        dict[str, Any]
    ] = []

    for row in rows:
        content = str(
            row["content"]
        )

        section_title = str(
            row["section_title"]
            or ""
        )

        searchable_content = (
            section_title
            + "\n"
            + content
        ).casefold()

        score = 0

        for token in tokens:
            content_count = (
                searchable_content.count(
                    token
                )
            )

            section_bonus = (
                3
                if token
                in section_title.casefold()
                else 0
            )

            score += (
                content_count
                + section_bonus
            )

        if score <= 0:
            continue

        try:
            page_numbers = json.loads(
                row[
                    "page_numbers_json"
                ]
            )

        except json.JSONDecodeError:
            page_numbers = []

        scored_results.append(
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
                "content": content,
                "char_count": (
                    row["char_count"]
                ),
                "word_count": (
                    row["word_count"]
                ),
                "estimated_tokens": (
                    row[
                        "estimated_tokens"
                    ]
                ),
                "keyword_rank": (
                    -score
                ),
                "retrieval_method": (
                    "sqlite_like"
                ),
            }
        )

    scored_results.sort(
        key=lambda item: (
            item["keyword_rank"],
            item["chunk_id"],
        )
    )

    return scored_results[:limit]


def keyword_search_chunks(
    query: str,
    document_id: int | None = None,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """检索与关键词相关的PDF文本块。"""

    init_chunk_tables()

    query = query.strip()

    if not query:
        raise ValueError(
            "检索词不能为空。"
        )

    if limit < 1 or limit > 50:
        raise ValueError(
            "检索数量必须在1到50之间。"
        )

    tokens = build_search_tokens(
        query
    )

    if not tokens:
        return []

    with closing(
        get_connection()
    ) as connection:
        if is_fts5_enabled(
            connection
        ):
            try:
                return search_with_fts(
                    connection=connection,
                    tokens=tokens,
                    document_id=(
                        document_id
                    ),
                    limit=limit,
                )

            except sqlite3.OperationalError:
                # FTS查询异常时自动退回LIKE。
                pass

        return search_with_like(
            connection=connection,
            tokens=tokens,
            document_id=document_id,
            limit=limit,
        )