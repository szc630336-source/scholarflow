from __future__ import annotations

import json
from contextlib import closing
from typing import Any

from database.connection import (
    get_connection,
    init_database,
)
from pdf_models import (
    ParsedPdfDocument,
)


def init_pdf_tables() -> None:
    """初始化PDF文档、页面和章节数据表。"""

    init_database()

    schema_sql = """
    CREATE TABLE IF NOT EXISTS pdf_documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,

        paper_id INTEGER,

        sha256 TEXT NOT NULL UNIQUE,

        original_filename TEXT NOT NULL,

        stored_path TEXT NOT NULL,

        title TEXT,

        authors_text TEXT,

        subject TEXT,

        keywords TEXT,

        doi TEXT,

        page_count INTEGER NOT NULL,

        metadata_json TEXT NOT NULL
            DEFAULT '{}',

        parser_name TEXT NOT NULL,

        parser_version TEXT NOT NULL,

        ocr_used INTEGER NOT NULL
            DEFAULT 0,

        needs_ocr_page_count INTEGER
            NOT NULL DEFAULT 0,

        created_at TEXT NOT NULL
            DEFAULT CURRENT_TIMESTAMP,

        updated_at TEXT NOT NULL
            DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (paper_id)
            REFERENCES papers(id)
            ON DELETE SET NULL,

        CHECK (page_count >= 1),

        CHECK (
            ocr_used IN (0, 1)
        ),

        CHECK (
            needs_ocr_page_count >= 0
        )
    );


    CREATE TABLE IF NOT EXISTS pdf_pages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,

        document_id INTEGER NOT NULL,

        page_number INTEGER NOT NULL,

        section_title TEXT,

        text TEXT NOT NULL
            DEFAULT '',

        char_count INTEGER NOT NULL
            DEFAULT 0,

        extraction_method TEXT NOT NULL,

        needs_ocr INTEGER NOT NULL
            DEFAULT 0,

        created_at TEXT NOT NULL
            DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (document_id)
            REFERENCES pdf_documents(id)
            ON DELETE CASCADE,

        UNIQUE (
            document_id,
            page_number
        ),

        CHECK (page_number >= 1),

        CHECK (char_count >= 0),

        CHECK (
            extraction_method IN (
                'text',
                'ocr',
                'empty'
            )
        ),

        CHECK (
            needs_ocr IN (0, 1)
        )
    );


    CREATE TABLE IF NOT EXISTS pdf_sections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,

        document_id INTEGER NOT NULL,

        section_order INTEGER NOT NULL,

        section_level INTEGER NOT NULL,

        title TEXT NOT NULL,

        start_page INTEGER NOT NULL,

        end_page INTEGER NOT NULL,

        source TEXT NOT NULL,

        created_at TEXT NOT NULL
            DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (document_id)
            REFERENCES pdf_documents(id)
            ON DELETE CASCADE,

        UNIQUE (
            document_id,
            section_order
        ),

        CHECK (section_order >= 1),

        CHECK (
            section_level >= 1
            AND section_level <= 10
        ),

        CHECK (start_page >= 1),

        CHECK (end_page >= start_page),

        CHECK (
            source IN (
                'toc',
                'heuristic'
            )
        )
    );


    CREATE INDEX IF NOT EXISTS
        idx_pdf_documents_paper
    ON pdf_documents(paper_id);


    CREATE INDEX IF NOT EXISTS
        idx_pdf_documents_doi
    ON pdf_documents(doi);


    CREATE INDEX IF NOT EXISTS
        idx_pdf_pages_document
    ON pdf_pages(
        document_id,
        page_number
    );


    CREATE INDEX IF NOT EXISTS
        idx_pdf_sections_document
    ON pdf_sections(
        document_id,
        section_order
    );
    """

    with closing(
        get_connection()
    ) as connection:
        connection.executescript(
            schema_sql
        )

        connection.commit()


def save_parsed_pdf(
    parsed_pdf: ParsedPdfDocument,
    stored_path: str,
    paper_id: int | None,
) -> int:
    """
    保存或更新PDF解析结果。

    同一个SHA-256只保留一份文档记录。
    重新导入时会替换页面和章节解析结果。
    """

    init_pdf_tables()

    metadata_json = json.dumps(
        parsed_pdf.metadata,
        ensure_ascii=False,
        default=str,
    )

    with closing(
        get_connection()
    ) as connection:
        try:
            connection.execute(
                """
                INSERT INTO pdf_documents (
                    paper_id,
                    sha256,
                    original_filename,
                    stored_path,
                    title,
                    authors_text,
                    subject,
                    keywords,
                    doi,
                    page_count,
                    metadata_json,
                    parser_name,
                    parser_version,
                    ocr_used,
                    needs_ocr_page_count
                )
                VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?
                )
                ON CONFLICT(sha256)
                DO UPDATE SET
                    paper_id = COALESCE(
                        excluded.paper_id,
                        pdf_documents.paper_id
                    ),
                    original_filename =
                        excluded.original_filename,
                    stored_path =
                        excluded.stored_path,
                    title =
                        excluded.title,
                    authors_text =
                        excluded.authors_text,
                    subject =
                        excluded.subject,
                    keywords =
                        excluded.keywords,
                    doi =
                        excluded.doi,
                    page_count =
                        excluded.page_count,
                    metadata_json =
                        excluded.metadata_json,
                    parser_name =
                        excluded.parser_name,
                    parser_version =
                        excluded.parser_version,
                    ocr_used =
                        excluded.ocr_used,
                    needs_ocr_page_count =
                        excluded.needs_ocr_page_count,
                    updated_at =
                        CURRENT_TIMESTAMP;
                """,
                (
                    paper_id,
                    parsed_pdf.sha256,
                    parsed_pdf.original_filename,
                    stored_path,
                    parsed_pdf.title,
                    parsed_pdf.authors_text,
                    parsed_pdf.subject,
                    parsed_pdf.keywords,
                    parsed_pdf.doi,
                    parsed_pdf.page_count,
                    metadata_json,
                    parsed_pdf.parser_name,
                    parsed_pdf.parser_version,
                    int(
                        parsed_pdf.ocr_used
                    ),
                    len(
                        parsed_pdf
                        .needs_ocr_pages
                    ),
                ),
            )

            document_row = (
                connection.execute(
                    """
                    SELECT id
                    FROM pdf_documents
                    WHERE sha256 = ?;
                    """,
                    (
                        parsed_pdf.sha256,
                    ),
                ).fetchone()
            )

            if document_row is None:
                raise RuntimeError(
                    "保存PDF文档记录失败。"
                )

            document_id = int(
                document_row["id"]
            )

            # 重新解析时使用最新页面和章节
            connection.execute(
                """
                DELETE FROM pdf_pages
                WHERE document_id = ?;
                """,
                (document_id,),
            )

            connection.execute(
                """
                DELETE FROM pdf_sections
                WHERE document_id = ?;
                """,
                (document_id,),
            )

            connection.executemany(
                """
                INSERT INTO pdf_pages (
                    document_id,
                    page_number,
                    section_title,
                    text,
                    char_count,
                    extraction_method,
                    needs_ocr
                )
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                [
                    (
                        document_id,
                        page.page_number,
                        page.section_title,
                        page.text,
                        page.char_count,
                        page.extraction_method,
                        int(
                            page.needs_ocr
                        ),
                    )
                    for page
                    in parsed_pdf.pages
                ],
            )

            connection.executemany(
                """
                INSERT INTO pdf_sections (
                    document_id,
                    section_order,
                    section_level,
                    title,
                    start_page,
                    end_page,
                    source
                )
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                [
                    (
                        document_id,
                        section.section_order,
                        section.section_level,
                        section.title,
                        section.start_page,
                        section.end_page,
                        section.source,
                    )
                    for section
                    in parsed_pdf.sections
                ],
            )

            connection.commit()

            return document_id

        except Exception:
            connection.rollback()
            raise


def list_pdf_documents(
    limit: int = 20,
) -> list[dict[str, Any]]:
    """列出最近导入的PDF文档。"""

    init_pdf_tables()

    if limit < 1 or limit > 200:
        raise ValueError(
            "查询数量必须在1到200之间。"
        )

    with closing(
        get_connection()
    ) as connection:
        rows = connection.execute(
            """
            SELECT
                id,
                paper_id,
                sha256,
                original_filename,
                stored_path,
                title,
                authors_text,
                subject,
                keywords,
                doi,
                page_count,
                parser_name,
                parser_version,
                ocr_used,
                needs_ocr_page_count,
                created_at,
                updated_at
            FROM pdf_documents
            ORDER BY updated_at DESC, id DESC
            LIMIT ?;
            """,
            (limit,),
        ).fetchall()

    return [
        {
            "id": row["id"],
            "paper_id": row["paper_id"],
            "sha256": row["sha256"],
            "original_filename": (
                row["original_filename"]
            ),
            "stored_path": (
                row["stored_path"]
            ),
            "title": row["title"],
            "authors_text": (
                row["authors_text"]
            ),
            "subject": row["subject"],
            "keywords": row["keywords"],
            "doi": row["doi"],
            "page_count": (
                row["page_count"]
            ),
            "parser_name": (
                row["parser_name"]
            ),
            "parser_version": (
                row["parser_version"]
            ),
            "ocr_used": bool(
                row["ocr_used"]
            ),
            "needs_ocr_page_count": (
                row[
                    "needs_ocr_page_count"
                ]
            ),
            "created_at": (
                row["created_at"]
            ),
            "updated_at": (
                row["updated_at"]
            ),
        }
        for row in rows
    ]


def get_pdf_document(
    document_id: int,
) -> dict[str, Any] | None:
    """按文档ID读取PDF元数据。"""

    init_pdf_tables()

    with closing(
        get_connection()
    ) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM pdf_documents
            WHERE id = ?;
            """,
            (document_id,),
        ).fetchone()

    if row is None:
        return None

    try:
        metadata = json.loads(
            row["metadata_json"]
        )
    except json.JSONDecodeError:
        metadata = {}

    return {
        "id": row["id"],
        "paper_id": row["paper_id"],
        "sha256": row["sha256"],
        "original_filename": (
            row["original_filename"]
        ),
        "stored_path": (
            row["stored_path"]
        ),
        "title": row["title"],
        "authors_text": (
            row["authors_text"]
        ),
        "subject": row["subject"],
        "keywords": row["keywords"],
        "doi": row["doi"],
        "page_count": (
            row["page_count"]
        ),
        "metadata": metadata,
        "parser_name": (
            row["parser_name"]
        ),
        "parser_version": (
            row["parser_version"]
        ),
        "ocr_used": bool(
            row["ocr_used"]
        ),
        "needs_ocr_page_count": (
            row[
                "needs_ocr_page_count"
            ]
        ),
        "created_at": (
            row["created_at"]
        ),
        "updated_at": (
            row["updated_at"]
        ),
    }


def list_pdf_pages(
    document_id: int,
) -> list[dict[str, Any]]:
    """读取PDF的全部页面文本。"""

    init_pdf_tables()

    with closing(
        get_connection()
    ) as connection:
        rows = connection.execute(
            """
            SELECT
                page_number,
                section_title,
                text,
                char_count,
                extraction_method,
                needs_ocr
            FROM pdf_pages
            WHERE document_id = ?
            ORDER BY page_number ASC;
            """,
            (document_id,),
        ).fetchall()

    return [
        {
            "page_number": (
                row["page_number"]
            ),
            "section_title": (
                row["section_title"]
            ),
            "text": row["text"],
            "char_count": (
                row["char_count"]
            ),
            "extraction_method": (
                row["extraction_method"]
            ),
            "needs_ocr": bool(
                row["needs_ocr"]
            ),
        }
        for row in rows
    ]


def list_pdf_sections(
    document_id: int,
) -> list[dict[str, Any]]:
    """读取PDF章节结构。"""

    init_pdf_tables()

    with closing(
        get_connection()
    ) as connection:
        rows = connection.execute(
            """
            SELECT
                section_order,
                section_level,
                title,
                start_page,
                end_page,
                source
            FROM pdf_sections
            WHERE document_id = ?
            ORDER BY section_order ASC;
            """,
            (document_id,),
        ).fetchall()

    return [
        {
            "section_order": (
                row["section_order"]
            ),
            "section_level": (
                row["section_level"]
            ),
            "title": row["title"],
            "start_page": (
                row["start_page"]
            ),
            "end_page": (
                row["end_page"]
            ),
            "source": row["source"],
        }
        for row in rows
    ]