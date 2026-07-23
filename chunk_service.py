from __future__ import annotations

from typing import Any

from database.chunk_repository import (
    count_document_chunks,
    list_document_chunks,
    save_document_chunks,
)
from database.pdf_repository import (
    get_pdf_document,
    list_pdf_pages,
)
from text_chunker import (
    DEFAULT_OVERLAP_CHARS,
    DEFAULT_TARGET_CHARS,
    build_document_chunks,
)


def chunk_pdf_document(
    document_id: int,
    target_chars: int = (
        DEFAULT_TARGET_CHARS
    ),
    overlap_chars: int = (
        DEFAULT_OVERLAP_CHARS
    ),
) -> dict[str, Any]:
    """对已导入PDF执行分块并保存。"""

    document = get_pdf_document(
        document_id
    )

    if document is None:
        raise ValueError(
            f"没有找到文档ID为"
            f"{document_id}的PDF。"
        )

    pages = list_pdf_pages(
        document_id
    )

    if not pages:
        raise ValueError(
            "该PDF没有页面解析记录，"
            "请先重新运行pdf_import_demo.py。"
        )

    text_pages = [
        page
        for page in pages
        if str(
            page.get(
                "text",
                "",
            )
        ).strip()
    ]

    if not text_pages:
        raise ValueError(
            "该PDF没有提取到正文。"
            "扫描版PDF需要先完成OCR。"
        )

    chunks = build_document_chunks(
        document_id=document_id,
        pages=pages,
        target_chars=target_chars,
        overlap_chars=overlap_chars,
    )

    if not chunks:
        raise ValueError(
            "没有生成任何文本块。"
        )

    saved_ids = save_document_chunks(
        document_id=document_id,
        chunks=chunks,
    )

    total_characters = sum(
        chunk.char_count
        for chunk in chunks
    )

    total_estimated_tokens = sum(
        chunk.estimated_tokens
        for chunk in chunks
    )

    section_titles = []

    for chunk in chunks:
        title = (
            chunk.section_title
            or "未识别章节"
        )

        if title not in section_titles:
            section_titles.append(
                title
            )

    return {
        "document_id": document_id,
        "document_title": (
            document.get(
                "title"
            )
        ),
        "original_filename": (
            document.get(
                "original_filename"
            )
        ),
        "page_count": (
            document.get(
                "page_count"
            )
        ),
        "target_chars": target_chars,
        "overlap_chars": (
            overlap_chars
        ),
        "chunk_count": len(
            chunks
        ),
        "saved_chunk_ids": (
            saved_ids
        ),
        "total_characters": (
            total_characters
        ),
        "total_estimated_tokens": (
            total_estimated_tokens
        ),
        "section_titles": (
            section_titles
        ),
        "needs_ocr_page_count": (
            document.get(
                "needs_ocr_page_count"
            )
        ),
    }


def get_chunk_preview(
    document_id: int,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """读取文本块预览。"""

    chunks = list_document_chunks(
        document_id=document_id,
        limit=limit,
    )

    previews: list[
        dict[str, Any]
    ] = []

    for chunk in chunks:
        content = chunk["content"]

        preview = content[:500]

        if len(content) > 500:
            preview += "……"

        previews.append(
            {
                "chunk_id": (
                    chunk["id"]
                ),
                "chunk_index": (
                    chunk[
                        "chunk_index"
                    ]
                ),
                "section_title": (
                    chunk[
                        "section_title"
                    ]
                ),
                "start_page": (
                    chunk[
                        "start_page"
                    ]
                ),
                "end_page": (
                    chunk["end_page"]
                ),
                "char_count": (
                    chunk[
                        "char_count"
                    ]
                ),
                "estimated_tokens": (
                    chunk[
                        "estimated_tokens"
                    ]
                ),
                "preview": preview,
            }
        )

    return previews


def get_chunk_statistics(
    document_id: int,
) -> dict[str, Any]:
    """读取文本块统计信息。"""

    chunks = list_document_chunks(
        document_id=document_id,
        limit=1000,
    )

    if not chunks:
        return {
            "document_id": document_id,
            "chunk_count": 0,
            "average_char_count": 0,
            "minimum_char_count": 0,
            "maximum_char_count": 0,
            "average_estimated_tokens": 0,
        }

    char_counts = [
        chunk["char_count"]
        for chunk in chunks
    ]

    token_counts = [
        chunk["estimated_tokens"]
        for chunk in chunks
    ]

    return {
        "document_id": document_id,
        "chunk_count": (
            count_document_chunks(
                document_id
            )
        ),
        "average_char_count": round(
            sum(char_counts)
            / len(char_counts),
            2,
        ),
        "minimum_char_count": min(
            char_counts
        ),
        "maximum_char_count": max(
            char_counts
        ),
        "average_estimated_tokens": round(
            sum(token_counts)
            / len(token_counts),
            2,
        ),
    }