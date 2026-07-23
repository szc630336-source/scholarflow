from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from database.paper_repository import (
    get_paper_by_doi,
)
from database.pdf_repository import (
    init_pdf_tables,
    save_parsed_pdf,
)
from pdf_parser import (
    calculate_sha256,
    parse_pdf,
)


PROJECT_ROOT = (
    Path(__file__).resolve().parent
)

MANAGED_PDF_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "pdfs"
)


def ensure_pdf_directory() -> None:
    """创建项目托管PDF目录。"""

    MANAGED_PDF_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )


def import_pdf(
    source_path: str | Path,
    *,
    enable_ocr: bool = False,
    ocr_language: str = "eng",
) -> dict[str, Any]:
    """导入、解析并保存一份PDF。"""

    init_pdf_tables()
    ensure_pdf_directory()

    source = Path(
        source_path
    ).expanduser().resolve()

    if not source.exists():
        raise FileNotFoundError(
            f"PDF文件不存在：{source}"
        )

    if not source.is_file():
        raise ValueError(
            f"输入路径不是文件：{source}"
        )

    if source.suffix.casefold() != ".pdf":
        raise ValueError(
            "当前只允许导入PDF文件。"
        )

    sha256_value = calculate_sha256(
        source
    )

    # 使用哈希作为托管文件名，
    # 防止重名和重复导入。
    managed_path = (
        MANAGED_PDF_DIRECTORY
        / f"{sha256_value}.pdf"
    )

    reused_existing_file = (
        managed_path.exists()
    )

    if (
        not reused_existing_file
        and source != managed_path
    ):
        shutil.copy2(
            source,
            managed_path,
        )

    parsed_pdf = parse_pdf(
        managed_path,
        enable_ocr=enable_ocr,
        ocr_language=ocr_language,
        sha256_value=sha256_value,
    )

    linked_paper_id: int | None = None

    # PDF中识别出DOI时，
    # 尝试与已有papers表记录关联。
    if parsed_pdf.doi:
        stored_paper = get_paper_by_doi(
            parsed_pdf.doi
        )

        if stored_paper is not None:
            linked_paper_id = (
                stored_paper.id
            )

    stored_relative_path = (
        managed_path
        .relative_to(PROJECT_ROOT)
        .as_posix()
    )

    document_id = save_parsed_pdf(
        parsed_pdf=parsed_pdf,
        stored_path=(
            stored_relative_path
        ),
        paper_id=linked_paper_id,
    )

    return {
        "document_id": document_id,
        "linked_paper_id": (
            linked_paper_id
        ),
        "original_filename": (
            parsed_pdf.original_filename
        ),
        "stored_path": (
            stored_relative_path
        ),
        "sha256": parsed_pdf.sha256,
        "title": parsed_pdf.title,
        "authors_text": (
            parsed_pdf.authors_text
        ),
        "doi": parsed_pdf.doi,
        "page_count": (
            parsed_pdf.page_count
        ),
        "section_count": len(
            parsed_pdf.sections
        ),
        "sections": [
            section.model_dump(
                mode="json"
            )
            for section
            in parsed_pdf.sections
        ],
        "needs_ocr_pages": (
            parsed_pdf.needs_ocr_pages
        ),
        "ocr_used": (
            parsed_pdf.ocr_used
        ),
        "warnings": (
            parsed_pdf.warnings
        ),
        "reused_existing_file": (
            reused_existing_file
        ),
    }