from __future__ import annotations

import json

from database.pdf_repository import (
    get_pdf_document,
    list_pdf_pages,
    list_pdf_sections,
)
from pdf_service import import_pdf


def print_page_preview(
    document_id: int,
) -> None:
    """显示前两页的解析预览。"""

    pages = list_pdf_pages(
        document_id
    )

    print("\n" + "=" * 70)
    print("前两页解析预览")
    print("=" * 70)

    for page in pages[:2]:
        print(
            f"\n第{page['page_number']}页"
        )

        print(
            "章节："
            f"{page['section_title']}"
        )

        print(
            "提取方式："
            f"{page['extraction_method']}"
        )

        print(
            "字符数："
            f"{page['char_count']}"
        )

        print(
            "需要OCR："
            f"{page['needs_ocr']}"
        )

        text = page["text"]

        if not text:
            print("正文：当前页没有提取到文本。")
            continue

        preview = text[:800]

        print("正文预览：")
        print(preview)

        if len(text) > 800:
            print("……")


def main() -> None:
    """测试PDF导入和解析。"""

    print("=" * 70)
    print("ScholarFlow PDF导入与解析")
    print("=" * 70)

    source_path = input(
        "请输入PDF文件完整路径："
    ).strip()

    # 允许用户直接复制Windows带引号路径
    source_path = source_path.strip(
        "\"'"
    )

    ocr_choice = input(
        "是否自动尝试OCR？"
        "输入 y 开启，直接回车关闭："
    ).strip().casefold()

    enable_ocr = (
        ocr_choice == "y"
    )

    ocr_language = "eng"

    if enable_ocr:
        language_input = input(
            "OCR语言，直接回车默认为"
            "eng+chi_sim："
        ).strip()

        ocr_language = (
            language_input
            or "eng+chi_sim"
        )

    result = import_pdf(
        source_path=source_path,
        enable_ocr=enable_ocr,
        ocr_language=ocr_language,
    )

    print("\n" + "=" * 70)
    print("PDF导入完成")
    print("=" * 70)

    print(
        f"文档ID："
        f"{result['document_id']}"
    )

    print(
        f"关联论文ID："
        f"{result['linked_paper_id']}"
    )

    print(
        f"文件名："
        f"{result['original_filename']}"
    )

    print(
        f"题目："
        f"{result['title']}"
    )

    print(
        f"作者："
        f"{result['authors_text']}"
    )

    print(
        f"DOI："
        f"{result['doi']}"
    )

    print(
        f"页数："
        f"{result['page_count']}"
    )

    print(
        f"章节数："
        f"{result['section_count']}"
    )

    print(
        f"托管路径："
        f"{result['stored_path']}"
    )

    print(
        f"使用OCR："
        f"{result['ocr_used']}"
    )

    print(
        "需要OCR的页："
        f"{result['needs_ocr_pages']}"
    )

    print(
        "复用已有托管文件："
        f"{result['reused_existing_file']}"
    )

    if result["warnings"]:
        print("\n解析警告：")

        for warning in result[
            "warnings"
        ]:
            print(f"- {warning}")

    sections = list_pdf_sections(
        result["document_id"]
    )

    print("\n" + "=" * 70)
    print("章节结构")
    print("=" * 70)

    if not sections:
        print(
            "没有检测到明确章节。"
        )
    else:
        for section in sections[:30]:
            indent = "  " * (
                section[
                    "section_level"
                ] - 1
            )

            print(
                f"{indent}"
                f"{section['section_order']}. "
                f"{section['title']} "
                f"[第{section['start_page']}"
                f"-{section['end_page']}页] "
                f"来源：{section['source']}"
            )

    document = get_pdf_document(
        result["document_id"]
    )

    print("\n文档元数据：")

    print(
        json.dumps(
            document,
            ensure_ascii=False,
            indent=2,
        )
    )

    print_page_preview(
        result["document_id"]
    )


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print("\nPDF导入失败：")
        print(
            f"错误类型："
            f"{type(error).__name__}"
        )
        print(
            f"错误信息：{error}"
        )