from __future__ import annotations

from database.chunk_repository import (
    keyword_search_chunks,
)
from database.pdf_repository import (
    list_pdf_documents,
)
from chunk_service import (
    chunk_pdf_document,
    get_chunk_preview,
    get_chunk_statistics,
)


def display_pdf_documents() -> None:
    """显示已经导入的PDF。"""

    documents = list_pdf_documents(
        limit=20
    )

    print("\n" + "=" * 70)
    print("已导入PDF文档")
    print("=" * 70)

    if not documents:
        print(
            "当前还没有PDF文档，"
            "请先运行python pdf_import_demo.py。"
        )

        return

    for document in documents:
        print(
            f"\n文档ID："
            f"{document['id']}"
        )

        print(
            f"题目："
            f"{document['title']}"
        )

        print(
            f"文件名："
            f"{document['original_filename']}"
        )

        print(
            f"页数："
            f"{document['page_count']}"
        )

        print(
            "需要OCR的页数："
            f"{document['needs_ocr_page_count']}"
        )


def display_chunk_previews(
    document_id: int,
) -> None:
    """显示前五个文本块。"""

    previews = get_chunk_preview(
        document_id=document_id,
        limit=5,
    )

    print("\n" + "=" * 70)
    print("文本块预览")
    print("=" * 70)

    for preview in previews:
        print("\n" + "-" * 70)

        print(
            f"文本块ID："
            f"{preview['chunk_id']}"
        )

        print(
            f"块序号："
            f"{preview['chunk_index']}"
        )

        print(
            f"章节："
            f"{preview['section_title']}"
        )

        print(
            "页码："
            f"第{preview['start_page']}"
            f"—{preview['end_page']}页"
        )

        print(
            f"字符数："
            f"{preview['char_count']}"
        )

        print(
            "估算Token数："
            f"{preview['estimated_tokens']}"
        )

        print("正文预览：")
        print(
            preview["preview"]
        )


def search_loop(
    document_id: int,
) -> None:
    """循环测试关键词检索。"""

    while True:
        query = input(
            "\n请输入检索词，"
            "直接回车结束："
        ).strip()

        if not query:
            break

        results = keyword_search_chunks(
            query=query,
            document_id=document_id,
            limit=5,
        )

        print("\n" + "=" * 70)
        print("关键词检索结果")
        print("=" * 70)

        if not results:
            print(
                "没有检索到相关文本块。"
            )

            continue

        for index, result in enumerate(
            results,
            start=1,
        ):
            print("\n" + "-" * 70)

            print(
                f"{index}. "
                f"{result['document_title']}"
            )

            print(
                f"文本块ID："
                f"{result['chunk_id']}"
            )

            print(
                f"章节："
                f"{result['section_title']}"
            )

            print(
                "页码："
                f"第{result['start_page']}"
                f"—{result['end_page']}页"
            )

            print(
                "检索方式："
                f"{result['retrieval_method']}"
            )

            print(
                "关键词排序值："
                f"{result['keyword_rank']}"
            )

            content = result["content"]

            preview = content[:1000]

            if len(content) > 1000:
                preview += "……"

            print("正文：")
            print(preview)


def main() -> None:
    """分块和关键词检索测试入口。"""

    print("=" * 70)
    print("ScholarFlow PDF章节感知分块")
    print("=" * 70)

    display_pdf_documents()

    document_id_text = input(
        "\n请输入需要分块的文档ID："
    ).strip()

    document_id = int(
        document_id_text
    )

    target_text = input(
        "目标文本块字符数，"
        "直接回车默认为1800："
    ).strip()

    overlap_text = input(
        "相邻文本块重叠字符数，"
        "直接回车默认为250："
    ).strip()

    target_chars = (
        int(target_text)
        if target_text
        else 1800
    )

    overlap_chars = (
        int(overlap_text)
        if overlap_text
        else 250
    )

    result = chunk_pdf_document(
        document_id=document_id,
        target_chars=target_chars,
        overlap_chars=overlap_chars,
    )

    print("\n" + "=" * 70)
    print("分块完成")
    print("=" * 70)

    print(
        f"文档ID："
        f"{result['document_id']}"
    )

    print(
        f"文档题目："
        f"{result['document_title']}"
    )

    print(
        f"页数："
        f"{result['page_count']}"
    )

    print(
        f"文本块数量："
        f"{result['chunk_count']}"
    )

    print(
        f"目标字符数："
        f"{result['target_chars']}"
    )

    print(
        f"重叠字符数："
        f"{result['overlap_chars']}"
    )

    print(
        "文本总字符数："
        f"{result['total_characters']}"
    )

    print(
        "估算Token总数："
        f"{result['total_estimated_tokens']}"
    )

    print(
        "涉及章节："
        + "；".join(
            result["section_titles"]
        )
    )

    statistics = get_chunk_statistics(
        document_id
    )

    print("\n文本块统计：")

    print(
        "平均字符数："
        f"{statistics['average_char_count']}"
    )

    print(
        "最小字符数："
        f"{statistics['minimum_char_count']}"
    )

    print(
        "最大字符数："
        f"{statistics['maximum_char_count']}"
    )

    print(
        "平均估算Token数："
        f"{statistics['average_estimated_tokens']}"
    )

    display_chunk_previews(
        document_id
    )

    search_loop(
        document_id
    )


if __name__ == "__main__":
    try:
        main()

    except ValueError as error:
        print(
            f"\n输入或数据错误：{error}"
        )

    except Exception as error:
        print("\n程序运行失败：")

        print(
            f"错误类型："
            f"{type(error).__name__}"
        )

        print(
            f"错误信息：{error}"
        )