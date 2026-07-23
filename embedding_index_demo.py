from __future__ import annotations

from database.chunk_repository import (
    keyword_search_chunks,
)
from database.embedding_repository import (
    count_chunk_embeddings,
)
from database.pdf_repository import (
    list_pdf_documents,
)
from embedding_client import (
    get_embedding_settings,
)
from embedding_service import (
    generate_document_embeddings,
)
from retrieval_service import (
    hybrid_search_chunks,
    semantic_search_chunks,
)


def display_documents() -> None:
    """显示已导入的PDF文档。"""

    documents = list_pdf_documents(
        limit=20
    )

    print("\n" + "=" * 70)
    print("已导入PDF")
    print("=" * 70)

    if not documents:
        print(
            "当前没有PDF，"
            "请先运行pdf_import_demo.py。"
        )

        return

    for document in documents:
        print("\n" + "-" * 70)

        print(
            f"文档ID：{document['id']}"
        )

        print(
            f"题目：{document['title']}"
        )

        print(
            f"文件名："
            f"{document['original_filename']}"
        )

        print(
            f"页数：{document['page_count']}"
        )


def print_result(
    index: int,
    result: dict,
) -> None:
    """显示一条检索结果。"""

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
        f"{result.get('section_title')}"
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

    if (
        result.get(
            "semantic_score"
        )
        is not None
    ):
        print(
            "语义相似度："
            f"{result['semantic_score']:.6f}"
        )

    if (
        result.get(
            "keyword_rank"
        )
        is not None
    ):
        print(
            "关键词排序值："
            f"{result['keyword_rank']}"
        )

    if (
        result.get(
            "keyword_rank_position"
        )
        is not None
    ):
        print(
            "关键词排名："
            f"{result['keyword_rank_position']}"
        )

    if (
        result.get(
            "semantic_rank_position"
        )
        is not None
    ):
        print(
            "语义排名："
            f"{result['semantic_rank_position']}"
        )

    if (
        result.get(
            "hybrid_score"
        )
        is not None
    ):
        print(
            "混合检索分数："
            f"{result['hybrid_score']:.8f}"
        )

    content = result["content"]

    preview = content[:900]

    if len(content) > 900:
        preview += "……"

    print("正文预览：")
    print(preview)


def display_result_group(
    title: str,
    results: list[dict],
) -> None:
    """显示一组检索结果。"""

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    if not results:
        print("没有检索到结果。")
        return

    for index, result in enumerate(
        results,
        start=1,
    ):
        print_result(
            index=index,
            result=result,
        )


def search_loop(
    document_id: int,
) -> None:
    """对比关键词、语义和混合检索。"""

    while True:
        query = input(
            "\n请输入检索问题，"
            "直接回车结束："
        ).strip()

        if not query:
            break

        keyword_results = (
            keyword_search_chunks(
                query=query,
                document_id=document_id,
                limit=5,
            )
        )

        semantic_results = (
            semantic_search_chunks(
                query=query,
                document_id=document_id,
                limit=5,
            )
        )

        hybrid_results = (
            hybrid_search_chunks(
                query=query,
                document_id=document_id,
                limit=5,
                candidate_limit=20,
                keyword_weight=1.0,
                semantic_weight=1.0,
            )
        )

        display_result_group(
            title="一、关键词检索结果",
            results=keyword_results,
        )

        display_result_group(
            title="二、语义向量检索结果",
            results=semantic_results,
        )

        display_result_group(
            title="三、混合检索结果",
            results=hybrid_results,
        )


def main() -> None:
    """生成向量并测试混合检索。"""

    settings = get_embedding_settings()

    print("=" * 70)
    print("ScholarFlow 向量索引与混合检索")
    print("=" * 70)

    print(
        f"嵌入模型：{settings.model}"
    )

    print(
        f"批次大小：{settings.batch_size}"
    )

    display_documents()

    document_id_text = input(
        "\n请输入需要生成向量的文档ID："
    ).strip()

    document_id = int(
        document_id_text
    )

    force_choice = input(
        "是否强制重新生成全部向量？"
        "输入 y 表示重新生成，"
        "直接回车表示跳过已有向量："
    ).strip().casefold()

    force = (
        force_choice == "y"
    )

    result = generate_document_embeddings(
        document_id=document_id,
        force=force,
    )

    print("\n" + "=" * 70)
    print("向量生成结果")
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
        f"嵌入模型："
        f"{result['embedding_model']}"
    )

    print(
        f"本次处理："
        f"{result['processed_count']}"
    )

    print(
        f"本次保存："
        f"{result['saved_count']}"
    )

    print(
        "向量维度："
        f"{result['embedding_dimensions']}"
    )

    final_count = (
        count_chunk_embeddings(
            embedding_model=(
                settings.model
            ),
            document_id=document_id,
        )
    )

    print(
        f"当前向量总数：{final_count}"
    )

    print(
        f"状态：{result['message']}"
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