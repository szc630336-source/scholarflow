from __future__ import annotations

from database.pdf_repository import (
    list_pdf_documents,
)
from rag_evaluation_service import (
    run_logged_rag_question,
)


def display_documents() -> None:
    """显示已经导入的PDF文档。"""

    documents = list_pdf_documents(
        limit=20
    )

    print("\n" + "=" * 70)
    print("已导入PDF文档")
    print("=" * 70)

    if not documents:
        print(
            "当前没有已导入PDF。"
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


def display_retrieved_sources(
    sources: list[dict],
) -> None:
    """显示本轮实际发送给模型的证据。"""

    print("\n" + "=" * 70)
    print("本轮检索证据")
    print("=" * 70)

    if not sources:
        print(
            "本轮没有检索到证据。"
        )

        return

    for source in sources:
        print("\n" + "-" * 70)

        print(
            f"来源编号："
            f"[{source['source_id']}]"
        )

        print(
            f"文档："
            f"{source['document_title']}"
        )

        print(
            f"文本块ID："
            f"{source['chunk_id']}"
        )

        print(
            f"章节："
            f"{source['section_title']}"
        )

        if (
            source["start_page"]
            == source["end_page"]
        ):
            page_text = (
                f"第{source['start_page']}页"
            )
        else:
            page_text = (
                f"第{source['start_page']}"
                f"—{source['end_page']}页"
            )

        print(
            f"页码：{page_text}"
        )

        if (
            source.get(
                "semantic_score"
            )
            is not None
        ):
            print(
                "语义相似度："
                f"{source['semantic_score']:.6f}"
            )

        if (
            source.get(
                "hybrid_score"
            )
            is not None
        ):
            print(
                "混合检索分数："
                f"{source['hybrid_score']:.8f}"
            )

        print("正文预览：")

        print(
            source["content_preview"]
        )


def main() -> None:
    """启动ScholarFlow RAG问答测试。"""

    print("=" * 70)
    print("ScholarFlow PDF全文RAG问答")
    print("=" * 70)

    display_documents()

    document_id_text = input(
        "\n只查询某份PDF时输入文档ID，"
        "直接回车表示查询全部PDF："
    ).strip()

    document_id = (
        int(document_id_text)
        if document_id_text
        else None
    )

    top_k_text = input(
        "发送给模型的文本块数量，"
        "直接回车默认为6："
    ).strip()

    top_k = (
        int(top_k_text)
        if top_k_text
        else 6
    )

    print("\n使用说明：")
    print(
        "输入论文相关问题开始问答；"
        "直接回车退出。"
    )

    while True:
        question = input(
            "\n你的问题："
        ).strip()

        if not question:
            print(
                "RAG问答已结束。"
            )

            break

        result = run_logged_rag_question(
            question=question,
            document_id=document_id,
            top_k=top_k,
            candidate_limit=20,
            max_context_chars=14000,
        )

        print("\n" + "=" * 70)
        print("RAG回答")
        print("=" * 70)

        print(
            result["display_text"]
        )

        print("\n" + "=" * 70)
        print("运行信息")
        print("=" * 70)

        print(
            f"使用模型："
            f"{result['used_model']}"
        )

        print(
            f"检索方式："
            f"{result['retrieval_method']}"
        )

        print(
            "检索候选数量："
            f"{result['retrieved_candidate_count']}"
        )

        print(
            "发送给模型的来源数量："
            f"{result['source_count']}"
        )

        print(
            "引用校验通过："
            f"{result['citation_validation_passed']}"
        )

        print(
            "模型实际引用："
            + (
                "、".join(
                    result[
                        "cited_source_ids"
                    ]
                )
                if result[
                    "cited_source_ids"
                ]
                else "无"
            )
        )

        display_retrieved_sources(
            result["sources"]
        )


if __name__ == "__main__":
    try:
        main()

    except ValueError as error:
        print(
            f"\n输入或数据错误：{error}"
        )

    except Exception as error:
        print(
            "\nRAG运行失败："
        )

        print(
            f"错误类型："
            f"{type(error).__name__}"
        )

        print(
            f"错误信息：{error}"
        )
