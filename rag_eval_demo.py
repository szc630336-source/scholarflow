from __future__ import annotations

import json

from database.chunk_repository import (
    keyword_search_chunks,
)
from database.pdf_repository import (
    list_pdf_documents,
)
from database.rag_eval_repository import (
    create_or_update_eval_case,
    get_eval_result_bundle,
    init_rag_eval_tables,
    list_eval_cases,
    list_unreviewed_results,
)
from rag_evaluation_service import (
    get_rag_eval_summary,
    run_active_eval_suite,
    submit_human_review,
)


def parse_integer_list(
    value: str,
) -> list[int]:
    """解析英文逗号分隔的整数。"""

    if not value.strip():
        return []

    results: list[int] = []

    for item in value.split(","):
        item = item.strip()

        if not item:
            continue

        number = int(item)

        if number < 1:
            raise ValueError(
                "ID和页码必须大于0。"
            )

        if number not in results:
            results.append(number)

    return sorted(results)


def parse_text_list(
    value: str,
) -> list[str]:
    """解析英文逗号分隔的文本。"""

    results: list[str] = []

    for item in value.split(","):
        item = item.strip()

        if (
            item
            and item.casefold()
            not in {
                existing.casefold()
                for existing in results
            }
        ):
            results.append(item)

    return results


def display_documents() -> None:
    """显示已导入PDF。"""

    documents = list_pdf_documents(
        limit=50
    )

    print("\n" + "=" * 70)
    print("已导入PDF")
    print("=" * 70)

    if not documents:
        print("当前没有PDF。")
        return

    for document in documents:
        print(
            f"\n文档ID：{document['id']}"
        )

        print(
            f"题目：{document['title']}"
        )

        print(
            f"页数：{document['page_count']}"
        )


def show_candidate_chunks(
    document_id: int,
    query: str,
) -> None:
    """辅助人工寻找黄金文本块。"""

    if not query:
        return

    results = keyword_search_chunks(
        query=query,
        document_id=document_id,
        limit=10,
    )

    print("\n" + "=" * 70)
    print("候选黄金文本块")
    print("=" * 70)

    if not results:
        print(
            "没有检索到候选文本块。"
        )

        return

    for result in results:
        print("\n" + "-" * 70)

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

        content = result["content"]

        preview = content[:600]

        if len(content) > 600:
            preview += "……"

        print("正文预览：")
        print(preview)


def create_eval_case_interactively() -> None:
    """交互式创建评估题。"""

    display_documents()

    name = input(
        "\n评估题名称："
    ).strip()

    question = input(
        "需要测试的问题："
    ).strip()

    document_id_text = input(
        "PDF文档ID，跨文档问题直接回车："
    ).strip()

    document_id = (
        int(document_id_text)
        if document_id_text
        else None
    )

    top_k_text = input(
        "Top K，直接回车默认为6："
    ).strip()

    top_k = (
        int(top_k_text)
        if top_k_text
        else 6
    )

    if document_id is not None:
        locator_query = input(
            "用于辅助定位黄金原文的关键词，"
            "直接回车跳过："
        ).strip()

        if locator_query:
            show_candidate_chunks(
                document_id=document_id,
                query=locator_query,
            )

    print(
        "\n黄金标准优先填写文本块ID。"
    )

    print(
        "不知道文本块ID时，可以只填写正确页码。"
    )

    chunk_ids_text = input(
        "黄金文本块ID，多个用英文逗号分隔："
    ).strip()

    expected_chunk_ids = (
        parse_integer_list(
            chunk_ids_text
        )
    )

    expected_page_numbers: list[int] = []

    if not expected_chunk_ids:
        pages_text = input(
            "黄金页码，多个用英文逗号分隔："
        ).strip()

        expected_page_numbers = (
            parse_integer_list(
                pages_text
            )
        )

    keywords_text = input(
        "期望答案关键词，多个用英文逗号分隔："
    ).strip()

    expected_keywords = (
        parse_text_list(
            keywords_text
        )
    )

    notes = input(
        "评估题备注，直接回车留空："
    ).strip() or None

    case_id = create_or_update_eval_case(
        name=name,
        question=question,
        document_id=document_id,
        top_k=top_k,
        expected_chunk_ids=(
            expected_chunk_ids
        ),
        expected_page_numbers=(
            expected_page_numbers
        ),
        expected_keywords=(
            expected_keywords
        ),
        notes=notes,
        is_active=True,
    )

    print(
        f"\n评估题保存成功，ID：{case_id}"
    )


def display_eval_cases() -> None:
    """显示全部评估题。"""

    cases = list_eval_cases(
        active_only=False
    )

    print("\n" + "=" * 70)
    print("RAG评估题")
    print("=" * 70)

    if not cases:
        print("当前没有评估题。")
        return

    for case in cases:
        print("\n" + "-" * 70)

        print(
            f"评估题ID：{case['id']}"
        )

        print(
            f"名称：{case['name']}"
        )

        print(
            f"问题：{case['question']}"
        )

        print(
            f"文档ID：{case['document_id']}"
        )

        print(
            f"Top K：{case['top_k']}"
        )

        print(
            "黄金文本块："
            f"{case['expected_chunk_ids']}"
        )

        print(
            "黄金页码："
            f"{case['expected_page_numbers']}"
        )

        print(
            "期望关键词："
            f"{case['expected_keywords']}"
        )

        print(
            f"启用：{case['is_active']}"
        )


def run_suite_interactively() -> None:
    """运行全部启用的评估题。"""

    limit_text = input(
        "本次最多运行多少题，"
        "直接回车表示全部："
    ).strip()

    maximum_cases = (
        int(limit_text)
        if limit_text
        else None
    )

    print(
        "\n注意：每道题都会调用一次RAG回答模型。"
    )

    results = run_active_eval_suite(
        maximum_cases=maximum_cases
    )

    print("\n" + "=" * 70)
    print("本轮评估结果")
    print("=" * 70)

    for result in results:
        print("\n" + "-" * 70)

        if not result["success"]:
            print(
                f"评估题："
                f"{result['case_name']}"
            )

            print(
                f"运行失败："
                f"{result['error_type']} - "
                f"{result['error_message']}"
            )

            continue

        print(
            f"结果ID："
            f"{result['result_id']}"
        )

        print(
            f"评估题："
            f"{result['case_name']}"
        )

        print(
            "检索命中："
            f"{result['retrieval_hit']}"
        )

        print(
            "检索召回率："
            f"{result['retrieval_recall']}"
        )

        print(
            "倒数排名："
            f"{result['reciprocal_rank']}"
        )

        print(
            "引用格式有效："
            f"{result['citation_validity']}"
        )

        print(
            "引用准确率："
            f"{result['citation_precision']}"
        )

        print(
            "引用召回率："
            f"{result['citation_recall']}"
        )

        print(
            "关键词覆盖率："
            f"{result['keyword_coverage']}"
        )

        print(
            "运行延迟："
            f"{result['latency_ms']:.2f}ms"
        )


def review_answer_interactively() -> None:
    """人工评估答案忠实度和完整度。"""

    pending_results = (
        list_unreviewed_results(
            limit=20
        )
    )

    if not pending_results:
        print(
            "\n当前没有待人工评分的结果。"
        )

        return

    print("\n待评分结果：")

    for result in pending_results:
        print(
            f"{result['result_id']}: "
            f"{result['case_name']}"
        )

    result_id = int(
        input(
            "\n请输入需要评分的结果ID："
        ).strip()
    )

    bundle = get_eval_result_bundle(
        result_id
    )

    if bundle is None:
        print(
            "没有找到对应评估结果。"
        )

        return

    print("\n" + "=" * 70)
    print("人工评审")
    print("=" * 70)

    print(
        f"\n问题：{bundle['question']}"
    )

    print("\n模型回答：")
    print(
        bundle["answer_text"]
    )

    print("\n模型引用的原文来源：")

    cited_sources = [
        source
        for source in bundle["sources"]
        if source["cited"]
    ]

    if not cited_sources:
        print("没有引用任何来源。")
    else:
        for source in cited_sources:
            print("\n" + "-" * 70)

            print(
                f"[{source['source_id']}] "
                f"文本块ID："
                f"{source['chunk_id']}"
            )

            print(
                f"章节："
                f"{source['section_title']}"
            )

            print(
                "页码："
                f"第{source['start_page']}"
                f"—{source['end_page']}页"
            )

    print(
        "\n忠实度评分："
    )

    print(
        "0=回答与原文冲突或大量编造"
    )

    print(
        "1=多数结论没有原文支持"
    )

    print(
        "2=部分支持、部分不可靠"
    )

    print(
        "3=大部分结论有原文支持"
    )

    print(
        "4=全部关键结论均有原文支持"
    )

    faithfulness = int(
        input(
            "请输入忠实度0—4："
        ).strip()
    )

    print(
        "\n完整度评分："
    )

    print(
        "0=没有回答问题"
    )

    print(
        "1=只回答极少部分"
    )

    print(
        "2=回答了一半左右"
    )

    print(
        "3=回答大部分内容"
    )

    print(
        "4=完整覆盖问题要求"
    )

    completeness = int(
        input(
            "请输入完整度0—4："
        ).strip()
    )

    notes = input(
        "人工评审备注，直接回车留空："
    ).strip() or None

    submit_human_review(
        result_id=result_id,
        faithfulness=faithfulness,
        completeness=completeness,
        notes=notes,
    )

    print("人工评分已保存。")


def format_percent(
    value: float | None,
) -> str:
    """格式化0到1之间的指标。"""

    if value is None:
        return "暂无数据"

    return f"{value * 100:.2f}%"


def display_summary() -> None:
    """显示RAG评估汇总。"""

    summary = get_rag_eval_summary()

    print("\n" + "=" * 70)
    print("RAG评估汇总")
    print("=" * 70)

    print(
        f"评估运行数量："
        f"{summary['result_count']}"
    )

    print(
        f"成功运行数量："
        f"{summary['successful_run_count']}"
    )

    print(
        f"已人工评分数量："
        f"{summary['reviewed_count']}"
    )

    print(
        "检索命中率："
        + format_percent(
            summary[
                "retrieval_hit_rate"
            ]
        )
    )

    print(
        "平均检索召回率："
        + format_percent(
            summary[
                "average_retrieval_recall"
            ]
        )
    )

    print(
        "平均倒数排名MRR："
        f"{summary['mean_reciprocal_rank']}"
    )

    print(
        "引用格式有效率："
        + format_percent(
            summary[
                "citation_validity_rate"
            ]
        )
    )

    print(
        "平均引用准确率："
        + format_percent(
            summary[
                "average_citation_precision"
            ]
        )
    )

    print(
        "平均引用召回率："
        + format_percent(
            summary[
                "average_citation_recall"
            ]
        )
    )

    print(
        "平均关键词覆盖率："
        + format_percent(
            summary[
                "average_keyword_coverage"
            ]
        )
    )

    print(
        "平均人工忠实度："
        f"{summary['average_faithfulness']}"
        "/4"
    )

    print(
        "平均人工完整度："
        f"{summary['average_completeness']}"
        "/4"
    )

    print(
        "平均端到端延迟："
        f"{summary['average_latency_ms']}ms"
    )


def main() -> None:
    """启动RAG评估管理程序。"""

    init_rag_eval_tables()

    while True:
        print("\n" + "=" * 70)
        print("ScholarFlow RAG评估系统")
        print("=" * 70)

        print("1. 创建或更新评估题")
        print("2. 查看评估题")
        print("3. 运行评估集")
        print("4. 人工评分")
        print("5. 查看汇总指标")
        print("0. 退出")

        choice = input(
            "\n请选择操作："
        ).strip()

        try:
            if choice == "1":
                create_eval_case_interactively()

            elif choice == "2":
                display_eval_cases()

            elif choice == "3":
                run_suite_interactively()

            elif choice == "4":
                review_answer_interactively()

            elif choice == "5":
                display_summary()

            elif choice == "0":
                print("评估程序已退出。")
                break

            else:
                print("请输入0到5之间的选项。")

        except Exception as error:
            print("\n操作失败：")

            print(
                f"错误类型："
                f"{type(error).__name__}"
            )

            print(
                f"错误信息：{error}"
            )


if __name__ == "__main__":
    main()