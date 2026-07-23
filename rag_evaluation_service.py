from __future__ import annotations

import time
from typing import Any

from database.rag_eval_repository import (
    get_eval_case,
    get_eval_summary,
    get_rag_run,
    list_eval_cases,
    list_rag_run_sources,
    save_eval_result,
    save_rag_run,
    update_human_review,
)
from embedding_client import (
    get_embedding_settings,
)
from rag_service import (
    ask_rag_question,
)


DEFAULT_CANDIDATE_LIMIT = 20
DEFAULT_MAX_CONTEXT_CHARS = 14000


def run_logged_rag_question(
    question: str,
    document_id: int | None = None,
    top_k: int = 6,
    candidate_limit: int = (
        DEFAULT_CANDIDATE_LIMIT
    ),
    max_context_chars: int = (
        DEFAULT_MAX_CONTEXT_CHARS
    ),
) -> dict[str, Any]:
    """
    执行RAG问答，并保存运行时间、
    检索来源、回答和错误信息。
    """

    question = question.strip()

    if not question:
        raise ValueError(
            "问题不能为空。"
        )

    try:
        embedding_model = (
            get_embedding_settings()
            .model
        )

    except Exception:
        embedding_model = None

    start_time = time.perf_counter()

    try:
        result = ask_rag_question(
            question=question,
            document_id=document_id,
            top_k=top_k,
            candidate_limit=(
                candidate_limit
            ),
            max_context_chars=(
                max_context_chars
            ),
        )

    except Exception as error:
        latency_ms = (
            time.perf_counter()
            - start_time
        ) * 1000

        save_rag_run(
            question=question,
            document_id=document_id,
            top_k=top_k,
            candidate_limit=(
                candidate_limit
            ),
            max_context_chars=(
                max_context_chars
            ),
            embedding_model=(
                embedding_model
            ),
            latency_ms=latency_ms,
            result=None,
            error=error,
        )

        raise

    latency_ms = (
        time.perf_counter()
        - start_time
    ) * 1000

    run_id = save_rag_run(
        question=question,
        document_id=document_id,
        top_k=top_k,
        candidate_limit=candidate_limit,
        max_context_chars=(
            max_context_chars
        ),
        embedding_model=(
            embedding_model
        ),
        latency_ms=latency_ms,
        result=result,
        error=None,
    )

    result["rag_run_id"] = run_id
    result["latency_ms"] = round(
        latency_ms,
        2,
    )

    return result


def _source_pages(
    source: dict[str, Any],
) -> set[int]:
    """读取来源覆盖的真实页码集合。"""

    page_numbers = source.get(
        "page_numbers"
    )

    if isinstance(page_numbers, list):
        clean_pages = {
            int(page)
            for page in page_numbers
            if int(page) > 0
        }

        if clean_pages:
            return clean_pages

    start_page = int(
        source["start_page"]
    )

    end_page = int(
        source["end_page"]
    )

    return set(
        range(
            start_page,
            end_page + 1,
        )
    )


def _calculate_keyword_coverage(
    answer: str,
    expected_keywords: list[str],
) -> float | None:
    """计算期望关键词在答案中的覆盖率。"""

    if not expected_keywords:
        return None

    normalized_answer = (
        answer.casefold()
    )

    matched_count = sum(
        1
        for keyword in expected_keywords
        if keyword.casefold()
        in normalized_answer
    )

    return (
        matched_count
        / len(expected_keywords)
    )


def evaluate_rag_run(
    *,
    case_id: int,
    run_id: int,
) -> dict[str, Any]:
    """将一次RAG运行与黄金评估题对比。"""

    case = get_eval_case(
        case_id
    )

    if case is None:
        raise ValueError(
            "没有找到对应评估题。"
        )

    run = get_rag_run(
        run_id
    )

    if run is None:
        raise ValueError(
            "没有找到对应RAG运行记录。"
        )

    if not run["success"]:
        raise ValueError(
            "该RAG运行失败，无法计算质量指标。"
        )

    sources = list_rag_run_sources(
        run_id
    )

    expected_chunk_ids = set(
        case["expected_chunk_ids"]
    )

    expected_pages = set(
        case[
            "expected_page_numbers"
        ]
    )

    retrieval_hit: bool | None
    retrieval_recall: float | None
    reciprocal_rank: float | None
    citation_precision: float | None
    citation_recall: float | None

    retrieval_hit = None
    retrieval_recall = None
    reciprocal_rank = None
    citation_precision = None
    citation_recall = None

    cited_sources = [
        source
        for source in sources
        if source["cited"]
    ]

    # 优先使用黄金文本块ID评估。
    if expected_chunk_ids:
        retrieved_chunk_ids = {
            int(source["chunk_id"])
            for source in sources
        }

        hit_chunk_ids = (
            retrieved_chunk_ids
            & expected_chunk_ids
        )

        retrieval_hit = bool(
            hit_chunk_ids
        )

        retrieval_recall = (
            len(hit_chunk_ids)
            / len(expected_chunk_ids)
        )

        first_relevant_rank = next(
            (
                int(
                    source[
                        "rank_position"
                    ]
                )
                for source in sources
                if int(
                    source["chunk_id"]
                )
                in expected_chunk_ids
            ),
            None,
        )

        reciprocal_rank = (
            1.0
            / first_relevant_rank
            if first_relevant_rank
            is not None
            else 0.0
        )

        if cited_sources:
            relevant_cited_count = sum(
                1
                for source in cited_sources
                if int(
                    source["chunk_id"]
                )
                in expected_chunk_ids
            )

            citation_precision = (
                relevant_cited_count
                / len(cited_sources)
            )

        else:
            citation_precision = 0.0

        cited_chunk_ids = {
            int(source["chunk_id"])
            for source in cited_sources
        }

        citation_recall = (
            len(
                cited_chunk_ids
                & expected_chunk_ids
            )
            / len(expected_chunk_ids)
        )

    # 没有黄金chunk时，使用黄金页码评估。
    elif expected_pages:
        retrieved_pages: set[int] = (
            set()
        )

        for source in sources:
            retrieved_pages.update(
                _source_pages(source)
            )

        hit_pages = (
            retrieved_pages
            & expected_pages
        )

        retrieval_hit = bool(
            hit_pages
        )

        retrieval_recall = (
            len(hit_pages)
            / len(expected_pages)
        )

        first_relevant_rank = next(
            (
                int(
                    source[
                        "rank_position"
                    ]
                )
                for source in sources
                if (
                    _source_pages(source)
                    & expected_pages
                )
            ),
            None,
        )

        reciprocal_rank = (
            1.0
            / first_relevant_rank
            if first_relevant_rank
            is not None
            else 0.0
        )

        if cited_sources:
            relevant_cited_count = sum(
                1
                for source in cited_sources
                if (
                    _source_pages(source)
                    & expected_pages
                )
            )

            citation_precision = (
                relevant_cited_count
                / len(cited_sources)
            )

        else:
            citation_precision = 0.0

        cited_pages: set[int] = set()

        for source in cited_sources:
            cited_pages.update(
                _source_pages(source)
            )

        citation_recall = (
            len(
                cited_pages
                & expected_pages
            )
            / len(expected_pages)
        )

    citation_validity = run[
        "citation_validation_passed"
    ]

    answer_text = str(
        run.get(
            "answer_text",
            "",
        )
    )

    keyword_coverage = (
        _calculate_keyword_coverage(
            answer=answer_text,
            expected_keywords=(
                case[
                    "expected_keywords"
                ]
            ),
        )
    )

    result_id = save_eval_result(
        case_id=case_id,
        run_id=run_id,
        retrieval_hit=retrieval_hit,
        retrieval_recall=(
            retrieval_recall
        ),
        reciprocal_rank=(
            reciprocal_rank
        ),
        citation_validity=(
            citation_validity
        ),
        citation_precision=(
            citation_precision
        ),
        citation_recall=(
            citation_recall
        ),
        keyword_coverage=(
            keyword_coverage
        ),
    )

    return {
        "result_id": result_id,
        "case_id": case_id,
        "case_name": case["name"],
        "run_id": run_id,
        "question": case["question"],
        "retrieval_hit": (
            retrieval_hit
        ),
        "retrieval_recall": (
            retrieval_recall
        ),
        "reciprocal_rank": (
            reciprocal_rank
        ),
        "citation_validity": (
            citation_validity
        ),
        "citation_precision": (
            citation_precision
        ),
        "citation_recall": (
            citation_recall
        ),
        "keyword_coverage": (
            keyword_coverage
        ),
        "latency_ms": (
            run["latency_ms"]
        ),
        "answer_model": (
            run["answer_model"]
        ),
    }


def run_eval_case(
    case_id: int,
) -> dict[str, Any]:
    """执行一条评估题并计算指标。"""

    case = get_eval_case(
        case_id
    )

    if case is None:
        raise ValueError(
            "没有找到对应评估题。"
        )

    rag_result = (
        run_logged_rag_question(
            question=case["question"],
            document_id=(
                case["document_id"]
            ),
            top_k=case["top_k"],
            candidate_limit=20,
            max_context_chars=14000,
        )
    )

    run_id = int(
        rag_result["rag_run_id"]
    )

    metrics = evaluate_rag_run(
        case_id=case_id,
        run_id=run_id,
    )

    metrics["answer"] = (
        rag_result["answer"]
    )

    return metrics


def run_active_eval_suite(
    maximum_cases: int | None = None,
) -> list[dict[str, Any]]:
    """依次运行全部启用的评估题。"""

    cases = list_eval_cases(
        active_only=True
    )

    if maximum_cases is not None:
        if maximum_cases < 1:
            raise ValueError(
                "maximum_cases必须大于0。"
            )

        cases = cases[
            :maximum_cases
        ]

    results: list[
        dict[str, Any]
    ] = []

    for index, case in enumerate(
        cases,
        start=1,
    ):
        print(
            "\n" + "=" * 70
        )

        print(
            f"运行评估题"
            f"{index}/{len(cases)}："
            f"{case['name']}"
        )

        print("=" * 70)

        try:
            result = run_eval_case(
                int(case["id"])
            )

            result["success"] = True

        except Exception as error:
            result = {
                "success": False,
                "case_id": case["id"],
                "case_name": (
                    case["name"]
                ),
                "error_type": (
                    type(error).__name__
                ),
                "error_message": (
                    str(error)
                ),
            }

        results.append(
            result
        )

    return results


def submit_human_review(
    *,
    result_id: int,
    faithfulness: int,
    completeness: int,
    notes: str | None = None,
) -> None:
    """提交人工答案评分。"""

    update_human_review(
        result_id=result_id,
        faithfulness=faithfulness,
        completeness=completeness,
        notes=notes,
    )


def get_rag_eval_summary() -> dict[str, Any]:
    """取得评估集汇总指标。"""

    return get_eval_summary()