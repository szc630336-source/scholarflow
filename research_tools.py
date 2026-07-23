from __future__ import annotations

from collections import Counter
from typing import Any

from database.connection import init_database
from database.paper_repository import (
    upsert_verification_results,
)
from openalex_tool import search_papers
from verification_service import verify_papers


def search_verify_save_papers_tool(
    keyword: str,
    limit: int = 5,
) -> dict[str, Any]:
    """
    在线搜索论文、使用Crossref核验，并保存到SQLite。

    这是供Agent使用的高层确定性工作流。

    Args:
        keyword:
            英文学术检索关键词。

        limit:
            搜索论文数量，范围为1到10。

    Returns:
        包含搜索数量、核验状态、数据库ID和论文信息的字典。
    """

    keyword = keyword.strip()

    if not keyword:
        raise ValueError("文献检索关键词不能为空。")

    if limit < 1 or limit > 10:
        raise ValueError(
            "搜索数量必须在1到10之间。"
        )

    init_database()

    # 第一步：OpenAlex搜索
    papers = search_papers(
        keyword=keyword,
        limit=limit,
    )

    if not papers:
        return {
            "keyword": keyword,
            "searched_count": 0,
            "saved_count": 0,
            "status_counts": {},
            "papers": [],
            "message": "OpenAlex没有返回符合条件的论文。",
        }

    # 第二步：Crossref核验
    verification_results = verify_papers(
        papers
    )

    # 第三步：SQLite Upsert
    saved_ids = upsert_verification_results(
        verification_results
    )

    status_counter = Counter(
        result.status
        for result in verification_results
    )

    result_items: list[dict[str, Any]] = []

    for database_id, result in zip(
        saved_ids,
        verification_results,
        strict=True,
    ):
        paper = result.paper
        metadata = result.crossref_metadata

        result_items.append(
            {
                "database_id": database_id,
                "title": paper.title,
                "authors": paper.authors,
                "year": paper.year,
                "journal": paper.journal,
                "doi": paper.doi,
                "openalex_id": paper.openalex_id,
                "cited_by_count": paper.cited_by_count,
                "verification_status": result.status,
                "doi_matches": result.doi_matches,
                "title_similarity": result.title_similarity,
                "year_matches": result.year_matches,
                "author_overlap": result.author_overlap,
                "crossref_title": (
                    metadata.title
                    if metadata
                    else None
                ),
                "crossref_year": (
                    metadata.year
                    if metadata
                    else None
                ),
                "crossref_journal": (
                    metadata.journal
                    if metadata
                    else None
                ),
                "notes": result.notes,
            }
        )

    return {
        "keyword": keyword,
        "searched_count": len(papers),
        "saved_count": len(saved_ids),
        "status_counts": dict(status_counter),
        "papers": result_items,
        "message": (
            f"搜索到{len(papers)}篇论文，"
            f"核验后保存或更新了{len(saved_ids)}篇。"
        ),
    }