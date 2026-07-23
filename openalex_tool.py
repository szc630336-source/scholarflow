from __future__ import annotations

import os

import httpx
from dotenv import load_dotenv
from pydantic import ValidationError

from models import Paper


OPENALEX_WORKS_URL = "https://api.openalex.org/works"


def search_papers(
    keyword: str,
    limit: int = 5,
) -> list[Paper]:
    """
    根据关键词从OpenAlex在线搜索论文。

    Args:
        keyword: 英文学术检索关键词。
        limit: 最多返回的论文数量。

    Returns:
        经过Pydantic验证的Paper对象列表。
    """

    load_dotenv()

    keyword = keyword.strip()

    if not keyword:
        raise ValueError("文献检索关键词不能为空。")

    if limit < 1 or limit > 10:
        raise ValueError(
            "在线文献搜索数量必须在1到10之间。"
        )

    api_key = os.getenv(
        "OPENALEX_API_KEY",
        "",
    ).strip()

    if not api_key:
        raise RuntimeError(
            "没有读取到OPENALEX_API_KEY，"
            "请检查.env文件。"
        )

    params = {
        "api_key": api_key,
        "search": keyword,
        "per_page": limit,
        "sort": "relevance_score:desc",
        "select": (
            "id,display_name,publication_year,doi,"
            "cited_by_count,authorships,primary_location"
        ),
    }

    with httpx.Client(timeout=30.0) as client:
        response = client.get(
            OPENALEX_WORKS_URL,
            params=params,
        )

        response.raise_for_status()

    response_data = response.json()
    raw_results = response_data.get("results", [])

    papers: list[Paper] = []

    for item in raw_results:
        authorships = item.get("authorships") or []
        authors: list[str] = []

        for authorship in authorships:
            author = authorship.get("author") or {}
            author_name = author.get("display_name")

            if author_name:
                authors.append(author_name)

        primary_location = (
            item.get("primary_location") or {}
        )

        source = (
            primary_location.get("source") or {}
        )

        journal = source.get("display_name")

        try:
            paper = Paper(
                openalex_id=item.get("id"),
                title=(
                    item.get("display_name")
                    or "无标题"
                ),
                authors=authors,
                year=item.get("publication_year"),
                journal=journal,
                doi=item.get("doi"),
                cited_by_count=(
                    item.get("cited_by_count")
                    or 0
                ),
            )

        except ValidationError:
            # 单条数据不符合Paper模型时跳过，
            # 避免整个搜索任务失败。
            continue

        papers.append(paper)

    return papers