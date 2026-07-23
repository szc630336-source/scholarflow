from __future__ import annotations

from typing import Any

from database.connection import init_database
from database.paper_repository import (
    count_papers,
    delete_paper_by_id,
    get_paper_by_doi,
    get_paper_by_id,
    search_papers_in_database,
)


def count_library_tool() -> dict[str, int]:
    """
    返回当前文献库中的论文数量。

    这是一个只读工具。
    """

    init_database()

    return {
        "paper_count": count_papers(),
    }


def search_library_tool(
    keyword: str | None = None,
    verification_status: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    journal: str | None = None,
    has_doi: bool | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """
    搜索本地论文数据库。

    可以按关键词、核验状态、年份、
    期刊以及是否存在DOI进行筛选。
    """

    init_database()

    records = search_papers_in_database(
        keyword=keyword,
        verification_status=verification_status,
        year_from=year_from,
        year_to=year_to,
        journal=journal,
        has_doi=has_doi,
        limit=limit,
    )

    return [
        record.model_dump(
            mode="json"
        )
        for record in records
    ]


def get_paper_by_id_tool(
    paper_id: int,
) -> dict[str, Any] | None:
    """
    根据数据库ID读取一篇论文。
    """

    init_database()

    record = get_paper_by_id(
        paper_id
    )

    if record is None:
        return None

    return record.model_dump(
        mode="json"
    )


def get_paper_by_doi_tool(
    doi: str,
) -> dict[str, Any] | None:
    """
    根据DOI读取一篇论文。
    """

    init_database()

    record = get_paper_by_doi(
        doi
    )

    if record is None:
        return None

    return record.model_dump(
        mode="json"
    )

def prepare_delete_paper_tool(
    paper_id: int,
) -> dict[str, Any]:
    """
    查询待删除论文，但不执行删除。

    真正删除必须由应用层检查用户的明确确认。
    """

    init_database()

    if paper_id < 1:
        return {
            "found": False,
            "requires_confirmation": False,
            "paper_id": paper_id,
            "message": "数据库ID必须大于0。",
        }

    existing_record = get_paper_by_id(
        paper_id
    )

    if existing_record is None:
        return {
            "found": False,
            "requires_confirmation": False,
            "paper_id": paper_id,
            "message": "没有找到对应论文。",
        }

    paper = existing_record.paper

    return {
        "found": True,
        "requires_confirmation": True,
        "paper_id": paper_id,
        "title": paper.title,
        "doi": paper.doi,
        "message": (
            "论文已经找到，但尚未删除。"
            "必须由用户明确输入“确认删除”后才能执行。"
        ),
    }
def delete_paper_tool(
    paper_id: int,
    confirmed: bool = False,
) -> dict[str, Any]:
    """
    根据数据库ID删除论文。

    删除属于破坏性操作。
    只有confirmed为True时才允许执行。
    """

    init_database()

    if not confirmed:
        return {
            "deleted": False,
            "paper_id": paper_id,
            "message": (
                "删除操作尚未确认，"
                "没有修改数据库。"
            ),
        }

    existing_record = get_paper_by_id(
        paper_id
    )

    if existing_record is None:
        return {
            "deleted": False,
            "paper_id": paper_id,
            "message": "没有找到对应论文。",
        }

    deleted = delete_paper_by_id(
        paper_id
    )

    return {
        "deleted": deleted,
        "paper_id": paper_id,
        "title": existing_record.paper.title,
        "message": (
            "论文已删除。"
            if deleted
            else "论文删除失败。"
        ),
    }