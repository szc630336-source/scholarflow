from __future__ import annotations

import sqlite3
from typing import Any

from database.connection import init_database
from database_tools import (
    count_library_tool,
    delete_paper_tool,
    get_paper_by_id_tool,
    search_library_tool,
)


def parse_optional_int(
    value: str,
) -> int | None:
    """
    将可选文本转换为整数。

    输入为空时返回None。
    """

    cleaned_value = value.strip()

    if not cleaned_value:
        return None

    return int(cleaned_value)


def display_search_results(
    records: list[dict[str, Any]],
) -> None:
    """
    显示数据库搜索结果。
    """

    if not records:
        print("\n没有找到符合条件的论文。")
        return

    print(
        f"\n共找到 {len(records)} 篇论文："
    )

    for record in records:
        paper = record["paper"]
        authors = paper["authors"]

        if authors:
            author_text = ", ".join(
                authors[:5]
            )
        else:
            author_text = "未知作者"

        print("\n" + "-" * 70)
        print(
            f"数据库ID：{record['id']}"
        )
        print(
            f"题目：{paper['title']}"
        )
        print(
            f"作者：{author_text}"
        )
        print(
            f"年份："
            f"{paper['year'] or '未知'}"
        )
        print(
            f"期刊："
            f"{paper['journal'] or '未知'}"
        )
        print(
            f"DOI："
            f"{paper['doi'] or '暂无'}"
        )
        print(
            "核验状态："
            f"{record['verification_status']}"
        )


def run_search_demo() -> list[dict[str, Any]]:
    """
    获取用户筛选条件并查询数据库。
    """

    print("\n请输入搜索条件，直接回车表示不限制。")

    keyword = input(
        "关键词："
    ).strip() or None

    verification_status = input(
        "核验状态："
    ).strip() or None

    year_from = parse_optional_int(
        input("起始年份：")
    )

    year_to = parse_optional_int(
        input("结束年份：")
    )

    journal = input(
        "期刊名称："
    ).strip() or None

    has_doi_input = input(
        "是否必须有DOI？"
        "输入 y、n 或直接回车："
    ).strip().lower()

    if has_doi_input == "y":
        has_doi = True

    elif has_doi_input == "n":
        has_doi = False

    else:
        has_doi = None

    records = search_library_tool(
        keyword=keyword,
        verification_status=verification_status,
        year_from=year_from,
        year_to=year_to,
        journal=journal,
        has_doi=has_doi,
        limit=20,
    )

    display_search_results(records)

    return records


def run_detail_demo() -> None:
    """
    根据数据库ID查看论文详情。
    """

    paper_id_text = input(
        "\n请输入要查看的数据库ID，"
        "直接回车跳过："
    ).strip()

    if not paper_id_text:
        return

    paper_id = int(paper_id_text)

    record = get_paper_by_id_tool(
        paper_id
    )

    if record is None:
        print("\n没有找到对应论文。")
        return

    print("\n论文完整结构化信息：")
    print(record)


def run_delete_demo() -> None:
    """
    测试带人工确认的删除操作。
    """

    paper_id_text = input(
        "\n请输入要删除的数据库ID，"
        "直接回车跳过："
    ).strip()

    if not paper_id_text:
        return

    paper_id = int(paper_id_text)

    confirmation = input(
        "删除不可撤销。"
        "请输入 DELETE 确认删除："
    ).strip()

    confirmed = confirmation == "DELETE"

    result = delete_paper_tool(
        paper_id=paper_id,
        confirmed=confirmed,
    )

    print("\n删除结果：")
    print(result)


def main() -> None:
    """
    数据库CRUD测试入口。
    """

    print("=" * 70)
    print("ScholarFlow 数据库CRUD测试")
    print("=" * 70)

    try:
        init_database()

        count_result = count_library_tool()

        print(
            "\n数据库当前共有 "
            f"{count_result['paper_count']} 篇论文。"
        )

        run_search_demo()
        run_detail_demo()
        run_delete_demo()

        final_count = count_library_tool()

        print(
            "\n操作结束后，数据库共有 "
            f"{final_count['paper_count']} 篇论文。"
        )

    except ValueError as error:
        print(f"\n输入或查询条件错误：{error}")

    except sqlite3.Error as error:
        print(f"\n数据库操作失败：{error}")


if __name__ == "__main__":
    main()