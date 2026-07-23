from __future__ import annotations

import os

import httpx
from dotenv import load_dotenv
from pydantic import ValidationError
from database.connection import init_database
from database.paper_repository import (
    count_papers,
    list_papers,
    upsert_verification_results,
)
from models import (
    Paper,
    PaperVerificationResult,
    StoredPaper,
)
from verification_service import verify_papers


OPENALEX_WORKS_URL = "https://api.openalex.org/works"


def search_papers(
    keyword: str,
    limit: int = 3,
) -> list[Paper]:
    """根据关键词从OpenAlex搜索论文。"""

    keyword = keyword.strip()

    if not keyword:
        raise ValueError("搜索关键词不能为空。")

    if limit < 1 or limit > 100:
        raise ValueError(
            "返回数量必须在1到100之间。"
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

    with httpx.Client(timeout=20.0) as client:
        response = client.get(
            OPENALEX_WORKS_URL,
            params=params,
        )

        response.raise_for_status()

    data = response.json()
    raw_results = data.get("results", [])

    papers: list[Paper] = []

    for item in raw_results:
        authorships = item.get(
            "authorships"
        ) or []

        authors: list[str] = []

        for authorship in authorships:
            author = (
                authorship.get("author")
                or {}
            )

            author_name = author.get(
                "display_name"
            )

            if author_name:
                authors.append(author_name)

        primary_location = (
            item.get("primary_location")
            or {}
        )

        source = (
            primary_location.get("source")
            or {}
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
                year=item.get(
                    "publication_year"
                ),
                journal=journal,
                doi=item.get("doi"),
                cited_by_count=(
                    item.get("cited_by_count")
                    or 0
                ),
            )

        except ValidationError as error:
            print(
                "\n发现无效论文数据，"
                "已跳过。"
            )
            print(error)
            continue

        papers.append(paper)

    return papers


def display_papers(
    papers: list[Paper],
) -> None:
    """显示OpenAlex搜索结果。"""

    if not papers:
        print("\n没有找到符合要求的论文。")
        return

    print(
        f"\nOpenAlex共返回"
        f"{len(papers)}篇论文："
    )

    for index, paper in enumerate(
        papers,
        start=1,
    ):
        print("\n" + "=" * 70)
        print(f"{index}. {paper.title}")
        print(
            f"作者："
            f"{paper.get_author_text()}"
        )
        print(
            f"年份："
            f"{paper.year or '未知'}"
        )
        print(
            f"期刊："
            f"{paper.journal or '未知'}"
        )
        print(
            f"DOI："
            f"{paper.doi or '暂无'}"
        )
        print(
            f"被引次数："
            f"{paper.cited_by_count}"
        )


def format_percentage(
    value: float | None,
) -> str:
    """把0到1之间的数字显示为百分比。"""

    if value is None:
        return "无法比较"

    return f"{value:.1%}"


def display_verification_results(
    results: list[PaperVerificationResult],
) -> None:
    """显示Crossref核验结果。"""

    status_names = {
        "verified": "已核验",
        "partially_verified": "部分匹配",
        "not_verified": "未核验",
        "no_doi": "没有DOI",
        "error": "核验错误",
    }

    print("\n")
    print("#" * 70)
    print("Crossref核验结果")
    print("#" * 70)

    for index, result in enumerate(
        results,
        start=1,
    ):
        paper = result.paper

        print("\n" + "-" * 70)
        print(f"{index}. {paper.title}")
        print(
            f"核验状态："
            f"{status_names[result.status]}"
        )

        print(
            f"DOI是否一致："
            f"{result.doi_matches}"
        )

        print(
            "题目相似度："
            f"{format_percentage(result.title_similarity)}"
        )

        print(
            f"年份是否一致："
            f"{result.year_matches}"
        )

        print(
            "作者重合度："
            f"{format_percentage(result.author_overlap)}"
        )

        if result.crossref_metadata:
            metadata = result.crossref_metadata

            print(
                f"Crossref题目："
                f"{metadata.title or '暂无'}"
            )

            print(
                f"Crossref年份："
                f"{metadata.year or '暂无'}"
            )

            print(
                f"Crossref期刊："
                f"{metadata.journal or '暂无'}"
            )

        print("说明：")

        for note in result.notes:
            print(f"  - {note}")

def display_stored_papers(
    stored_papers: list[StoredPaper],
) -> None:
    """显示已经保存到数据库中的论文。"""

    print("\n")
    print("#" * 70)
    print("数据库论文记录")
    print("#" * 70)

    if not stored_papers:
        print("\n数据库中还没有论文。")
        return

    for record in stored_papers:
        paper = record.paper

        print("\n" + "-" * 70)
        print(f"数据库 ID：{record.id}")
        print(f"题目：{paper.title}")
        print(
            f"作者：{paper.get_author_text()}"
        )
        print(
            f"年份：{paper.year or '未知'}"
        )
        print(
            f"DOI：{paper.doi or '暂无'}"
        )
        print(
            "核验状态："
            f"{record.verification_status}"
        )
        print(
            "创建时间："
            f"{record.created_at}"
        )
        print(
            "更新时间："
            f"{record.updated_at}"
        )
def main() -> None:
    """程序入口。"""

    load_dotenv()

    print("=" * 70)
    print("ScholarFlow 文献搜索与核验工具")
    print("=" * 70)

    keyword = input(
        "请输入英文检索关键词："
    )

    try:
        init_database()
        papers = search_papers(
            keyword=keyword,
            limit=3,
        )

        display_papers(papers)

        if not papers:
            return

        print("\n正在使用Crossref核验论文……")

        verification_results = verify_papers(
            papers
        )

        display_verification_results(
            verification_results
        )
        print("\n正在保存论文到 SQLite 数据库……")

        saved_ids = upsert_verification_results(
            verification_results
        )
        print(
            f"本次保存或更新了 "
            f"{len(saved_ids)} 篇论文。"
        )
        print(
            f"数据库当前共有 "
            f"{count_papers()} 篇论文。"
        )
        stored_papers = list_papers(
            limit=10
        )
        display_stored_papers(
            stored_papers
        )
     
    except ValueError as error:
        print(f"\n输入错误：{error}")

    except RuntimeError as error:
        print(f"\n配置错误：{error}")

    except httpx.TimeoutException:
        print("\n请求超时，请稍后重新运行。")

    except httpx.HTTPStatusError as error:
        print(
            "\nAPI请求失败，"
            f"状态码："
            f"{error.response.status_code}"
        )

    except httpx.RequestError as error:
        print(f"\n网络连接失败：{error}")


if __name__ == "__main__":
    main()