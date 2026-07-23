from __future__ import annotations

import json
import sqlite3
from contextlib import closing

from crossref_tool import normalize_doi
from database.connection import get_connection
from models import (
    Paper,
    PaperVerificationResult,
    StoredPaper,
)


VERIFICATION_STATUSES = {
    "verified",
    "partially_verified",
    "not_verified",
    "no_doi",
    "error",
}


UPSERT_PAPER_SQL = """
INSERT INTO papers (
    openalex_id,
    title,
    authors_json,
    publication_year,
    journal,
    doi,
    cited_by_count,
    verification_status,
    doi_matches,
    title_similarity,
    year_matches,
    author_overlap,
    crossref_title,
    crossref_year,
    crossref_journal
)
VALUES (
    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
)
ON CONFLICT DO UPDATE SET
    openalex_id = COALESCE(
        excluded.openalex_id,
        papers.openalex_id
    ),

    title = excluded.title,

    authors_json = excluded.authors_json,

    publication_year = excluded.publication_year,

    journal = excluded.journal,

    doi = COALESCE(
        excluded.doi,
        papers.doi
    ),

    cited_by_count = excluded.cited_by_count,

    verification_status = excluded.verification_status,

    doi_matches = excluded.doi_matches,

    title_similarity = excluded.title_similarity,

    year_matches = excluded.year_matches,

    author_overlap = excluded.author_overlap,

    crossref_title = COALESCE(
        excluded.crossref_title,
        papers.crossref_title
    ),

    crossref_year = COALESCE(
        excluded.crossref_year,
        papers.crossref_year
    ),

    crossref_journal = COALESCE(
        excluded.crossref_journal,
        papers.crossref_journal
    ),

    updated_at = CURRENT_TIMESTAMP;
"""


def bool_to_database(
    value: bool | None,
) -> int | None:
    """
    将Python布尔值转换成SQLite整数。

    True  -> 1
    False -> 0
    None  -> NULL
    """

    if value is None:
        return None

    return int(value)


def database_to_bool(
    value: int | None,
) -> bool | None:
    """
    将SQLite整数转换成Python布尔值。
    """

    if value is None:
        return None

    return bool(value)


def serialize_authors(
    authors: list[str],
) -> str:
    """
    将作者列表序列化为JSON字符串。
    """

    return json.dumps(
        authors,
        ensure_ascii=False,
    )


def deserialize_authors(
    authors_json: str,
) -> list[str]:
    """
    将JSON字符串还原为作者列表。
    """

    try:
        authors = json.loads(authors_json)

    except json.JSONDecodeError:
        return []

    if not isinstance(authors, list):
        return []

    return [
        str(author)
        for author in authors
        if author
    ]


def find_paper_id(
    connection: sqlite3.Connection,
    doi: str | None,
    openalex_id: str | None,
) -> int | None:
    """
    根据DOI或OpenAlex ID查找论文主键。

    优先使用DOI查询。
    """

    if doi:
        row = connection.execute(
            """
            SELECT id
            FROM papers
            WHERE doi = ?;
            """,
            (doi,),
        ).fetchone()

        if row:
            return int(row["id"])

    if openalex_id:
        row = connection.execute(
            """
            SELECT id
            FROM papers
            WHERE openalex_id = ?;
            """,
            (openalex_id,),
        ).fetchone()

        if row:
            return int(row["id"])

    return None


def upsert_verification_result(
    connection: sqlite3.Connection,
    result: PaperVerificationResult,
) -> int:
    """
    插入或更新一条论文核验记录。

    Returns:
        数据库中的论文主键ID。
    """

    paper = result.paper

    normalized_doi = normalize_doi(
        paper.doi
    )

    if not normalized_doi and not paper.openalex_id:
        raise ValueError(
            "论文必须至少包含DOI或OpenAlex ID。"
        )

    metadata = result.crossref_metadata

    crossref_title = (
        metadata.title
        if metadata
        else None
    )

    crossref_year = (
        metadata.year
        if metadata
        else None
    )

    crossref_journal = (
        metadata.journal
        if metadata
        else None
    )

    parameters = (
        paper.openalex_id,
        paper.title,
        serialize_authors(paper.authors),
        paper.year,
        paper.journal,
        normalized_doi,
        paper.cited_by_count,
        result.status,
        bool_to_database(result.doi_matches),
        result.title_similarity,
        bool_to_database(result.year_matches),
        result.author_overlap,
        crossref_title,
        crossref_year,
        crossref_journal,
    )

    connection.execute(
        UPSERT_PAPER_SQL,
        parameters,
    )

    paper_id = find_paper_id(
        connection=connection,
        doi=normalized_doi,
        openalex_id=paper.openalex_id,
    )

    if paper_id is None:
        raise RuntimeError(
            "论文写入后没有找到对应的数据库记录。"
        )

    return paper_id


def upsert_verification_results(
    results: list[PaperVerificationResult],
) -> list[int]:
    """
    批量插入或更新论文核验结果。

    所有操作位于同一个事务中。
    """

    saved_ids: list[int] = []

    with closing(get_connection()) as connection:
        try:
            for result in results:
                paper_id = upsert_verification_result(
                    connection=connection,
                    result=result,
                )

                saved_ids.append(paper_id)

            connection.commit()

        except Exception:
            connection.rollback()
            raise

    return saved_ids


def row_to_stored_paper(
    row: sqlite3.Row,
) -> StoredPaper:
    """
    将SQLite查询结果转换成StoredPaper对象。
    """

    paper = Paper(
        openalex_id=row["openalex_id"],
        title=row["title"],
        authors=deserialize_authors(
            row["authors_json"]
        ),
        year=row["publication_year"],
        journal=row["journal"],
        doi=row["doi"],
        cited_by_count=row["cited_by_count"],
    )

    return StoredPaper(
        id=row["id"],
        paper=paper,
        verification_status=(
            row["verification_status"]
        ),
        doi_matches=database_to_bool(
            row["doi_matches"]
        ),
        title_similarity=row["title_similarity"],
        year_matches=database_to_bool(
            row["year_matches"]
        ),
        author_overlap=row["author_overlap"],
        crossref_title=row["crossref_title"],
        crossref_year=row["crossref_year"],
        crossref_journal=row["crossref_journal"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def count_papers() -> int:
    """
    统计数据库中的论文总数。
    """

    with closing(get_connection()) as connection:
        row = connection.execute(
            """
            SELECT COUNT(*) AS paper_count
            FROM papers;
            """
        ).fetchone()

    return int(row["paper_count"])


def list_papers(
    limit: int = 20,
) -> list[StoredPaper]:
    """
    按更新时间倒序查询论文。
    """

    if limit < 1 or limit > 1000:
        raise ValueError(
            "查询数量必须在1到1000之间。"
        )

    with closing(get_connection()) as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM papers
            ORDER BY updated_at DESC, id DESC
            LIMIT ?;
            """,
            (limit,),
        ).fetchall()

    return [
        row_to_stored_paper(row)
        for row in rows
    ]


def get_paper_by_id(
    paper_id: int,
) -> StoredPaper | None:
    """
    根据数据库主键ID查询论文。
    """

    if paper_id < 1:
        return None

    with closing(get_connection()) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM papers
            WHERE id = ?;
            """,
            (paper_id,),
        ).fetchone()

    if row is None:
        return None

    return row_to_stored_paper(row)


def get_paper_by_doi(
    doi: str,
) -> StoredPaper | None:
    """
    根据DOI查询论文。
    """

    normalized_doi = normalize_doi(doi)

    if normalized_doi is None:
        return None

    with closing(get_connection()) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM papers
            WHERE doi = ?;
            """,
            (normalized_doi,),
        ).fetchone()

    if row is None:
        return None

    return row_to_stored_paper(row)


def search_papers_in_database(
    keyword: str | None = None,
    verification_status: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    journal: str | None = None,
    has_doi: bool | None = None,
    limit: int = 20,
) -> list[StoredPaper]:
    """
    使用多个可选条件搜索数据库中的论文。

    Args:
        keyword:
            在题目、作者、期刊和DOI中搜索。

        verification_status:
            按核验状态筛选。

        year_from:
            最早出版年份。

        year_to:
            最晚出版年份。

        journal:
            按期刊名称模糊筛选。

        has_doi:
            True只查询有DOI的论文；
            False只查询没有DOI的论文；
            None不限制。

        limit:
            最大返回数量。
    """

    if limit < 1 or limit > 1000:
        raise ValueError(
            "查询数量必须在1到1000之间。"
        )

    if (
        verification_status is not None
        and verification_status not in VERIFICATION_STATUSES
    ):
        raise ValueError(
            "无效的核验状态。"
        )

    if year_from is not None and year_from < 1600:
        raise ValueError(
            "起始年份不能小于1600。"
        )

    if year_to is not None and year_to > 2100:
        raise ValueError(
            "结束年份不能大于2100。"
        )

    if (
        year_from is not None
        and year_to is not None
        and year_from > year_to
    ):
        raise ValueError(
            "起始年份不能大于结束年份。"
        )

    sql = """
    SELECT *
    FROM papers
    WHERE 1 = 1
    """

    parameters: list[
        str | int | float
    ] = []

    if keyword and keyword.strip():
        keyword_pattern = (
            f"%{keyword.strip().casefold()}%"
        )

        sql += """
        AND (
            LOWER(title) LIKE ?
            OR LOWER(authors_json) LIKE ?
            OR LOWER(COALESCE(journal, '')) LIKE ?
            OR LOWER(COALESCE(doi, '')) LIKE ?
        )
        """

        parameters.extend(
            [
                keyword_pattern,
                keyword_pattern,
                keyword_pattern,
                keyword_pattern,
            ]
        )

    if verification_status:
        sql += """
        AND verification_status = ?
        """

        parameters.append(
            verification_status
        )

    if year_from is not None:
        sql += """
        AND publication_year >= ?
        """

        parameters.append(year_from)

    if year_to is not None:
        sql += """
        AND publication_year <= ?
        """

        parameters.append(year_to)

    if journal and journal.strip():
        journal_pattern = (
            f"%{journal.strip().casefold()}%"
        )

        sql += """
        AND LOWER(COALESCE(journal, '')) LIKE ?
        """

        parameters.append(
            journal_pattern
        )

    if has_doi is True:
        sql += """
        AND doi IS NOT NULL
        AND TRIM(doi) <> ''
        """

    elif has_doi is False:
        sql += """
        AND (
            doi IS NULL
            OR TRIM(doi) = ''
        )
        """

    sql += """
    ORDER BY updated_at DESC, id DESC
    LIMIT ?;
    """

    parameters.append(limit)

    with closing(get_connection()) as connection:
        rows = connection.execute(
            sql,
            parameters,
        ).fetchall()

    return [
        row_to_stored_paper(row)
        for row in rows
    ]


def delete_paper_by_id(
    paper_id: int,
) -> bool:
    """
    根据数据库ID删除论文。

    Returns:
        True表示成功删除；
        False表示没有找到该论文。
    """

    if paper_id < 1:
        return False

    with closing(get_connection()) as connection:
        try:
            cursor = connection.execute(
                """
                DELETE FROM papers
                WHERE id = ?;
                """,
                (paper_id,),
            )

            connection.commit()

        except Exception:
            connection.rollback()
            raise

    return cursor.rowcount > 0


def delete_paper_by_doi(
    doi: str,
) -> bool:
    """
    根据DOI删除论文。
    """

    normalized_doi = normalize_doi(doi)

    if normalized_doi is None:
        return False

    with closing(get_connection()) as connection:
        try:
            cursor = connection.execute(
                """
                DELETE FROM papers
                WHERE doi = ?;
                """,
                (normalized_doi,),
            )

            connection.commit()

        except Exception:
            connection.rollback()
            raise

    return cursor.rowcount > 0