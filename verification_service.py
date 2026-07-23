from __future__ import annotations

import html
import re
from difflib import SequenceMatcher

import httpx

from crossref_tool import normalize_doi, verify_doi_with_crossref
from models import Paper, PaperVerificationResult


def normalize_text(text: str | None) -> str:
    """
    对题目等文本进行标准化。

    处理内容：
    1. HTML实体；
    2. HTML标签；
    3. 大小写；
    4. 标点符号；
    5. 多余空格。
    """

    if not text:
        return ""

    cleaned_text = html.unescape(text)

    # 删除可能存在的HTML标签
    cleaned_text = re.sub(
        r"<[^>]+>",
        " ",
        cleaned_text,
    )

    # casefold比lower更适合文本标准化
    cleaned_text = cleaned_text.casefold()

    # 将标点替换为空格
    cleaned_text = re.sub(
        r"[^\w\s]",
        " ",
        cleaned_text,
    )

    # 合并重复空格
    cleaned_text = " ".join(
        cleaned_text.split()
    )

    return cleaned_text


def calculate_title_similarity(
    openalex_title: str | None,
    crossref_title: str | None,
) -> float | None:
    """计算两个论文题目的相似度。"""

    title1 = normalize_text(openalex_title)
    title2 = normalize_text(crossref_title)

    if not title1 or not title2:
        return None

    similarity = SequenceMatcher(
        None,
        title1,
        title2,
    ).ratio()

    return round(similarity, 4)


def extract_family_names(
    authors: list[str],
) -> set[str]:
    """
    提取作者姓名的最后一个单词。

    这是一个基础作者匹配方法，
    后续可以进一步处理缩写和中英文姓名顺序。
    """

    family_names: set[str] = set()

    for author in authors:
        normalized_name = normalize_text(author)
        name_parts = normalized_name.split()

        if name_parts:
            family_names.add(name_parts[-1])

    return family_names


def calculate_author_overlap(
    openalex_authors: list[str],
    crossref_authors: list[str],
) -> float | None:
    """
    使用Jaccard相似度比较作者集合。

    交集数量 ÷ 并集数量
    """

    author_set1 = extract_family_names(
        openalex_authors
    )

    author_set2 = extract_family_names(
        crossref_authors
    )

    if not author_set1 or not author_set2:
        return None

    intersection = author_set1.intersection(
        author_set2
    )

    union = author_set1.union(
        author_set2
    )

    overlap = len(intersection) / len(union)

    return round(overlap, 4)


def verify_paper(
    paper: Paper,
) -> PaperVerificationResult:
    """
    使用Crossref核验一篇OpenAlex论文。
    """

    if not paper.doi:
        return PaperVerificationResult(
            paper=paper,
            status="no_doi",
            notes=[
                "OpenAlex没有提供DOI，暂时无法通过Crossref核验。"
            ],
        )

    try:
        doi_result = verify_doi_with_crossref(
            paper.doi
        )

    except httpx.HTTPError as error:
        return PaperVerificationResult(
            paper=paper,
            status="error",
            notes=[
                f"Crossref网络请求失败：{error}"
            ],
        )

    if (
        not doi_result.found_in_crossref
        or doi_result.metadata is None
    ):
        return PaperVerificationResult(
            paper=paper,
            status="not_verified",
            notes=[
                doi_result.error_message
                or "Crossref没有返回对应元数据。"
            ],
        )

    metadata = doi_result.metadata

    openalex_doi = normalize_doi(
        paper.doi
    )

    crossref_doi = normalize_doi(
        metadata.doi
    )

    doi_matches = (
        openalex_doi is not None
        and crossref_doi is not None
        and openalex_doi == crossref_doi
    )

    title_similarity = calculate_title_similarity(
        paper.title,
        metadata.title,
    )

    if paper.year is None or metadata.year is None:
        year_matches = None
    else:
        year_matches = (
            paper.year == metadata.year
        )

    author_overlap = calculate_author_overlap(
        paper.authors,
        metadata.authors,
    )

    notes: list[str] = []

    if doi_matches:
        notes.append("DOI一致。")
    else:
        notes.append("DOI不一致。")

    if title_similarity is None:
        notes.append("缺少题目信息，无法比较。")
    elif title_similarity >= 0.9:
        notes.append("题目高度一致。")
    elif title_similarity >= 0.75:
        notes.append("题目基本一致，但存在差异。")
    else:
        notes.append("题目相似度较低。")

    if year_matches is True:
        notes.append("出版年份一致。")
    elif year_matches is False:
        notes.append("出版年份不一致。")
    else:
        notes.append("至少一个数据源缺少年份。")

    if author_overlap is None:
        notes.append("缺少作者信息，无法比较。")
    elif author_overlap >= 0.5:
        notes.append("主要作者基本一致。")
    else:
        notes.append("作者匹配程度较低。")

    title_is_reliable = (
        title_similarity is not None
        and title_similarity >= 0.9
    )

    year_is_acceptable = (
        year_matches is True
        or year_matches is None
    )

    authors_are_acceptable = (
        author_overlap is None
        or author_overlap >= 0.5
    )

    if (
        doi_matches
        and title_is_reliable
        and year_is_acceptable
        and authors_are_acceptable
    ):
        status = "verified"
    else:
        status = "partially_verified"

    return PaperVerificationResult(
        paper=paper,
        status=status,
        doi_matches=doi_matches,
        title_similarity=title_similarity,
        year_matches=year_matches,
        author_overlap=author_overlap,
        crossref_metadata=metadata,
        notes=notes,
    )


def verify_papers(
    papers: list[Paper],
) -> list[PaperVerificationResult]:
    """依次核验多篇论文。"""

    results: list[PaperVerificationResult] = []

    for paper in papers:
        result = verify_paper(paper)
        results.append(result)

    return results