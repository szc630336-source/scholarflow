from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

import httpx

from models import CrossrefMetadata, DoiVerificationResult


CROSSREF_WORKS_URL = "https://api.crossref.org/works"


def normalize_doi(doi: str | None) -> str | None:
    """
    将不同格式的 DOI 清洗成标准形式。

    示例：
        https://doi.org/10.1016/example
        doi:10.1016/example
        10.1016/example

    都会被整理为：
        10.1016/example
    """

    if doi is None:
        return None

    cleaned_doi = doi.strip()

    if not cleaned_doi:
        return None

    prefixes = (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi:",
    )

    lower_doi = cleaned_doi.lower()

    for prefix in prefixes:
        if lower_doi.startswith(prefix):
            cleaned_doi = cleaned_doi[len(prefix):].strip()
            break

    cleaned_doi = cleaned_doi.lower()

    # 这里只进行基础格式检查
    if not cleaned_doi.startswith("10."):
        return None

    if "/" not in cleaned_doi:
        return None

    return cleaned_doi


def get_first_text(
    data: dict[str, Any],
    field_name: str,
) -> str | None:
    """
    获取 Crossref 列表字段中的第一个字符串。

    Crossref 的 title 和 container-title
    通常以列表形式返回。
    """

    values = data.get(field_name) or []

    if not values:
        return None

    first_value = values[0]

    if not isinstance(first_value, str):
        return None

    cleaned_value = first_value.strip()

    return cleaned_value or None


def extract_crossref_authors(
    data: dict[str, Any],
) -> list[str]:
    """从 Crossref 数据中提取作者姓名。"""

    raw_authors = data.get("author") or []
    authors: list[str] = []

    for raw_author in raw_authors:
        given_name = raw_author.get("given") or ""
        family_name = raw_author.get("family") or ""

        full_name = f"{given_name} {family_name}".strip()

        if full_name:
            authors.append(full_name)

    return authors


def extract_crossref_year(
    data: dict[str, Any],
) -> int | None:
    """
    按优先顺序提取论文年份。

    优先顺序：
        1. 纸质出版时间
        2. 在线出版时间
        3. Crossref issued 时间
    """

    date_fields = (
        "published-print",
        "published-online",
        "issued",
    )

    for field_name in date_fields:
        date_data = data.get(field_name) or {}
        date_parts = date_data.get("date-parts") or []

        if not date_parts:
            continue

        first_date = date_parts[0]

        if not first_date:
            continue

        year = first_date[0]

        if isinstance(year, int):
            return year

    return None


def verify_doi_with_crossref(
    doi: str | None,
) -> DoiVerificationResult:
    """
    使用 Crossref 核验 DOI，并返回结构化结果。
    """

    input_doi = doi or ""
    normalized_doi = normalize_doi(doi)

    if normalized_doi is None:
        return DoiVerificationResult(
            input_doi=input_doi,
            normalized_doi=None,
            found_in_crossref=False,
            error_message="DOI 为空或格式不符合基础要求。",
        )

    mailto = os.getenv(
        "CROSSREF_MAILTO",
        "",
    ).strip()

    if not mailto:
        raise RuntimeError(
            "没有读取到 CROSSREF_MAILTO，"
            "请检查 .env 文件。"
        )

    # DOI 中包含斜杠等字符，需要编码后放进 URL
    encoded_doi = quote(
        normalized_doi,
        safe="",
    )

    request_url = (
        f"{CROSSREF_WORKS_URL}/{encoded_doi}"
    )

    params = {
        "mailto": mailto,
    }

    headers = {
        "User-Agent": (
            f"ScholarFlow/0.1 "
            f"(mailto:{mailto})"
        ),
    }

    with httpx.Client(timeout=20.0) as client:
        response = client.get(
            request_url,
            params=params,
            headers=headers,
        )

    # 404 是正常的业务结果：
    # 表示 Crossref 中没有找到这条记录
    if response.status_code == 404:
        return DoiVerificationResult(
            input_doi=input_doi,
            normalized_doi=normalized_doi,
            found_in_crossref=False,
            error_message="Crossref 中没有找到该 DOI。",
        )

    # 其他 4xx 或 5xx 错误交给异常处理
    response.raise_for_status()

    response_data = response.json()
    message = response_data.get("message") or {}

    crossref_doi = (
        message.get("DOI")
        or normalized_doi
    )

    metadata = CrossrefMetadata(
        doi=crossref_doi.lower(),
        title=get_first_text(
            message,
            "title",
        ),
        authors=extract_crossref_authors(
            message,
        ),
        year=extract_crossref_year(
            message,
        ),
        journal=get_first_text(
            message,
            "container-title",
        ),
        publisher=message.get("publisher"),
        work_type=message.get("type"),
    )

    return DoiVerificationResult(
        input_doi=input_doi,
        normalized_doi=normalized_doi,
        found_in_crossref=True,
        metadata=metadata,
        error_message=None,
    )