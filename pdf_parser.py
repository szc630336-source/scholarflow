from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf

from pdf_models import (
    ParsedPdfDocument,
    PdfPageData,
    PdfSectionData,
)


DOI_PATTERN = re.compile(
    r"10\.\d{4,9}/[^\s\"<>]+",
    flags=re.IGNORECASE,
)

NUMBERED_HEADING_PATTERN = re.compile(
    r"^(?:"
    r"\d+(?:\.\d+){0,5}"
    r"|"
    r"[IVXLC]+"
    r")[.)]?\s+\S+",
    flags=re.IGNORECASE,
)

COMMON_HEADINGS = {
    "abstract",
    "introduction",
    "background",
    "literature review",
    "related work",
    "method",
    "methods",
    "methodology",
    "materials and methods",
    "data",
    "results",
    "findings",
    "discussion",
    "conclusion",
    "conclusions",
    "limitations",
    "references",
    "bibliography",
    "acknowledgement",
    "acknowledgements",
    "acknowledgment",
    "acknowledgments",
    "appendix",
    "摘要",
    "引言",
    "背景",
    "文献综述",
    "相关研究",
    "研究方法",
    "方法",
    "数据",
    "结果",
    "讨论",
    "结论",
    "研究局限",
    "参考文献",
    "致谢",
    "附录",
}

MIN_EXTRACTED_CHARACTERS = 40


def calculate_sha256(
    file_path: str | Path,
) -> str:
    """计算文件SHA-256摘要。"""

    path = Path(file_path)

    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            data = file.read(
                1024 * 1024
            )

            if not data:
                break

            sha256.update(data)

    return sha256.hexdigest()


def clean_inline_text(
    text: str,
) -> str:
    """清理一行中的多余空格和软连字符。"""

    text = text.replace(
        "\u00ad",
        "",
    )

    text = text.replace(
        "\u00a0",
        " ",
    )

    return " ".join(
        text.split()
    ).strip()


def normalize_page_text(
    text: str,
) -> str:
    """
    清理页面正文。

    保留换行，以便后续进行段落和分块处理。
    """

    text = text.replace(
        "\r\n",
        "\n",
    )

    text = text.replace(
        "\r",
        "\n",
    )

    text = text.replace(
        "\u00ad",
        "",
    )

    text = text.replace(
        "\u00a0",
        " ",
    )

    cleaned_lines: list[str] = []

    previous_blank = False

    for raw_line in text.splitlines():
        line = re.sub(
            r"[ \t]+",
            " ",
            raw_line,
        ).strip()

        if not line:
            if not previous_blank:
                cleaned_lines.append("")

            previous_blank = True
            continue

        cleaned_lines.append(line)
        previous_blank = False

    return "\n".join(
        cleaned_lines
    ).strip()


def count_meaningful_characters(
    text: str,
) -> int:
    """统计去除空白后的字符数。"""

    return len(
        re.sub(
            r"\s+",
            "",
            text,
        )
    )


def extract_styled_lines(
    page: pymupdf.Page,
) -> list[dict[str, Any]]:
    """
    提取页面中的行、字号和字体信息。

    这些信息只用于推断标题和章节，
    页面正文仍使用普通文本模式提取。
    """

    page_data = page.get_text(
        "dict",
        sort=True,
    )

    styled_lines: list[
        dict[str, Any]
    ] = []

    for block in page_data.get(
        "blocks",
        [],
    ):
        if block.get("type") != 0:
            continue

        for line in block.get(
            "lines",
            [],
        ):
            line_parts: list[str] = []
            sizes: list[float] = []
            font_names: list[str] = []

            for span in line.get(
                "spans",
                [],
            ):
                span_text = clean_inline_text(
                    str(
                        span.get(
                            "text",
                            "",
                        )
                    )
                )

                if not span_text:
                    continue

                line_parts.append(
                    span_text
                )

                sizes.append(
                    float(
                        span.get(
                            "size",
                            0.0,
                        )
                    )
                )

                font_names.append(
                    str(
                        span.get(
                            "font",
                            "",
                        )
                    ).lower()
                )

            if not line_parts:
                continue

            bbox = line.get(
                "bbox",
                (
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ),
            )

            text = clean_inline_text(
                " ".join(line_parts)
            )

            styled_lines.append(
                {
                    "text": text,
                    "size": (
                        max(sizes)
                        if sizes
                        else 0.0
                    ),
                    "bold": any(
                        "bold" in font_name
                        or "black" in font_name
                        or "semibold" in font_name
                        for font_name
                        in font_names
                    ),
                    "y0": float(
                        bbox[1]
                    ),
                }
            )

    return styled_lines


def estimate_body_font_size(
    document: pymupdf.Document,
) -> float:
    """
    估算正文常用字号。

    使用字符数量作为权重，
    避免少量大标题主导结果。
    """

    weighted_sizes: Counter[
        float
    ] = Counter()

    for page_index in range(
        document.page_count
    ):
        page = document.load_page(
            page_index
        )

        page_data = page.get_text(
            "dict",
        )

        for block in page_data.get(
            "blocks",
            [],
        ):
            if block.get("type") != 0:
                continue

            for line in block.get(
                "lines",
                [],
            ):
                for span in line.get(
                    "spans",
                    [],
                ):
                    text = clean_inline_text(
                        str(
                            span.get(
                                "text",
                                "",
                            )
                        )
                    )

                    if not text:
                        continue

                    size = round(
                        float(
                            span.get(
                                "size",
                                0.0,
                            )
                        ),
                        1,
                    )

                    if size <= 0:
                        continue

                    weighted_sizes[size] += max(
                        len(text),
                        1,
                    )

    if not weighted_sizes:
        return 10.0

    return max(
        weighted_sizes.items(),
        key=lambda item: item[1],
    )[0]


def normalize_heading_key(
    heading: str,
) -> str:
    """去除章节编号，用于识别常见章节名。"""

    heading = heading.strip()

    heading = re.sub(
        r"^(?:"
        r"\d+(?:\.\d+){0,5}"
        r"|"
        r"[IVXLC]+"
        r")[.)]?\s*",
        "",
        heading,
        flags=re.IGNORECASE,
    )

    return heading.strip(
        " :：.-"
    ).casefold()


def detect_heading_level(
    heading: str,
) -> int:
    """根据编号形式估算章节层级。"""

    match = re.match(
        r"^(\d+(?:\.\d+)*)",
        heading,
    )

    if match:
        return min(
            match.group(1).count(".")
            + 1,
            10,
        )

    return 1


def is_heading_candidate(
    line: dict[str, Any],
    body_font_size: float,
    page_number: int,
    page_height: float,
) -> bool:
    """判断一行是否可能是章节标题。"""

    text = clean_inline_text(
        str(
            line.get(
                "text",
                "",
            )
        )
    )

    if len(text) < 2 or len(text) > 120:
        return False

    if len(text.split()) > 20:
        return False

    heading_key = normalize_heading_key(
        text
    )

    is_common_heading = (
        heading_key in COMMON_HEADINGS
    )

    is_numbered_heading = bool(
        NUMBERED_HEADING_PATTERN.match(
            text
        )
    )

    size = float(
        line.get(
            "size",
            0.0,
        )
    )

    is_bold = bool(
        line.get(
            "bold",
            False,
        )
    )

    y0 = float(
        line.get(
            "y0",
            0.0,
        )
    )

    # 第一页顶部的大字号通常是论文题目，
    # 不应直接识别成正文章节。
    looks_like_first_page_title = (
        page_number == 1
        and y0 < page_height * 0.30
        and size >= body_font_size * 1.30
        and not is_common_heading
        and not is_numbered_heading
    )

    if looks_like_first_page_title:
        return False

    if is_common_heading:
        return True

    if is_numbered_heading:
        return True

    if text.endswith(
        (
            ".",
            ";",
            "。",
            "；",
        )
    ):
        return False

    is_large = (
        size
        >= body_font_size * 1.18
    )

    is_bold_heading = (
        is_bold
        and size
        >= body_font_size * 1.03
    )

    return is_large or is_bold_heading


def build_sections_from_toc(
    document: pymupdf.Document,
) -> list[PdfSectionData]:
    """优先使用PDF自带目录生成章节。"""

    raw_toc = document.get_toc()

    entries: list[
        tuple[int, str, int]
    ] = []

    seen: set[
        tuple[int, str, int]
    ] = set()

    for item in raw_toc:
        if len(item) < 3:
            continue

        level = int(item[0])
        title = clean_inline_text(
            str(item[1])
        )
        page_number = int(
            item[2]
        )

        if not title:
            continue

        if (
            page_number < 1
            or page_number
            > document.page_count
        ):
            continue

        key = (
            level,
            title,
            page_number,
        )

        if key in seen:
            continue

        seen.add(key)
        entries.append(key)

    sections: list[
        PdfSectionData
    ] = []

    for index, (
        level,
        title,
        start_page,
    ) in enumerate(entries):
        if index + 1 < len(entries):
            next_start_page = (
                entries[index + 1][2]
            )

            end_page = max(
                start_page,
                next_start_page - 1,
            )
        else:
            end_page = (
                document.page_count
            )

        sections.append(
            PdfSectionData(
                section_order=index + 1,
                section_level=min(
                    max(level, 1),
                    10,
                ),
                title=title,
                start_page=start_page,
                end_page=end_page,
                source="toc",
            )
        )

    return sections


def build_sections_from_headings(
    page_lines: list[
        list[dict[str, Any]]
    ],
    page_heights: list[float],
    body_font_size: float,
    page_count: int,
) -> list[PdfSectionData]:
    """
    PDF没有目录时，
    根据编号、字号和粗体推断章节。
    """

    heading_entries: list[
        tuple[int, int, str]
    ] = []

    seen: set[
        tuple[int, str]
    ] = set()

    for page_index, lines in enumerate(
        page_lines
    ):
        page_number = page_index + 1
        page_height = (
            page_heights[page_index]
        )

        page_heading_count = 0

        for line in lines:
            if not is_heading_candidate(
                line=line,
                body_font_size=(
                    body_font_size
                ),
                page_number=page_number,
                page_height=page_height,
            ):
                continue

            title = clean_inline_text(
                str(line["text"])
            )

            key = (
                page_number,
                title.casefold(),
            )

            if key in seen:
                continue

            seen.add(key)

            heading_entries.append(
                (
                    page_number,
                    detect_heading_level(
                        title
                    ),
                    title,
                )
            )

            page_heading_count += 1

            # 防止复杂页面被识别出过多伪标题
            if page_heading_count >= 8:
                break

    sections: list[
        PdfSectionData
    ] = []

    for index, (
        start_page,
        level,
        title,
    ) in enumerate(heading_entries):
        if index + 1 < len(
            heading_entries
        ):
            next_start_page = (
                heading_entries[
                    index + 1
                ][0]
            )

            end_page = max(
                start_page,
                next_start_page - 1,
            )
        else:
            end_page = page_count

        sections.append(
            PdfSectionData(
                section_order=index + 1,
                section_level=level,
                title=title,
                start_page=start_page,
                end_page=end_page,
                source="heuristic",
            )
        )

    return sections


def assign_sections_to_pages(
    pages: list[PdfPageData],
    sections: list[PdfSectionData],
) -> list[PdfPageData]:
    """为每一页标记当前所属章节。"""

    if not sections:
        return pages

    ordered_sections = sorted(
        sections,
        key=lambda section: (
            section.start_page,
            section.section_order,
        ),
    )

    updated_pages: list[
        PdfPageData
    ] = []

    section_index = 0
    current_section: str | None = None

    for page in pages:
        while (
            section_index
            < len(ordered_sections)
            and ordered_sections[
                section_index
            ].start_page
            <= page.page_number
        ):
            current_section = (
                ordered_sections[
                    section_index
                ].title
            )

            section_index += 1

        updated_pages.append(
            page.model_copy(
                update={
                    "section_title":
                        current_section,
                }
            )
        )

    return updated_pages


def guess_document_title(
    first_page_lines: list[
        dict[str, Any]
    ],
    body_font_size: float,
    page_height: float,
) -> str | None:
    """在PDF元数据缺少题目时，从首页推测题目。"""

    candidates: list[
        dict[str, Any]
    ] = []

    for line in first_page_lines:
        text = clean_inline_text(
            str(
                line.get(
                    "text",
                    "",
                )
            )
        )

        size = float(
            line.get(
                "size",
                0.0,
            )
        )

        y0 = float(
            line.get(
                "y0",
                0.0,
            )
        )

        if len(text) < 8:
            continue

        if len(text) > 300:
            continue

        if y0 > page_height * 0.45:
            continue

        if size < body_font_size * 1.15:
            continue

        if (
            normalize_heading_key(text)
            in COMMON_HEADINGS
        ):
            continue

        candidates.append(line)

    if not candidates:
        return None

    best_candidate = max(
        candidates,
        key=lambda line: (
            float(
                line.get(
                    "size",
                    0.0,
                )
            ),
            -float(
                line.get(
                    "y0",
                    0.0,
                )
            ),
            len(
                str(
                    line.get(
                        "text",
                        "",
                    )
                )
            ),
        ),
    )

    return clean_inline_text(
        str(
            best_candidate["text"]
        )
    )


def extract_doi(
    values: list[str | None],
) -> str | None:
    """从元数据和首页正文中提取DOI。"""

    for value in values:
        if not value:
            continue

        match = DOI_PATTERN.search(
            value
        )

        if not match:
            continue

        doi = match.group(0).rstrip(
            ".,;:，。；：)]}>"
        )

        return doi.casefold()

    return None


def extract_page_text(
    page: pymupdf.Page,
    page_number: int,
    enable_ocr: bool,
    ocr_language: str,
    warnings: list[str],
) -> PdfPageData:
    """提取单页正文，可选自动OCR。"""

    regular_text = normalize_page_text(
        page.get_text(
            "text",
            sort=True,
        )
    )

    regular_char_count = (
        count_meaningful_characters(
            regular_text
        )
    )

    extraction_method = "text"
    final_text = regular_text
    final_char_count = regular_char_count

    needs_ocr = (
        regular_char_count
        < MIN_EXTRACTED_CHARACTERS
    )

    if needs_ocr and enable_ocr:
        try:
            text_page = (
                page.get_textpage_ocr(
                    language=ocr_language,
                )
            )

            ocr_text = normalize_page_text(
                page.get_text(
                    "text",
                    textpage=text_page,
                    sort=True,
                )
            )

            ocr_char_count = (
                count_meaningful_characters(
                    ocr_text
                )
            )

            if (
                ocr_char_count
                > regular_char_count
            ):
                final_text = ocr_text
                final_char_count = (
                    ocr_char_count
                )
                extraction_method = "ocr"

        except Exception as error:
            warnings.append(
                f"第{page_number}页OCR失败："
                f"{type(error).__name__}: "
                f"{error}"
            )

    needs_ocr = (
        final_char_count
        < MIN_EXTRACTED_CHARACTERS
    )

    if final_char_count == 0:
        extraction_method = "empty"

    return PdfPageData(
        page_number=page_number,
        section_title=None,
        text=final_text,
        char_count=final_char_count,
        extraction_method=(
            extraction_method
        ),
        needs_ocr=needs_ocr,
    )


def parse_pdf(
    file_path: str | Path,
    *,
    enable_ocr: bool = False,
    ocr_language: str = "eng",
    sha256_value: str | None = None,
) -> ParsedPdfDocument:
    """解析一份PDF文件。"""

    path = Path(
        file_path
    ).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(
            f"PDF文件不存在：{path}"
        )

    if not path.is_file():
        raise ValueError(
            f"输入路径不是文件：{path}"
        )

    if path.suffix.casefold() != ".pdf":
        raise ValueError(
            "当前阶段只支持PDF文件。"
        )

    file_sha256 = (
        sha256_value
        or calculate_sha256(path)
    )

    document = pymupdf.open(
        str(path)
    )

    try:
        if document.needs_pass:
            raise PermissionError(
                "该PDF受密码保护，"
                "当前解析器没有获得解密密码。"
            )

        if document.page_count < 1:
            raise ValueError(
                "PDF中没有可解析页面。"
            )

        metadata = {
            str(key): (
                None
                if value is None
                else str(value)
            )
            for key, value
            in (
                document.metadata
                or {}
            ).items()
        }

        body_font_size = (
            estimate_body_font_size(
                document
            )
        )

        page_lines: list[
            list[dict[str, Any]]
        ] = []

        page_heights: list[float] = []

        pages: list[
            PdfPageData
        ] = []

        warnings: list[str] = []

        for page_index in range(
            document.page_count
        ):
            page = document.load_page(
                page_index
            )

            page_lines.append(
                extract_styled_lines(
                    page
                )
            )

            page_heights.append(
                float(
                    page.rect.height
                )
            )

            pages.append(
                extract_page_text(
                    page=page,
                    page_number=(
                        page_index + 1
                    ),
                    enable_ocr=enable_ocr,
                    ocr_language=(
                        ocr_language
                    ),
                    warnings=warnings,
                )
            )

        sections = (
            build_sections_from_toc(
                document
            )
        )

        if not sections:
            sections = (
                build_sections_from_headings(
                    page_lines=page_lines,
                    page_heights=(
                        page_heights
                    ),
                    body_font_size=(
                        body_font_size
                    ),
                    page_count=(
                        document.page_count
                    ),
                )
            )

        pages = assign_sections_to_pages(
            pages=pages,
            sections=sections,
        )

        metadata_title = clean_inline_text(
            metadata.get("title")
            or ""
        )

        title = (
            metadata_title
            or guess_document_title(
                first_page_lines=(
                    page_lines[0]
                ),
                body_font_size=(
                    body_font_size
                ),
                page_height=(
                    page_heights[0]
                ),
            )
            or path.stem
        )

        authors_text = clean_inline_text(
            metadata.get("author")
            or ""
        ) or None

        subject = clean_inline_text(
            metadata.get("subject")
            or ""
        ) or None

        keywords = clean_inline_text(
            metadata.get("keywords")
            or ""
        ) or None

        doi_sources: list[
            str | None
        ] = [
            metadata_title,
            subject,
            keywords,
        ]

        doi_sources.extend(
            page.text
            for page in pages[:2]
        )

        doi = extract_doi(
            doi_sources
        )

        needs_ocr_pages = [
            page.page_number
            for page in pages
            if page.needs_ocr
        ]

        parser_version = str(
            getattr(
                pymupdf,
                "__version__",
                getattr(
                    pymupdf,
                    "VersionBind",
                    "unknown",
                ),
            )
        )

        return ParsedPdfDocument(
            source_path=str(path),
            original_filename=(
                path.name
            ),
            sha256=file_sha256,
            page_count=(
                document.page_count
            ),
            title=title,
            authors_text=authors_text,
            subject=subject,
            keywords=keywords,
            doi=doi,
            metadata=metadata,
            parser_name="PyMuPDF",
            parser_version=(
                parser_version
            ),
            pages=pages,
            sections=sections,
            needs_ocr_pages=(
                needs_ocr_pages
            ),
            ocr_used=any(
                page.extraction_method
                == "ocr"
                for page in pages
            ),
            warnings=warnings,
        )

    finally:
        document.close()