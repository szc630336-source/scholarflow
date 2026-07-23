from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any

from chunk_models import DocumentChunk


DEFAULT_TARGET_CHARS = 1800
DEFAULT_OVERLAP_CHARS = 250

MIN_TARGET_CHARS = 500
MAX_TARGET_CHARS = 8000


@dataclass(frozen=True)
class TextUnit:
    """
    分块之前的最小文本单元。

    通常是一段正文，并保留其原始页码。
    """

    page_number: int
    text: str


@dataclass
class SectionGroup:
    """同一章节下的连续文本单元。"""

    section_title: str | None
    units: list[TextUnit]


def normalize_for_chunking(
    text: str,
) -> str:
    """清理PDF文本，同时保留段落分隔。"""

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

    # 处理英文PDF中由于换行造成的断词：
    #
    # transpor-
    # tation
    #
    # 变成：
    #
    # transportation
    text = re.sub(
        r"(?<=[A-Za-z])-\n(?=[a-z])",
        "",
        text,
    )

    lines: list[str] = []

    previous_blank = False

    for raw_line in text.splitlines():
        line = re.sub(
            r"[ \t]+",
            " ",
            raw_line,
        ).strip()

        if not line:
            if not previous_blank:
                lines.append("")

            previous_blank = True
            continue

        lines.append(line)
        previous_blank = False

    return "\n".join(
        lines
    ).strip()


def join_paragraph_lines(
    paragraph: str,
) -> str:
    """
    将同一段内部的换行合并成空格。

    PDF中的一行并不一定代表一个自然语言段落。
    """

    lines = [
        line.strip()
        for line in paragraph.splitlines()
        if line.strip()
    ]

    return " ".join(
        lines
    ).strip()


def hard_split_text(
    text: str,
    max_chars: int,
) -> list[str]:
    """
    当单句或单段过长时进行保底切分。

    优先在空格处断开；
    找不到适当空格时再按照字符位置断开。
    """

    remaining = text.strip()
    pieces: list[str] = []

    while len(remaining) > max_chars:
        cut_position = remaining.rfind(
            " ",
            0,
            max_chars + 1,
        )

        if cut_position < int(
            max_chars * 0.5
        ):
            cut_position = max_chars

        piece = remaining[
            :cut_position
        ].strip()

        if piece:
            pieces.append(piece)

        remaining = remaining[
            cut_position:
        ].strip()

    if remaining:
        pieces.append(remaining)

    return pieces


def split_long_paragraph(
    paragraph: str,
    max_chars: int,
) -> list[str]:
    """
    将超长段落尽量按照句子切分。

    只有句子本身仍然过长时，
    才进行字符级保底切分。
    """

    paragraph = paragraph.strip()

    if len(paragraph) <= max_chars:
        return [paragraph]

    sentences = re.split(
        r"(?<=[.!?。！？])\s+",
        paragraph,
    )

    pieces: list[str] = []
    current_sentences: list[str] = []
    current_length = 0

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        if len(sentence) > max_chars:
            if current_sentences:
                pieces.append(
                    " ".join(
                        current_sentences
                    )
                )

                current_sentences = []
                current_length = 0

            pieces.extend(
                hard_split_text(
                    text=sentence,
                    max_chars=max_chars,
                )
            )

            continue

        addition_length = (
            len(sentence)
            + (
                1
                if current_sentences
                else 0
            )
        )

        if (
            current_sentences
            and current_length
            + addition_length
            > max_chars
        ):
            pieces.append(
                " ".join(
                    current_sentences
                )
            )

            current_sentences = [
                sentence
            ]

            current_length = len(
                sentence
            )

        else:
            current_sentences.append(
                sentence
            )

            current_length += (
                addition_length
            )

    if current_sentences:
        pieces.append(
            " ".join(
                current_sentences
            )
        )

    return [
        piece
        for piece in pieces
        if piece.strip()
    ]


def split_page_into_units(
    page_number: int,
    page_text: str,
    max_unit_chars: int,
) -> list[TextUnit]:
    """把一页正文转换为带页码的段落单元。"""

    normalized_text = (
        normalize_for_chunking(
            page_text
        )
    )

    if not normalized_text:
        return []

    raw_paragraphs = re.split(
        r"\n\s*\n+",
        normalized_text,
    )

    units: list[TextUnit] = []

    for raw_paragraph in raw_paragraphs:
        paragraph = join_paragraph_lines(
            raw_paragraph
        )

        if not paragraph:
            continue

        pieces = split_long_paragraph(
            paragraph=paragraph,
            max_chars=max_unit_chars,
        )

        for piece in pieces:
            units.append(
                TextUnit(
                    page_number=(
                        page_number
                    ),
                    text=piece,
                )
            )

    return units


def group_pages_by_section(
    pages: list[dict[str, Any]],
    target_chars: int,
) -> list[SectionGroup]:
    """
    将连续页面按照section_title分组。

    同一个文本块不会主动跨越章节边界。
    """

    groups: list[SectionGroup] = []

    current_title: str | None = None
    current_units: list[TextUnit] = []
    group_started = False

    ordered_pages = sorted(
        pages,
        key=lambda page: page[
            "page_number"
        ],
    )

    for page in ordered_pages:
        section_title = (
            page.get(
                "section_title"
            )
            or "未识别章节"
        )

        page_number = int(
            page["page_number"]
        )

        page_text = str(
            page.get(
                "text",
                "",
            )
        )

        page_units = (
            split_page_into_units(
                page_number=page_number,
                page_text=page_text,
                max_unit_chars=(
                    target_chars
                ),
            )
        )

        if (
            group_started
            and section_title
            != current_title
        ):
            if current_units:
                groups.append(
                    SectionGroup(
                        section_title=(
                            current_title
                        ),
                        units=current_units,
                    )
                )

            current_units = []

        current_title = section_title
        group_started = True

        current_units.extend(
            page_units
        )

    if current_units:
        groups.append(
            SectionGroup(
                section_title=(
                    current_title
                ),
                units=current_units,
            )
        )

    return groups


def count_words(
    text: str,
) -> int:
    """
    粗略统计英文单词和中文字符。

    该值用于观察文本块规模，
    不是语言学意义上的精确分词。
    """

    latin_words = re.findall(
        r"[A-Za-z0-9]+"
        r"(?:['’-][A-Za-z0-9]+)*",
        text,
    )

    chinese_characters = re.findall(
        r"[\u4e00-\u9fff]",
        text,
    )

    return (
        len(latin_words)
        + len(chinese_characters)
    )


def estimate_token_count(
    text: str,
) -> int:
    """
    估算Token数量。

    这里只用于提前观察上下文规模；
    真正调用嵌入模型时应使用对应模型的Tokenizer。
    """

    latin_words = len(
        re.findall(
            r"[A-Za-z0-9]+"
            r"(?:['’-][A-Za-z0-9]+)*",
            text,
        )
    )

    chinese_characters = len(
        re.findall(
            r"[\u4e00-\u9fff]",
            text,
        )
    )

    other_characters = len(
        re.findall(
            r"[^\sA-Za-z0-9"
            r"\u4e00-\u9fff]",
            text,
        )
    )

    estimated = math.ceil(
        latin_words * 1.35
        + chinese_characters * 1.10
        + other_characters * 0.20
    )

    return max(
        estimated,
        1,
    )


def calculate_content_hash(
    content: str,
) -> str:
    """计算文本块内容摘要。"""

    return hashlib.sha256(
        content.encode(
            "utf-8"
        )
    ).hexdigest()


def join_units(
    units: list[TextUnit],
) -> str:
    """把多个段落单元合并成文本块正文。"""

    return "\n\n".join(
        unit.text
        for unit in units
    ).strip()


def find_overlap_start(
    units: list[TextUnit],
    chunk_start: int,
    chunk_end: int,
    overlap_chars: int,
) -> int:
    """
    计算下一文本块应该从哪里开始。

    overlap_chars表示上一块末尾有多少内容
    会被带入下一块。
    """

    if overlap_chars <= 0:
        return chunk_end

    overlap_start = chunk_end
    overlap_length = 0

    cursor = chunk_end - 1

    while cursor > chunk_start:
        unit_length = len(
            units[cursor].text
        )

        addition = (
            unit_length
            + (
                2
                if overlap_length
                else 0
            )
        )

        if (
            overlap_length
            and overlap_length
            + addition
            > overlap_chars
        ):
            break

        overlap_length += addition
        overlap_start = cursor
        cursor -= 1

    return overlap_start


def chunk_section_group(
    document_id: int,
    section_group: SectionGroup,
    starting_chunk_index: int,
    target_chars: int,
    overlap_chars: int,
) -> list[DocumentChunk]:
    """对一个章节分组执行段落感知分块。"""

    units = section_group.units

    chunks: list[DocumentChunk] = []

    start = 0
    chunk_index = starting_chunk_index

    while start < len(units):
        end = start
        current_length = 0

        while end < len(units):
            unit = units[end]

            addition = (
                len(unit.text)
                + (
                    2
                    if end > start
                    else 0
                )
            )

            if (
                end > start
                and current_length
                + addition
                > target_chars
            ):
                break

            current_length += addition
            end += 1

        if end == start:
            end = start + 1

        selected_units = units[
            start:end
        ]

        content = join_units(
            selected_units
        )

        if not content:
            start = end
            continue

        page_numbers = sorted(
            {
                unit.page_number
                for unit
                in selected_units
            }
        )

        chunks.append(
            DocumentChunk(
                document_id=(
                    document_id
                ),
                chunk_index=(
                    chunk_index
                ),
                section_title=(
                    section_group
                    .section_title
                ),
                start_page=min(
                    page_numbers
                ),
                end_page=max(
                    page_numbers
                ),
                page_numbers=(
                    page_numbers
                ),
                content=content,
                char_count=len(
                    content
                ),
                word_count=count_words(
                    content
                ),
                estimated_tokens=(
                    estimate_token_count(
                        content
                    )
                ),
                content_hash=(
                    calculate_content_hash(
                        content
                    )
                ),
                chunk_method=(
                    "section_paragraph"
                ),
                chunking_version="1.0",
            )
        )

        chunk_index += 1

        if end >= len(units):
            break

        overlap_start = (
            find_overlap_start(
                units=units,
                chunk_start=start,
                chunk_end=end,
                overlap_chars=(
                    overlap_chars
                ),
            )
        )

        # 至少前进一个单元，防止死循环。
        start = max(
            start + 1,
            overlap_start,
        )

    return chunks


def build_document_chunks(
    document_id: int,
    pages: list[dict[str, Any]],
    target_chars: int = (
        DEFAULT_TARGET_CHARS
    ),
    overlap_chars: int = (
        DEFAULT_OVERLAP_CHARS
    ),
) -> list[DocumentChunk]:
    """
    对整份PDF执行章节感知分块。

    规则：
    1. 不主动跨越章节边界；
    2. 优先按照自然段落切分；
    3. 相邻文本块保留少量重叠；
    4. 每个文本块保存真实页码。
    """

    if document_id < 1:
        raise ValueError(
            "document_id必须大于0。"
        )

    if (
        target_chars
        < MIN_TARGET_CHARS
        or target_chars
        > MAX_TARGET_CHARS
    ):
        raise ValueError(
            f"target_chars必须在"
            f"{MIN_TARGET_CHARS}到"
            f"{MAX_TARGET_CHARS}之间。"
        )

    if overlap_chars < 0:
        raise ValueError(
            "overlap_chars不能小于0。"
        )

    if overlap_chars >= target_chars:
        raise ValueError(
            "overlap_chars必须小于target_chars。"
        )

    section_groups = (
        group_pages_by_section(
            pages=pages,
            target_chars=target_chars,
        )
    )

    all_chunks: list[
        DocumentChunk
    ] = []

    next_chunk_index = 1

    for section_group in section_groups:
        group_chunks = (
            chunk_section_group(
                document_id=document_id,
                section_group=(
                    section_group
                ),
                starting_chunk_index=(
                    next_chunk_index
                ),
                target_chars=(
                    target_chars
                ),
                overlap_chars=(
                    overlap_chars
                ),
            )
        )

        all_chunks.extend(
            group_chunks
        )

        next_chunk_index = (
            len(all_chunks) + 1
        )

    return all_chunks