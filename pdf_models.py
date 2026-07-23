from __future__ import annotations

from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


ExtractionMethod = Literal[
    "text",
    "ocr",
    "empty",
]

SectionSource = Literal[
    "toc",
    "heuristic",
]


class PdfPageData(BaseModel):
    """PDF单页解析结果。"""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    page_number: int = Field(
        ge=1,
    )

    section_title: str | None = None

    text: str = ""

    char_count: int = Field(
        ge=0,
    )

    extraction_method: ExtractionMethod

    needs_ocr: bool = False


class PdfSectionData(BaseModel):
    """PDF章节结构。"""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    section_order: int = Field(
        ge=1,
    )

    section_level: int = Field(
        ge=1,
        le=10,
    )

    title: str = Field(
        min_length=1,
    )

    start_page: int = Field(
        ge=1,
    )

    end_page: int = Field(
        ge=1,
    )

    source: SectionSource

    @model_validator(mode="after")
    def validate_page_range(
        self,
    ) -> "PdfSectionData":
        """确保章节结束页不早于开始页。"""

        if self.end_page < self.start_page:
            raise ValueError(
                "章节结束页不能早于开始页。"
            )

        return self


class ParsedPdfDocument(BaseModel):
    """一份PDF的完整解析结果。"""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    source_path: str

    original_filename: str

    sha256: str = Field(
        min_length=64,
        max_length=64,
    )

    page_count: int = Field(
        ge=1,
    )

    title: str | None = None

    authors_text: str | None = None

    subject: str | None = None

    keywords: str | None = None

    doi: str | None = None

    metadata: dict[str, Any] = Field(
        default_factory=dict,
    )

    parser_name: str

    parser_version: str

    pages: list[PdfPageData]

    sections: list[PdfSectionData] = Field(
        default_factory=list,
    )

    needs_ocr_pages: list[int] = Field(
        default_factory=list,
    )

    ocr_used: bool = False

    warnings: list[str] = Field(
        default_factory=list,
    )

    @model_validator(mode="after")
    def validate_page_count(
        self,
    ) -> "ParsedPdfDocument":
        """确保PDF页数和解析页数一致。"""

        if len(self.pages) != self.page_count:
            raise ValueError(
                "PDF总页数和解析页数不一致。"
            )

        return self