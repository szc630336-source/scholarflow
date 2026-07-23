from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


ChunkMethod = Literal[
    "section_paragraph",
]


class DocumentChunk(BaseModel):
    """用于检索和RAG的PDF文本块。"""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    document_id: int = Field(
        ge=1,
    )

    chunk_index: int = Field(
        ge=1,
    )

    section_title: str | None = None

    start_page: int = Field(
        ge=1,
    )

    end_page: int = Field(
        ge=1,
    )

    page_numbers: list[int] = Field(
        min_length=1,
    )

    content: str = Field(
        min_length=1,
    )

    char_count: int = Field(
        ge=1,
    )

    word_count: int = Field(
        ge=0,
    )

    estimated_tokens: int = Field(
        ge=1,
    )

    content_hash: str = Field(
        min_length=64,
        max_length=64,
    )

    chunk_method: ChunkMethod = (
        "section_paragraph"
    )

    chunking_version: str = "1.0"

    @model_validator(mode="after")
    def validate_chunk(
        self,
    ) -> "DocumentChunk":
        """检查页码和字符统计。"""

        normalized_pages = sorted(
            set(self.page_numbers)
        )

        if normalized_pages != (
            self.page_numbers
        ):
            raise ValueError(
                "page_numbers必须是升序且不能重复。"
            )

        if self.end_page < self.start_page:
            raise ValueError(
                "文本块结束页不能早于开始页。"
            )

        if self.start_page != min(
            self.page_numbers
        ):
            raise ValueError(
                "start_page与page_numbers不一致。"
            )

        if self.end_page != max(
            self.page_numbers
        ):
            raise ValueError(
                "end_page与page_numbers不一致。"
            )

        if self.char_count != len(
            self.content
        ):
            raise ValueError(
                "char_count与正文实际长度不一致。"
            )

        return self