from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Paper(BaseModel):
    """ScholarFlow 项目统一使用的论文数据模型。"""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    openalex_id: str | None = None

    title: str = Field(
        min_length=1,
        description="论文题目",
    )

    authors: list[str] = Field(
        default_factory=list,
        description="论文作者列表",
    )

    year: int | None = Field(
        default=None,
        ge=1600,
        le=2100,
        description="论文出版年份",
    )

    journal: str | None = None
    doi: str | None = None

    cited_by_count: int = Field(
        default=0,
        ge=0,
        description="论文被引用次数",
    )

    def get_author_text(self, max_authors: int = 5) -> str:
        """把作者列表转换成适合显示的文本。"""

        if not self.authors:
            return "未知作者"

        author_text = ", ".join(self.authors[:max_authors])

        if len(self.authors) > max_authors:
            author_text += " 等"

        return author_text


class CrossrefMetadata(BaseModel):
    """Crossref 返回的论文元数据。"""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    doi: str
    title: str | None = None

    authors: list[str] = Field(
        default_factory=list,
    )

    year: int | None = None
    journal: str | None = None
    publisher: str | None = None
    work_type: str | None = None


class DoiVerificationResult(BaseModel):
    """查询单个 DOI 后得到的结果。"""

    model_config = ConfigDict(
        extra="forbid",
    )

    input_doi: str
    normalized_doi: str | None = None
    found_in_crossref: bool = False
    metadata: CrossrefMetadata | None = None
    error_message: str | None = None


class PaperVerificationResult(BaseModel):
    """OpenAlex论文与Crossref元数据的比较结果。"""

    model_config = ConfigDict(
        extra="forbid",
    )

    paper: Paper

    status: Literal[
        "verified",
        "partially_verified",
        "not_verified",
        "no_doi",
        "error",
    ]

    doi_matches: bool | None = None

    title_similarity: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    year_matches: bool | None = None

    author_overlap: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    crossref_metadata: CrossrefMetadata | None = None

    notes: list[str] = Field(
        default_factory=list,
    )
class StoredPaper(BaseModel):
    """从 SQLite 数据库中读取的论文记录。"""

    model_config = ConfigDict(
        extra="forbid",
    )

    id: int
    paper: Paper

    verification_status: Literal[
        "verified",
        "partially_verified",
        "not_verified",
        "no_doi",
        "error",
    ]

    doi_matches: bool | None = None

    title_similarity: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    year_matches: bool | None = None

    author_overlap: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    crossref_title: str | None = None
    crossref_year: int | None = None
    crossref_journal: str | None = None

    created_at: datetime
    updated_at: datetime