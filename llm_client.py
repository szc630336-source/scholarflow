from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI


@dataclass(frozen=True)
class LLMSettings:
    """大模型服务配置。"""

    api_key: str
    base_url: str
    model: str


def get_llm_settings() -> LLMSettings:
    """从环境变量读取并验证大模型配置。"""

    load_dotenv()

    api_key = os.getenv(
        "LLM_API_KEY",
        "",
    ).strip()

    base_url = os.getenv(
        "LLM_BASE_URL",
        "",
    ).strip()

    model = os.getenv(
        "LLM_MODEL",
        "",
    ).strip()

    if not api_key:
        raise RuntimeError(
            "没有读取到 LLM_API_KEY，请检查 .env 文件。"
        )

    if not base_url:
        raise RuntimeError(
            "没有读取到 LLM_BASE_URL，请检查 .env 文件。"
        )

    if not model:
        raise RuntimeError(
            "没有读取到 LLM_MODEL，请检查 .env 文件。"
        )

    return LLMSettings(
        api_key=api_key,
        base_url=base_url.rstrip("/"),
        model=model,
    )


def create_llm_client(
    settings: LLMSettings | None = None,
) -> OpenAI:
    """创建一个兼容 OpenAI SDK 的大模型客户端。"""

    if settings is None:
        settings = get_llm_settings()

    return OpenAI(
        api_key=settings.api_key,
        base_url=settings.base_url,
        timeout=60.0,
        max_retries=2,
    )