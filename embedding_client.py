from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv
from sentence_transformers import (
    SentenceTransformer,
)


@dataclass(frozen=True)
class EmbeddingSettings:
    """本地嵌入模型配置。"""

    provider: str
    model: str
    batch_size: int
    device: str
    normalize_embeddings: bool = True


def get_embedding_settings() -> EmbeddingSettings:
    """读取并验证本地嵌入配置。"""

    load_dotenv()

    provider = os.getenv(
        "EMBEDDING_PROVIDER",
        "local",
    ).strip().casefold()

    model = os.getenv(
        "EMBEDDING_MODEL",
        "intfloat/multilingual-e5-small",
    ).strip()

    batch_size_text = os.getenv(
        "EMBEDDING_BATCH_SIZE",
        "8",
    ).strip()

    device = os.getenv(
        "EMBEDDING_DEVICE",
        "cpu",
    ).strip().casefold()

    if provider != "local":
        raise RuntimeError(
            "当前版本只启用了本地Embedding。"
            "请将EMBEDDING_PROVIDER设置为local。"
        )

    if not model:
        raise RuntimeError(
            "没有读取到EMBEDDING_MODEL。"
        )

    try:
        batch_size = int(
            batch_size_text
        )

    except ValueError as error:
        raise RuntimeError(
            "EMBEDDING_BATCH_SIZE必须是整数。"
        ) from error

    if batch_size < 1 or batch_size > 64:
        raise RuntimeError(
            "EMBEDDING_BATCH_SIZE必须在1到64之间。"
        )

    if device not in {
        "cpu",
        "cuda",
        "mps",
    }:
        raise RuntimeError(
            "EMBEDDING_DEVICE只能是"
            "cpu、cuda或mps。"
        )

    return EmbeddingSettings(
        provider=provider,
        model=model,
        batch_size=batch_size,
        device=device,
        normalize_embeddings=True,
    )


@lru_cache(maxsize=2)
def load_embedding_model(
    model_name: str,
    device: str,
) -> SentenceTransformer:
    """
    加载并缓存本地嵌入模型。

    同一程序运行期间不会反复加载模型。
    """

    print("\n正在加载本地Embedding模型……")
    print(f"模型：{model_name}")
    print(f"设备：{device}")

    model = SentenceTransformer(
        model_name,
        device=device,
    )

    print("本地Embedding模型加载完成。")

    return model


def create_embedding_model(
    settings: EmbeddingSettings | None = None,
) -> SentenceTransformer:
    """创建或取得已经缓存的嵌入模型。"""

    actual_settings = (
        settings
        or get_embedding_settings()
    )

    return load_embedding_model(
        model_name=actual_settings.model,
        device=actual_settings.device,
    )