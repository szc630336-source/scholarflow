from __future__ import annotations

import math

from embedding_client import (
    create_embedding_model,
    get_embedding_settings,
)


def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
) -> float:
    """计算两个向量的余弦相似度。"""

    if len(vector_a) != len(vector_b):
        raise ValueError(
            "两个向量维度不一致。"
        )

    dot_product = sum(
        value_a * value_b
        for value_a, value_b in zip(
            vector_a,
            vector_b,
            strict=True,
        )
    )

    norm_a = math.sqrt(
        sum(
            value * value
            for value in vector_a
        )
    )

    norm_b = math.sqrt(
        sum(
            value * value
            for value in vector_b
        )
    )

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (
        norm_a * norm_b
    )


def main() -> None:
    """测试本地多语言Embedding模型。"""

    settings = get_embedding_settings()

    encoder = create_embedding_model(
        settings
    )

    texts = [
        (
            "query: port resilience "
            "under maritime disruptions"
        ),
        (
            "passage: seaport recovery "
            "capacity after transport disruption"
        ),
        (
            "passage: deep learning for "
            "medical image classification"
        ),
    ]

    print("\n" + "=" * 70)
    print("本地Embedding兼容性测试")
    print("=" * 70)

    print(
        f"Embedding提供方式："
        f"{settings.provider}"
    )

    print(
        f"嵌入模型：{settings.model}"
    )

    print(
        f"运行设备：{settings.device}"
    )

    embeddings_array = encoder.encode(
        texts,
        batch_size=settings.batch_size,
        convert_to_numpy=True,
        normalize_embeddings=(
            settings.normalize_embeddings
        ),
        show_progress_bar=False,
    )

    embeddings = [
        [
            float(value)
            for value in vector
        ]
        for vector in embeddings_array
    ]

    if len(embeddings) != len(texts):
        raise RuntimeError(
            "返回的向量数量与输入文本数量不一致。"
        )

    dimensions = {
        len(vector)
        for vector in embeddings
    }

    if len(dimensions) != 1:
        raise RuntimeError(
            "返回的向量维度不一致。"
        )

    dimension = len(
        embeddings[0]
    )

    print(
        f"返回向量数量：{len(embeddings)}"
    )

    print(
        f"向量维度：{dimension}"
    )

    print("第一个向量前5个数值：")
    print(
        embeddings[0][:5]
    )

    related_similarity = cosine_similarity(
        embeddings[0],
        embeddings[1],
    )

    unrelated_similarity = cosine_similarity(
        embeddings[0],
        embeddings[2],
    )

    print("\n相似度测试：")

    print(
        "港口韧性 vs 港口恢复能力："
        f"{related_similarity:.6f}"
    )

    print(
        "港口韧性 vs 医学图像分类："
        f"{unrelated_similarity:.6f}"
    )

    print("\n本地Embedding测试成功。")


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print("\n本地Embedding测试失败：")

        print(
            f"错误类型："
            f"{type(error).__name__}"
        )

        print(
            f"错误信息：{error}"
        )