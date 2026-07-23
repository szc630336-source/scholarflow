from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import OpenAI


def main() -> None:
    """查询第三方接口当前Token可以使用的模型。"""

    load_dotenv()

    api_key = os.getenv(
        "LLM_API_KEY",
        "",
    ).strip()

    base_url = os.getenv(
        "LLM_BASE_URL",
        "",
    ).strip()

    if not api_key:
        raise RuntimeError(
            "没有读取到 LLM_API_KEY。"
        )

    if not base_url:
        raise RuntimeError(
            "没有读取到 LLM_BASE_URL。"
        )

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

    models = client.models.list()

    print("=" * 70)
    print("当前Token可用模型")
    print("=" * 70)

    model_ids = sorted(
        model.id
        for model in models.data
    )

    if not model_ids:
        print("接口没有返回可用模型。")
        return

    for index, model_id in enumerate(
        model_ids,
        start=1,
    ):
        print(f"{index}. {model_id}")


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print("\n查询模型失败：")
        print(f"错误类型：{type(error).__name__}")
        print(f"错误信息：{error}")