from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import OpenAI


def main() -> None:
    """测试最基础的 OpenAI Responses API 调用。"""

    load_dotenv()

    api_key = os.getenv(
        "OPENAI_API_KEY",
        "",
    ).strip()

    model = os.getenv(
        "OPENAI_MODEL",
        "gpt-5.6",
    ).strip()

    if not api_key:
        raise RuntimeError(
            "没有读取到 OPENAI_API_KEY，"
            "请检查 .env 文件。"
        )

    client = OpenAI(
        api_key=api_key,
    )

    print("=" * 70)
    print("OpenAI API 基础连接测试")
    print("=" * 70)
    print(f"当前模型：{model}")

    response = client.responses.create(
        model=model,
        input=(
            "请只回复一句中文："
            "ScholarFlow大模型连接成功。"
        ),
    )

    print("\n模型回答：")
    print(response.output_text)


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print("\nOpenAI API 调用失败：")
        print(f"错误类型：{type(error).__name__}")
        print(f"错误信息：{error}")