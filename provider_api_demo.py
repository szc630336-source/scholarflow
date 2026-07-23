from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import OpenAI


def main() -> None:
    """测试个人网站是否兼容 Responses API。"""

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
        raise RuntimeError("没有读取到 LLM_API_KEY。")

    if not base_url:
        raise RuntimeError("没有读取到 LLM_BASE_URL。")

    if not model:
        raise RuntimeError("没有读取到 LLM_MODEL。")

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

    print("=" * 70)
    print("个人网站 Responses API 兼容性测试")
    print("=" * 70)
    print(f"接口地址：{base_url}")
    print(f"模型名称：{model}")

    response = client.responses.create(
        model=model,
        input="请只回复：个人网站API连接成功。",
    )

    print("\n模型回答：")
    print(response.output_text)


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print("\n接口测试失败：")
        print(f"错误类型：{type(error).__name__}")
        print(f"错误信息：{error}")