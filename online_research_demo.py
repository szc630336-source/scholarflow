from __future__ import annotations

import json

import httpx

from research_tools import (
    search_verify_save_papers_tool,
)


def main() -> None:
    """测试在线搜索、核验和保存工作流。"""

    print("=" * 70)
    print("ScholarFlow 在线文献工作流测试")
    print("=" * 70)

    keyword = input(
        "请输入英文学术检索关键词："
    ).strip()

    limit_text = input(
        "请输入搜索数量，直接回车默认为3："
    ).strip()

    limit = int(limit_text) if limit_text else 3

    result = search_verify_save_papers_tool(
        keyword=keyword,
        limit=limit,
    )

    print("\n工作流执行结果：")

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    try:
        main()

    except ValueError as error:
        print(f"\n输入错误：{error}")

    except RuntimeError as error:
        print(f"\n配置错误：{error}")

    except httpx.TimeoutException:
        print("\n外部API请求超时。")

    except httpx.HTTPStatusError as error:
        print(
            "\n外部API请求失败，状态码："
            f"{error.response.status_code}"
        )

    except httpx.RequestError as error:
        print(f"\n网络请求失败：{error}")

    except Exception as error:
        print("\n工作流运行失败：")
        print(f"错误类型：{type(error).__name__}")
        print(f"错误信息：{error}")