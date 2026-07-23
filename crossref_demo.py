import httpx
from dotenv import load_dotenv

from crossref_tool import verify_doi_with_crossref


def main() -> None:
    """测试 Crossref DOI 核验工具。"""

    load_dotenv()

    test_doi = (
        "https://doi.org/"
        "10.1016/j.ocecoaman.2021.105955"
    )

    print("=" * 70)
    print("Crossref DOI 核验测试")
    print("=" * 70)
    print(f"原始 DOI：{test_doi}")

    try:
        result = verify_doi_with_crossref(
            test_doi
        )

        print("\n核验结果：")
        print(
            result.model_dump_json(
                indent=2,
            )
        )

    except RuntimeError as error:
        print(f"\n配置错误：{error}")

    except httpx.TimeoutException:
        print("\nCrossref 请求超时。")

    except httpx.HTTPStatusError as error:
        print(
            "\nCrossref 请求失败，"
            f"状态码：{error.response.status_code}"
        )

    except httpx.RequestError as error:
        print(f"\n网络连接失败：{error}")


if __name__ == "__main__":
    main()