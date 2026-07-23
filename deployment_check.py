from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from scholarflow_deployment import (
    run_deployment_checks,
    summarize_deployment_checks,
)


def main() -> None:
    project_root = Path(__file__).resolve().parent
    results = run_deployment_checks(project_root)
    summary = summarize_deployment_checks(results)

    print("=" * 72)
    print("ScholarFlow部署检查")
    print("=" * 72)

    for item in results:
        status = "通过" if item["passed"] else "失败"
        print(f"[{status}] {item['check']}：{item['detail']}")

    print("-" * 72)
    print(
        f"通过：{summary['passed']}｜失败：{summary['failed']}｜"
        f"部署就绪：{'是' if summary['ready'] else '否'}"
    )


if __name__ == "__main__":
    main()
