from __future__ import annotations

import json

from rag_agent_tools import (
    ask_pdf_fulltext_tool,
    list_pdf_documents_tool,
)


def main() -> None:
    """直接测试PDF Agent工具。"""

    print("=" * 70)
    print("ScholarFlow PDF Agent工具测试")
    print("=" * 70)

    documents_result = (
        list_pdf_documents_tool(
            limit=20
        )
    )

    print("\n已上传PDF：")

    print(
        json.dumps(
            documents_result,
            ensure_ascii=False,
            indent=2,
        )
    )

    document_id_text = input(
        "\n请输入要查询的文档ID，"
        "直接回车表示查询全部PDF："
    ).strip()

    document_id = (
        int(document_id_text)
        if document_id_text
        else None
    )

    question = input(
        "请输入全文问题："
    ).strip()

    result = ask_pdf_fulltext_tool(
        question=question,
        document_id=document_id,
        top_k=6,
    )

    print("\n" + "=" * 70)
    print("工具执行结果")
    print("=" * 70)

    if result.get("ready"):
        print(
            result[
                "grounded_answer"
            ]
        )

        print("\n运行信息：")

        print(
            f"模型："
            f"{result['used_model']}"
        )

        print(
            f"检索方式："
            f"{result['retrieval_method']}"
        )

        print(
            "引用校验："
            f"{result['citation_validation_passed']}"
        )

    else:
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

    except Exception as error:
        print("\n工具测试失败：")

        print(
            f"错误类型："
            f"{type(error).__name__}"
        )

        print(
            f"错误信息：{error}"
        )