from __future__ import annotations

from typing import Any

from database.chunk_repository import (
    count_document_chunks,
)
from database.embedding_repository import (
    count_chunk_embeddings,
)
from database.pdf_repository import (
    get_pdf_document,
    list_pdf_documents,
)
from embedding_client import (
    get_embedding_settings,
)
from rag_evaluation_service import (
    run_logged_rag_question,
)

def get_pdf_readiness(
    document_id: int,
    embedding_model: str,
) -> dict[str, Any]:
    """
    检查一份PDF是否已经完成：

    1. PDF导入；
    2. 正文分块；
    3. 当前模型的向量生成。
    """

    document = get_pdf_document(
        document_id
    )

    if document is None:
        return {
            "found": False,
            "document_id": document_id,
            "rag_ready": False,
            "message": (
                "没有找到对应的PDF文档。"
            ),
        }

    chunk_count = count_document_chunks(
        document_id
    )

    embedding_count = (
        count_chunk_embeddings(
            embedding_model=embedding_model,
            document_id=document_id,
        )
    )

    rag_ready = (
        chunk_count > 0
        and embedding_count == chunk_count
    )

    if chunk_count == 0:
        message = (
            "PDF已经导入，但尚未生成文本块。"
            "请先运行chunk_demo.py。"
        )

    elif embedding_count == 0:
        message = (
            "PDF已经分块，但尚未生成当前模型的向量。"
            "请先运行embedding_index_demo.py。"
        )

    elif embedding_count < chunk_count:
        message = (
            "该PDF只有部分文本块具有当前模型的向量。"
            "请重新运行embedding_index_demo.py，"
            "补齐全部向量。"
        )

    else:
        message = (
            "该PDF已经完成解析、分块和向量生成，"
            "可以进行全文RAG问答。"
        )

    return {
        "found": True,
        "document_id": document_id,
        "paper_id": document.get(
            "paper_id"
        ),
        "title": document.get(
            "title"
        ),
        "original_filename": document.get(
            "original_filename"
        ),
        "doi": document.get(
            "doi"
        ),
        "page_count": document.get(
            "page_count"
        ),
        "needs_ocr_page_count": (
            document.get(
                "needs_ocr_page_count"
            )
        ),
        "chunk_count": chunk_count,
        "embedding_count": (
            embedding_count
        ),
        "embedding_model": (
            embedding_model
        ),
        "rag_ready": rag_ready,
        "message": message,
    }


def list_pdf_documents_tool(
    limit: int = 20,
) -> dict[str, Any]:
    """
    列出已经上传并解析的PDF文档。

    同时显示每份PDF是否可以进行RAG问答。
    """

    if limit < 1 or limit > 50:
        raise ValueError(
            "PDF查询数量必须在1到50之间。"
        )

    settings = get_embedding_settings()

    documents = list_pdf_documents(
        limit=limit
    )

    results: list[
        dict[str, Any]
    ] = []

    for document in documents:
        document_id = int(
            document["id"]
        )

        readiness = get_pdf_readiness(
            document_id=document_id,
            embedding_model=settings.model,
        )

        results.append(
            readiness
        )

    ready_count = sum(
        1
        for document in results
        if document["rag_ready"]
    )

    return {
        "document_count": len(
            results
        ),
        "rag_ready_count": (
            ready_count
        ),
        "embedding_model": (
            settings.model
        ),
        "documents": results,
        "message": (
            f"共找到{len(results)}份PDF，"
            f"其中{ready_count}份已经可以"
            "进行全文RAG问答。"
        ),
    }


def validate_all_documents_ready(
    embedding_model: str,
) -> tuple[
    bool,
    list[dict[str, Any]],
]:
    """
    检查全部已上传PDF是否均可参与跨文档RAG。
    """

    documents = list_pdf_documents(
        limit=200
    )

    statuses = [
        get_pdf_readiness(
            document_id=int(
                document["id"]
            ),
            embedding_model=(
                embedding_model
            ),
        )
        for document in documents
    ]

    if not statuses:
        return False, []

    all_ready = all(
        status["rag_ready"]
        for status in statuses
    )

    return all_ready, statuses


def ask_pdf_fulltext_tool(
    question: str,
    document_id: int | None,
    top_k: int = 6,
) -> dict[str, Any]:
    """
    根据已经上传的PDF全文回答问题。

    该工具内部执行：
    1. FTS5关键词检索；
    2. 本地向量语义检索；
    3. RRF混合排序；
    4. 调用个人大模型生成回答；
    5. 校验[S1]格式引用；
    6. 根据数据库页码生成来源列表。
    """

    question = question.strip()

    if not question:
        raise ValueError(
            "PDF全文问题不能为空。"
        )

    if (
        document_id is not None
        and document_id < 1
    ):
        raise ValueError(
            "document_id必须大于0或传null。"
        )

    if top_k < 1 or top_k > 8:
        raise ValueError(
            "top_k必须在1到8之间。"
        )

    settings = get_embedding_settings()

    readiness_information: (
        dict[str, Any]
        | list[dict[str, Any]]
    )

    if document_id is not None:
        readiness = get_pdf_readiness(
            document_id=document_id,
            embedding_model=settings.model,
        )

        readiness_information = (
            readiness
        )

        if not readiness["found"]:
            return {
                "ready": False,
                "question": question,
                "document_id": (
                    document_id
                ),
                "reason_code": (
                    "document_not_found"
                ),
                "message": (
                    readiness["message"]
                ),
            }

        if not readiness["rag_ready"]:
            return {
                "ready": False,
                "question": question,
                "document_id": (
                    document_id
                ),
                "reason_code": (
                    "document_not_ready"
                ),
                "document_status": (
                    readiness
                ),
                "message": (
                    readiness["message"]
                ),
            }

    else:
        (
            all_ready,
            statuses,
        ) = validate_all_documents_ready(
            embedding_model=(
                settings.model
            )
        )

        readiness_information = (
            statuses
        )

        if not statuses:
            return {
                "ready": False,
                "question": question,
                "document_id": None,
                "reason_code": (
                    "no_pdf_documents"
                ),
                "message": (
                    "当前没有已经上传并解析的PDF。"
                ),
            }

        if not all_ready:
            unready_documents = [
                {
                    "document_id": (
                        status[
                            "document_id"
                        ]
                    ),
                    "title": status.get(
                        "title"
                    ),
                    "message": status.get(
                        "message"
                    ),
                }
                for status in statuses
                if not status[
                    "rag_ready"
                ]
            ]

            return {
                "ready": False,
                "question": question,
                "document_id": None,
                "reason_code": (
                    "some_documents_not_ready"
                ),
                "unready_documents": (
                    unready_documents
                ),
                "message": (
                    "跨文档全文问答要求所有参与PDF"
                    "都完成分块和向量生成。"
                ),
            }

    result = run_logged_rag_question(
        question=question,
        document_id=document_id,
        top_k=top_k,
        candidate_limit=20,
        max_context_chars=14000,
    )

    grounded_answer = str(
        result["display_text"]
    ).strip()

    return {
        "ready": True,
        "question": question,
        "document_id": document_id,
        "grounded_answer": (
            grounded_answer
        ),
        "used_model": result.get(
            "used_model"
        ),
        "retrieval_method": (
            result.get(
                "retrieval_method"
            )
        ),
        "retrieved_candidate_count": (
            result.get(
                "retrieved_candidate_count"
            )
        ),
        "source_count": result.get(
            "source_count"
        ),
        "citation_validation_passed": (
            result.get(
                "citation_validation_passed"
            )
        ),
        "cited_source_ids": (
            result.get(
                "cited_source_ids",
                [],
            )
        ),
        "references": result.get(
            "references",
            [],
        ),
        "document_readiness": (
            readiness_information
        ),
        "must_copy_grounded_answer_verbatim": (
            True
        ),
        "response_policy": (
            "grounded_answer已经由RAG链基于原文生成，"
            "并经过引用编号校验。"
            "外层Agent必须原样输出grounded_answer，"
            "不得改写、概括、扩展或补充事实。"
        ),
    }