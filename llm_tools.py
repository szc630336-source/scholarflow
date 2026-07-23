from __future__ import annotations
from research_tools import (
    search_verify_save_papers_tool,
)
import json
from collections.abc import Callable
from typing import Any

from database_tools import (
    count_library_tool,
    get_paper_by_doi_tool,
    get_paper_by_id_tool,
    prepare_delete_paper_tool,
    search_library_tool,
)
from rag_agent_tools import (
    ask_pdf_fulltext_tool,
    list_pdf_documents_tool,
)


# ============================================================
# 1. 工具 Schema
# ============================================================
#
# 这些内容不是工具的实际代码。
# 它们是给大模型看的“工具使用说明书”。
#
# 大模型通过以下信息判断：
# - 工具叫什么；
# - 工具有什么作用；
# - 工具需要哪些参数；
# - 参数是什么类型。
# ============================================================

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "search_verify_save_papers",
        "description": (
            "从互联网搜索新的学术论文。"
            "该工具内部使用OpenAlex搜索，"
            "使用Crossref核验元数据，"
            "并将结果保存或更新到ScholarFlow SQLite数据库。"
            "当用户要求在线搜索、寻找新文献、"
            "补充文献或搜索本地库之外的论文时使用。"
            "keyword必须使用简洁的英文学术检索词；"
            "用户使用中文描述主题时，先转换成英文关键词。"
            "该工具只能核验元数据，不能代表已经阅读论文全文。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "用于OpenAlex搜索的英文学术关键词，"
                        "例如geopolitical risk maritime shipping。"
                    ),
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": (
                        "最多搜索多少篇论文。"
                        "用户没有指定时传3。"
                    ),
                },
            },
            "required": [
                "keyword",
                "limit",
            ],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "count_library",
        "description": (
            "统计ScholarFlow本地文献数据库中的论文总数。"
            "当用户询问文献库有多少篇论文时使用。"
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "search_library",
        "description": (
            "搜索ScholarFlow本地文献数据库。"
            "可以按照关键词、核验状态、年份范围、"
            "期刊和是否有DOI进行筛选。"
            "查询结果按照数据库更新时间从新到旧排列。"
            "当用户要求查看刚才或最近保存的论文时，"
            "keyword和其他筛选条件应传null。"
            "此工具只搜索已经保存到本地数据库的论文，"
            "不能搜索互联网中的新论文。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {
                    "type": ["string", "null"],
                    "description": (
                        "在题目、作者、期刊和DOI中搜索的关键词；"
                        "用户没有指定时传null。"
                    ),
                },
                "verification_status": {
                    "type": ["string", "null"],
                    "description": (
                        "核验状态，只能是verified、"
                        "partially_verified、not_verified、"
                        "no_doi、error或null。"
                    ),
                },
                "year_from": {
                    "type": ["integer", "null"],
                    "description": (
                        "最早出版年份；"
                        "用户没有指定时传null。"
                    ),
                },
                "year_to": {
                    "type": ["integer", "null"],
                    "description": (
                        "最晚出版年份；"
                        "用户没有指定时传null。"
                    ),
                },
                "journal": {
                    "type": ["string", "null"],
                    "description": (
                        "期刊名称筛选条件；"
                        "用户没有指定时传null。"
                    ),
                },
                "has_doi": {
                    "type": ["boolean", "null"],
                    "description": (
                        "true表示只查询有DOI的论文，"
                        "false表示只查询没有DOI的论文，"
                        "不限制时传null。"
                    ),
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "description": (
                        "最多返回多少篇论文。"
                        "用户没有指定时使用10。"
                    ),
                },
            },
            "required": [
                "keyword",
                "verification_status",
                "year_from",
                "year_to",
                "journal",
                "has_doi",
                "limit",
            ],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "get_paper_by_id",
        "description": (
            "根据ScholarFlow数据库主键ID，"
            "读取一篇论文的完整结构化信息。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "paper_id": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "论文在数据库中的数字ID。",
                },
            },
            "required": [
                "paper_id",
            ],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "get_paper_by_doi",
        "description": (
            "根据DOI查询ScholarFlow本地数据库中的论文。"
            "可以接受纯DOI或带https://doi.org/前缀的DOI。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "doi": {
                    "type": "string",
                    "minLength": 1,
                    "description": "需要查询的论文DOI。",
                },
            },
            "required": [
                "doi",
            ],
            "additionalProperties": False,
        },
        "strict": True,
    },
        {
        "type": "function",
        "name": "list_pdf_documents",
        "description": (
            "列出已经上传并解析到ScholarFlow中的PDF文档。"
            "返回文档ID、题目、文件名、DOI、页数、"
            "文本块数量、向量数量和RAG就绪状态。"
            "当用户询问上传了哪些PDF、有哪些全文文档、"
            "某份PDF是否可以进行全文问答时使用。"
            "该工具不是互联网搜索工具。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "description": (
                        "最多返回多少份PDF。"
                        "用户没有指定时传20。"
                    ),
                },
            },
            "required": [
                "limit",
            ],
            "additionalProperties": False,
        },
        "strict": True,
    },
        {
        "type": "function",
        "name": "ask_pdf_fulltext",
        "description": (
            "根据已经上传、解析、分块并生成向量的PDF全文回答问题。"
            "该工具内部执行关键词检索、语义向量检索、"
            "RRF混合检索、基于证据的答案生成和引用校验。"
            "当用户询问论文正文中的定义、理论、方法、数据、"
            "结果、结论、局限、建议、论证过程、作者观点，"
            "或者要求依据全文比较论文时使用。"
            "该工具会返回带[S1]来源编号以及论文题目、"
            "章节和页码的grounded_answer。"
            "不要用该工具搜索互联网新论文。"
            "不要用该工具回答仅涉及题目、作者、年份、"
            "期刊、DOI或核验状态的元数据问题。"
            "工具成功后，最终回答必须原样输出"
            "grounded_answer，不得改写或补充事实。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "需要根据PDF全文回答的问题。"
                        "保留用户原始问题的主要含义和语言。"
                    ),
                },
                "document_id": {
                    "type": [
                        "integer",
                        "null",
                    ],
                    "minimum": 1,
                    "description": (
                        "只查询一份PDF时传对应文档ID；"
                        "明确要求跨全部已上传PDF查询或比较时传null。"
                    ),
                },
                "top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 8,
                    "description": (
                        "最多发送给RAG回答模型的原文块数量。"
                        "用户没有指定时传6。"
                    ),
                },
            },
            "required": [
                "question",
                "document_id",
                "top_k",
            ],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "prepare_delete_paper",
        "description": (
            "准备删除本地数据库中的一篇论文。"
            "该工具只查询并展示待删除论文，"
            "不会真正执行删除。"
            "当用户明确要求删除某个数据库ID时使用。"
            "工具执行后必须要求用户输入“确认删除”或“取消删除”。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "paper_id": {
                    "type": "integer",
                    "minimum": 1,
                    "description": (
                        "准备删除的论文数据库ID。"
                    ),
                },
            },
            "required": [
                "paper_id",
            ],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

# ============================================================
# 2. 工具注册表
# ============================================================
#
# 左边是模型能够看到和返回的工具名称；
# 右边是真正执行任务的Python函数。
# ============================================================

TOOL_REGISTRY: dict[
    str,
    Callable[..., Any],
] = {
    "search_verify_save_papers":
        search_verify_save_papers_tool,

    "count_library": count_library_tool,
    "search_library": search_library_tool,
    "get_paper_by_id": get_paper_by_id_tool,
    "get_paper_by_doi": get_paper_by_doi_tool,
    "list_pdf_documents":list_pdf_documents_tool,
    "ask_pdf_fulltext":ask_pdf_fulltext_tool,
    "prepare_delete_paper": prepare_delete_paper_tool,
}


def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
) -> str:
    """
    根据工具名称执行真正的Python函数。

    返回值统一转换为JSON字符串，
    方便交还给大模型。
    """

    tool_function = TOOL_REGISTRY.get(
        tool_name
    )

    if tool_function is None:
        return json.dumps(
            {
                "success": False,
                "error": (
                    f"不存在名为{tool_name}的工具。"
                ),
            },
            ensure_ascii=False,
        )

    try:
        result = tool_function(
            **arguments
        )

        return json.dumps(
            {
                "success": True,
                "data": result,
            },
            ensure_ascii=False,
            default=str,
        )

    except Exception as error:
        # 工具执行错误也返回给模型，
        # 让模型能够解释失败原因，
        # 而不是让整个Agent直接崩溃。
        return json.dumps(
            {
                "success": False,
                "error_type": type(error).__name__,
                "error": str(error),
            },
            ensure_ascii=False,
        )