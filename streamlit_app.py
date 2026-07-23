from __future__ import annotations

import inspect
import shutil
import tempfile
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from chunk_service import chunk_pdf_document
from database.chunk_repository import (
    count_document_chunks,
    get_document_chunk,
)
from database.embedding_repository import count_chunk_embeddings
from database.paper_repository import (
    count_papers,
    delete_paper_by_id,
    list_papers,
)
from database.rag_eval_repository import (
    get_eval_result_bundle,
    list_eval_cases,
    list_unreviewed_results,
)
from embedding_service import generate_document_embeddings
from llm_tools import TOOLS, TOOL_REGISTRY
from pdf_service import import_pdf
from rag_agent_tools import list_pdf_documents_tool
from rag_evaluation_service import (
    get_rag_eval_summary,
    run_logged_rag_question,
    submit_human_review,
)
from database.streamlit_agent_repository import (
    create_agent_session,
    get_agent_persistence_summary,
    get_agent_session,
    get_agent_tool_call,
    init_streamlit_agent_tables,
    list_agent_messages,
    list_agent_sessions,
    list_agent_tool_calls,
    list_distinct_tool_names,
    list_feedback_records,
    save_message_feedback,
    set_agent_session_archived,
    update_agent_session_title,
)
from database.scholarflow_config_repository import (
    get_setting_definitions,
    init_scholarflow_config_tables,
    list_setting_history,
    reset_settings,
    update_settings,
)
from llm_client import get_llm_settings
from scholarflow_deployment import (
    run_deployment_checks,
    summarize_deployment_checks,
)
from scholarflow_export_service import build_log_export_zip
from scholarflow_runtime_config import (
    get_model_choices,
    get_safe_runtime_snapshot,
    load_runtime_config,
)
from streamlit_agent_service import run_persisted_agent_turn
from streamlit_cache import (
    cache_bucket,
    cached_agent_summary,
    cached_home_counts,
    cached_pdf_statuses,
    cached_rag_summary,
    clear_scholarflow_caches,
)


PROJECT_ROOT = Path(__file__).resolve().parent
UPLOAD_TEMP_ROOT = PROJECT_ROOT / "data" / "streamlit_uploads"


# -----------------------------------------------------------------------------
# 通用辅助函数
# -----------------------------------------------------------------------------


def to_python(value: Any) -> Any:
    """把Pydantic、dataclass、sqlite3.Row等对象转换为普通Python对象。"""

    if value is None:
        return None

    if hasattr(value, "model_dump"):
        return to_python(value.model_dump())

    if is_dataclass(value):
        return to_python(asdict(value))

    if isinstance(value, dict):
        return {
            str(key): to_python(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [to_python(item) for item in value]

    try:
        keys = value.keys()
    except (AttributeError, TypeError):
        return value

    try:
        return {
            str(key): to_python(value[key])
            for key in keys
        }
    except (KeyError, TypeError):
        return value


def as_record_list(value: Any) -> list[dict[str, Any]]:
    """尽量将后端返回值转换为记录列表。"""

    converted = to_python(value)

    if converted is None:
        return []

    if isinstance(converted, list):
        return [
            item
            for item in converted
            if isinstance(item, dict)
        ]

    if isinstance(converted, dict):
        for key in (
            "papers",
            "results",
            "items",
            "documents",
            "records",
        ):
            candidate = converted.get(key)
            if isinstance(candidate, list):
                return [
                    item
                    for item in candidate
                    if isinstance(item, dict)
                ]

        return [converted]

    return []


def safe_dataframe(
    records: list[dict[str, Any]],
    preferred_columns: list[str] | None = None,
) -> pd.DataFrame:
    """构造适合Streamlit展示的DataFrame。"""

    if not records:
        return pd.DataFrame()

    dataframe = pd.DataFrame(records)

    for column in dataframe.columns:
        dataframe[column] = dataframe[column].map(
            lambda value: ", ".join(str(item) for item in value)
            if isinstance(value, list)
            else value
        )

    if preferred_columns:
        existing = [
            column
            for column in preferred_columns
            if column in dataframe.columns
        ]
        remaining = [
            column
            for column in dataframe.columns
            if column not in existing
        ]
        dataframe = dataframe[existing + remaining]

    return dataframe


def format_percent(value: Any) -> str:
    if value is None:
        return "暂无数据"

    return f"{float(value) * 100:.2f}%"


def format_score(value: Any, suffix: str = "") -> str:
    if value is None:
        return "暂无数据"

    return f"{float(value):.4f}{suffix}"


def get_tool_schema(tool_name: str) -> dict[str, Any]:
    for tool in TOOLS:
        if tool.get("name") == tool_name:
            return tool

    raise RuntimeError(f"没有找到工具Schema：{tool_name}")


def call_online_research_tool(
    query: str,
    result_count: int,
) -> Any:
    """
    根据llm_tools中的真实Schema调用在线搜索工具，
    避免在界面层硬编码参数名。
    """

    tool_name = "search_verify_save_papers"

    if tool_name not in TOOL_REGISTRY:
        raise RuntimeError(
            "TOOL_REGISTRY中没有注册search_verify_save_papers。"
        )

    schema = get_tool_schema(tool_name)
    parameters = schema.get("parameters", {})
    properties = parameters.get("properties", {})
    required = parameters.get("required", [])

    query_candidates = (
        "query",
        "search_query",
        "topic",
        "keywords",
    )
    count_candidates = (
        "limit",
        "max_results",
        "result_count",
        "count",
        "per_page",
    )

    arguments: dict[str, Any] = {}

    for name in query_candidates:
        if name in properties:
            arguments[name] = query
            break

    for name in count_candidates:
        if name in properties:
            arguments[name] = result_count
            break

    for name in required:
        if name in arguments:
            continue

        property_schema = properties.get(name, {})
        property_type = property_schema.get("type")

        if property_type == "string":
            arguments[name] = query
        elif property_type == "integer":
            arguments[name] = result_count
        elif property_type == "boolean":
            arguments[name] = True
        elif "default" in property_schema:
            arguments[name] = property_schema["default"]
        else:
            raise RuntimeError(
                f"界面无法自动确定工具必填参数：{name}。"
                "请检查llm_tools.py中的工具Schema。"
            )

    callable_tool = TOOL_REGISTRY[tool_name]
    signature = inspect.signature(callable_tool)

    accepted_arguments = {
        name: value
        for name, value in arguments.items()
        if name in signature.parameters
        or any(
            parameter.kind
            == inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
    }

    return callable_tool(**accepted_arguments)


def load_pdf_statuses() -> dict[str, Any]:
    config = load_runtime_config()
    if config.cache_enabled:
        return to_python(
            cached_pdf_statuses(
                cache_bucket(config.cache_ttl_seconds)
            )
        )
    return to_python(list_pdf_documents_tool(limit=50))


def load_rag_summary() -> dict[str, Any]:
    config = load_runtime_config()
    if config.cache_enabled:
        return to_python(
            cached_rag_summary(
                cache_bucket(config.cache_ttl_seconds)
            )
        )
    return to_python(get_rag_eval_summary())


def load_agent_summary() -> dict[str, Any]:
    config = load_runtime_config()
    if config.cache_enabled:
        return to_python(
            cached_agent_summary(
                cache_bucket(config.cache_ttl_seconds)
            )
        )
    return to_python(get_agent_persistence_summary())


def load_home_counts() -> dict[str, Any]:
    config = load_runtime_config()
    if config.cache_enabled:
        return to_python(
            cached_home_counts(
                cache_bucket(config.cache_ttl_seconds)
            )
        )
    return {
        "paper_count": count_papers(),
        "chunk_count": count_document_chunks(),
        "embedding_count": count_chunk_embeddings(),
    }


def display_app_header() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1500px;
        }
        [data-testid="stMetric"] {
            border: 1px solid rgba(128, 128, 128, 0.22);
            border-radius: 12px;
            padding: 0.8rem 1rem;
        }
        .scholarflow-note {
            border-left: 4px solid #6c7cff;
            padding: 0.65rem 0.9rem;
            background: rgba(108, 124, 255, 0.08);
            border-radius: 0 8px 8px 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("## ScholarFlow")
    st.sidebar.caption("学术文献搜索、PDF全文RAG与评估系统")

    try:
        runtime_config = load_runtime_config()
        st.sidebar.caption(
            "Agent模型："
            f"{runtime_config.effective_agent_model}｜"
            f"RAG Top K：{runtime_config.rag_top_k}"
        )
    except Exception:
        pass


# -----------------------------------------------------------------------------
# 首页
# -----------------------------------------------------------------------------


def home_page() -> None:
    st.title("ScholarFlow")
    st.caption("从在线文献发现到PDF全文问答与RAG评估的一体化工作台")

    try:
        home_counts = load_home_counts()
        paper_count = home_counts.get("paper_count")
    except Exception:
        home_counts = {}
        paper_count = None

    try:
        pdf_status = load_pdf_statuses()
    except Exception as error:
        pdf_status = {
            "document_count": 0,
            "rag_ready_count": 0,
            "documents": [],
            "error": str(error),
        }

    chunk_count = home_counts.get("chunk_count")
    embedding_count = home_counts.get("embedding_count")

    try:
        summary = load_rag_summary()
    except Exception as error:
        summary = {"error": str(error)}

    first_row = st.columns(5)
    first_row[0].metric("论文记录", paper_count if paper_count is not None else "—")
    first_row[1].metric("PDF文档", pdf_status.get("document_count", 0))
    first_row[2].metric("RAG就绪PDF", pdf_status.get("rag_ready_count", 0))
    first_row[3].metric("文本块", chunk_count if chunk_count is not None else "—")
    first_row[4].metric("本地向量", embedding_count if embedding_count is not None else "—")

    st.subheader("RAG评估概览")

    second_row = st.columns(5)
    second_row[0].metric("评估运行", summary.get("result_count", 0))
    second_row[1].metric(
        "检索命中率",
        format_percent(summary.get("retrieval_hit_rate")),
    )
    second_row[2].metric(
        "平均Recall@K",
        format_percent(summary.get("average_retrieval_recall")),
    )
    second_row[3].metric(
        "MRR",
        format_score(summary.get("mean_reciprocal_rank")),
    )
    second_row[4].metric(
        "引用有效率",
        format_percent(summary.get("citation_validity_rate")),
    )

    third_row = st.columns(4)
    third_row[0].metric(
        "引用准确率",
        format_percent(summary.get("average_citation_precision")),
    )
    third_row[1].metric(
        "引用召回率",
        format_percent(summary.get("average_citation_recall")),
    )
    third_row[2].metric(
        "人工忠实度",
        (
            f"{summary.get('average_faithfulness')}/4"
            if summary.get("average_faithfulness") is not None
            else "待评分"
        ),
    )
    third_row[3].metric(
        "平均端到端延迟",
        (
            f"{float(summary.get('average_latency_ms')) / 1000:.2f}s"
            if summary.get("average_latency_ms") is not None
            else "暂无数据"
        ),
    )

    st.markdown(
        """
        <div class="scholarflow-note">
        首页指标是当前本地评估集的工程基线，不等同于系统在所有论文、学科和问题上的通用准确率。
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("当前PDF处理状态")

    documents = pdf_status.get("documents", [])

    if documents:
        dataframe = safe_dataframe(
            documents,
            preferred_columns=[
                "document_id",
                "title",
                "page_count",
                "chunk_count",
                "embedding_count",
                "rag_ready",
                "needs_ocr_page_count",
            ],
        )
        st.dataframe(dataframe, width="stretch", hide_index=True)
    else:
        st.info("当前还没有可展示的PDF记录。")

    if pdf_status.get("error"):
        st.warning(f"PDF状态读取失败：{pdf_status['error']}")


# -----------------------------------------------------------------------------
# 在线论文搜索
# -----------------------------------------------------------------------------


def online_search_page() -> None:
    st.title("在线论文搜索")
    st.caption("通过现有OpenAlex → Crossref → SQLite高层工具搜索、核验并保存论文元数据")

    with st.form("online_research_form"):
        query = st.text_input(
            "研究主题或检索词",
            placeholder="例如：geopolitical conflict maritime shipping resilience",
        )
        result_count = st.number_input(
            "搜索数量",
            min_value=1,
            max_value=20,
            value=int(load_runtime_config().online_search_default_count),
            step=1,
        )
        submitted = st.form_submit_button("搜索、核验并保存", type="primary")

    if submitted:
        if not query.strip():
            st.error("检索词不能为空。")
            return

        try:
            with st.status("正在搜索并核验论文……", expanded=True) as status:
                result = call_online_research_tool(
                    query=query.strip(),
                    result_count=int(result_count),
                )
                status.update(label="在线文献处理完成", state="complete")

            converted = to_python(result)
            records = as_record_list(converted)

            clear_scholarflow_caches()
            st.success("搜索流程已经完成。")

            if records:
                st.dataframe(
                    safe_dataframe(
                        records,
                        preferred_columns=[
                            "id",
                            "title",
                            "authors",
                            "year",
                            "journal",
                            "doi",
                            "verification_status",
                        ],
                    ),
                    width="stretch",
                    hide_index=True,
                )

            with st.expander("查看完整工具结果"):
                st.json(converted)

        except Exception as error:
            st.error(f"在线搜索失败：{type(error).__name__}: {error}")

    st.info(
        "该页面搜索和保存的是论文元数据，不代表已经获得或阅读论文全文。"
    )


# -----------------------------------------------------------------------------
# 文献库管理
# -----------------------------------------------------------------------------


def library_page() -> None:
    st.title("本地文献库")
    st.caption("查看、筛选和安全删除papers表中的论文元数据")

    try:
        records = as_record_list(list_papers(limit=1000))
    except Exception as error:
        st.error(f"读取文献库失败：{type(error).__name__}: {error}")
        return

    keyword = st.text_input(
        "筛选关键词",
        placeholder="可输入题目、作者、期刊、DOI或核验状态",
    ).strip().casefold()

    filtered_records = records

    if keyword:
        filtered_records = []

        for record in records:
            searchable = " ".join(
                str(value)
                for value in record.values()
                if value is not None
            ).casefold()

            if keyword in searchable:
                filtered_records.append(record)

    metric_columns = st.columns(3)
    metric_columns[0].metric("论文总数", len(records))
    metric_columns[1].metric("当前筛选结果", len(filtered_records))
    metric_columns[2].metric(
        "含DOI记录",
        sum(1 for record in records if record.get("doi")),
    )

    if filtered_records:
        dataframe = safe_dataframe(
            filtered_records,
            preferred_columns=[
                "id",
                "title",
                "authors",
                "year",
                "journal",
                "doi",
                "verification_status",
                "citation_count",
            ],
        )
        st.dataframe(dataframe, width="stretch", hide_index=True)
    else:
        st.info("没有符合筛选条件的论文。")

    st.divider()
    st.subheader("安全删除论文元数据")
    st.warning(
        "删除只针对papers表中的元数据记录。必须准确输入“确认删除”才会执行。"
    )

    selectable_records = [
        record
        for record in records
        if record.get("id") is not None
    ]

    if not selectable_records:
        st.info("当前没有可删除的论文记录。")
        return

    label_to_record = {
        f"ID {record['id']}｜{record.get('title') or '未命名论文'}": record
        for record in selectable_records
    }

    selected_label = st.selectbox(
        "选择待删除记录",
        options=list(label_to_record.keys()),
    )
    selected_record = label_to_record[selected_label]

    st.write(
        {
            "数据库ID": selected_record.get("id"),
            "题目": selected_record.get("title"),
            "DOI": selected_record.get("doi"),
        }
    )

    with st.form("delete_paper_form"):
        confirmation = st.text_input(
            "输入确认文字",
            placeholder="确认删除",
        )
        delete_submitted = st.form_submit_button("删除该记录")

    if delete_submitted:
        if confirmation != "确认删除":
            st.error("确认文字不正确，未执行删除。")
            return

        try:
            deleted = delete_paper_by_id(int(selected_record["id"]))
            clear_scholarflow_caches()
            st.success(f"删除操作完成：{to_python(deleted)}")
            st.rerun()
        except Exception as error:
            st.error(f"删除失败：{type(error).__name__}: {error}")


# -----------------------------------------------------------------------------
# PDF上传与处理
# -----------------------------------------------------------------------------


def pdf_management_page() -> None:
    st.title("PDF上传与处理")
    st.caption("上传PDF后依次完成解析、章节感知分块和本地向量生成")

    st.subheader("上传PDF")

    with st.form("pdf_upload_form", clear_on_submit=False):
        uploaded_file = st.file_uploader(
            "选择PDF文件",
            type=["pdf"],
            accept_multiple_files=False,
        )
        enable_ocr = st.checkbox(
            "尝试OCR（仅扫描版PDF需要）",
            value=False,
        )
        ocr_language = st.text_input(
            "OCR语言",
            value="eng+chi_sim",
            disabled=not enable_ocr,
        )
        upload_submitted = st.form_submit_button("导入PDF", type="primary")

    if upload_submitted:
        if uploaded_file is None:
            st.error("请先选择PDF文件。")
        else:
            UPLOAD_TEMP_ROOT.mkdir(parents=True, exist_ok=True)
            temp_directory = Path(
                tempfile.mkdtemp(
                    prefix="scholarflow_",
                    dir=UPLOAD_TEMP_ROOT,
                )
            )
            safe_name = Path(uploaded_file.name).name
            temp_path = temp_directory / safe_name

            try:
                temp_path.write_bytes(uploaded_file.getvalue())

                with st.status("正在解析并导入PDF……", expanded=True) as status:
                    result = import_pdf(
                        source_path=temp_path,
                        enable_ocr=enable_ocr,
                        ocr_language=ocr_language.strip() or "eng",
                    )
                    status.update(label="PDF导入完成", state="complete")

                converted = to_python(result)
                st.session_state["last_pdf_import_result"] = converted

                document_id = converted.get("document_id") if isinstance(converted, dict) else None
                if document_id is not None:
                    st.session_state["last_imported_document_id"] = int(document_id)

                clear_scholarflow_caches()
                st.success("PDF已导入受管理的本地语料目录。")
                st.json(converted)

            except Exception as error:
                st.error(f"PDF导入失败：{type(error).__name__}: {error}")
            finally:
                shutil.rmtree(temp_directory, ignore_errors=True)

    st.divider()
    st.subheader("已导入PDF与RAG就绪状态")

    try:
        status_result = load_pdf_statuses()
        documents = status_result.get("documents", [])
    except Exception as error:
        st.error(f"读取PDF状态失败：{type(error).__name__}: {error}")
        return

    if not documents:
        st.info("当前还没有PDF，请先上传。")
        return

    st.dataframe(
        safe_dataframe(
            documents,
            preferred_columns=[
                "document_id",
                "title",
                "original_filename",
                "page_count",
                "chunk_count",
                "embedding_count",
                "rag_ready",
                "needs_ocr_page_count",
                "message",
            ],
        ),
        width="stretch",
        hide_index=True,
    )

    option_map = {
        f"ID {document['document_id']}｜{document.get('title') or document.get('original_filename')}": int(
            document["document_id"]
        )
        for document in documents
    }

    default_index = 0
    last_imported_id = st.session_state.get("last_imported_document_id")

    if last_imported_id is not None:
        labels = list(option_map.keys())
        for index, label in enumerate(labels):
            if option_map[label] == last_imported_id:
                default_index = index
                break

    selected_label = st.selectbox(
        "选择要处理的PDF",
        options=list(option_map.keys()),
        index=default_index,
    )
    document_id = option_map[selected_label]

    settings_columns = st.columns(2)
    target_chars = settings_columns[0].number_input(
        "目标文本块字符数",
        min_value=500,
        max_value=8000,
        value=1800,
        step=100,
    )
    overlap_chars = settings_columns[1].number_input(
        "重叠字符数",
        min_value=0,
        max_value=2000,
        value=250,
        step=50,
    )

    action_columns = st.columns(3)

    if action_columns[0].button("重新生成文本块", width="stretch"):
        try:
            with st.spinner("正在进行章节感知分块……"):
                result = chunk_pdf_document(
                    document_id=document_id,
                    target_chars=int(target_chars),
                    overlap_chars=int(overlap_chars),
                )
            clear_scholarflow_caches()
            st.success("文本块已重新生成。")
            st.json(to_python(result))
        except Exception as error:
            st.error(f"分块失败：{type(error).__name__}: {error}")

    if action_columns[1].button("补齐缺失向量", width="stretch"):
        try:
            with st.spinner("正在生成缺失的本地向量……"):
                result = generate_document_embeddings(
                    document_id=document_id,
                    force=False,
                )
            clear_scholarflow_caches()
            st.success("向量处理完成。")
            st.json(to_python(result))
        except Exception as error:
            st.error(f"向量生成失败：{type(error).__name__}: {error}")

    if action_columns[2].button("一键重建分块和向量", type="primary", width="stretch"):
        try:
            with st.status("正在重建RAG索引……", expanded=True) as status:
                st.write("1/2 正在重新分块")
                chunk_result = chunk_pdf_document(
                    document_id=document_id,
                    target_chars=int(target_chars),
                    overlap_chars=int(overlap_chars),
                )
                st.write("2/2 正在生成全部向量")
                embedding_result = generate_document_embeddings(
                    document_id=document_id,
                    force=True,
                )
                status.update(label="RAG索引重建完成", state="complete")

            clear_scholarflow_caches()
            st.success("该PDF已经完成分块和向量生成。")
            st.json(
                {
                    "chunking": to_python(chunk_result),
                    "embedding": to_python(embedding_result),
                }
            )
        except Exception as error:
            st.error(f"一键处理失败：{type(error).__name__}: {error}")




# -----------------------------------------------------------------------------
# 统一Agent研究工作台
# -----------------------------------------------------------------------------


def _format_agent_session_label(session: dict[str, Any]) -> str:
    """构造会话列表中的简洁标签。"""

    title = str(
        session.get("title")
        or "新对话"
    )

    if len(title) > 28:
        title = title[:27] + "…"

    archived_mark = (
        "｜已归档"
        if session.get("is_archived")
        else ""
    )

    return (
        f"{title}{archived_mark}\n"
        f"{session.get('message_count', 0)}条消息｜"
        f"{session.get('tool_call_count', 0)}次工具"
    )


def _render_agent_feedback_form(
    *,
    session_id: str,
    message: dict[str, Any],
) -> None:
    """为一条助手回答显示并保存用户反馈。"""

    message_id = int(message["id"])
    existing = message.get("feedback") or {}

    rating_to_label = {
        None: "请选择",
        "helpful": "有帮助",
        "not_helpful": "需改进",
    }
    label_to_rating = {
        label: rating
        for rating, label
        in rating_to_label.items()
    }

    current_label = rating_to_label.get(
        existing.get("rating"),
        "请选择",
    )

    with st.expander(
        "评价这条回答",
        expanded=False,
    ):
        if existing:
            st.caption(
                "当前评价："
                f"{current_label}｜"
                f"更新时间："
                f"{existing.get('updated_at')}"
            )

        with st.form(
            f"agent_feedback_form_{message_id}"
        ):
            rating_label = st.selectbox(
                "这条回答是否有帮助？",
                options=[
                    "请选择",
                    "有帮助",
                    "需改进",
                ],
                index=[
                    "请选择",
                    "有帮助",
                    "需改进",
                ].index(current_label),
            )

            reason = st.text_input(
                "原因标签",
                value=str(
                    existing.get("reason")
                    or ""
                ),
                placeholder=(
                    "例如：引用可靠、内容不完整、"
                    "工具选择错误"
                ),
            )

            comment = st.text_area(
                "补充说明",
                value=str(
                    existing.get("comment")
                    or ""
                ),
                placeholder=(
                    "说明这条回答哪里好，"
                    "或具体需要怎样改进。"
                ),
            )

            submitted = st.form_submit_button(
                "保存反馈"
            )

        if submitted:
            rating = label_to_rating[
                rating_label
            ]

            if rating is None:
                st.error("请先选择有帮助或需改进。")
                return

            save_message_feedback(
                session_id=session_id,
                message_id=message_id,
                rating=rating,
                reason=reason.strip() or None,
                comment=comment.strip() or None,
            )

            clear_scholarflow_caches()
            st.success("反馈已保存。")
            st.rerun()


def agent_workspace_page() -> None:
    st.title("Agent研究工作台")
    st.caption(
        "对话、工具调用和用户反馈均持久化到SQLite；"
        "重新打开浏览器后仍可恢复历史会话。"
    )

    runtime_config = load_runtime_config()
    model_choices = get_model_choices()
    effective_model = runtime_config.effective_agent_model
    if effective_model not in model_choices:
        model_choices = [effective_model, *model_choices]

    with st.expander("本轮Agent运行参数", expanded=False):
        parameter_columns = st.columns(4)
        selected_agent_model = parameter_columns[0].selectbox(
            "外层Agent模型",
            options=model_choices,
            index=model_choices.index(effective_model),
            help="只覆盖外层工具选择Agent；PDF全文RAG回答模型仍使用LLM_MODEL。",
        )
        agent_history_limit = int(parameter_columns[1].number_input(
            "历史消息数量",
            min_value=4,
            max_value=100,
            value=int(runtime_config.agent_max_history_messages),
            step=2,
        ))
        agent_tool_rounds = int(parameter_columns[2].number_input(
            "最大工具轮数",
            min_value=1,
            max_value=20,
            value=int(runtime_config.agent_max_tool_rounds),
            step=1,
        ))
        agent_rag_top_k = int(parameter_columns[3].number_input(
            "全文工具Top K",
            min_value=1,
            max_value=12,
            value=int(runtime_config.agent_rag_top_k),
            step=1,
        ))

    init_streamlit_agent_tables()

    flash_message = st.session_state.pop(
        "agent_workspace_flash",
        None,
    )

    if flash_message:
        if flash_message.get("type") == "error":
            st.error(flash_message["text"])
        else:
            st.success(flash_message["text"])

    session_column, chat_column = st.columns(
        [1.1, 3.4],
        gap="large",
    )

    with session_column:
        st.subheader("会话")

        if st.button(
            "新建对话",
            type="primary",
            width="stretch",
        ):
            new_session_id = (
                create_agent_session()
            )
            st.session_state[
                "current_agent_session_id"
            ] = new_session_id
            st.rerun()

        show_archived = st.checkbox(
            "显示已归档会话",
            value=False,
        )

        session_keyword = st.text_input(
            "筛选会话",
            placeholder="输入标题关键词",
        ).strip().casefold()

        sessions = list_agent_sessions(
            include_archived=show_archived,
            limit=100,
        )

        filtered_sessions = [
            session
            for session in sessions
            if (
                not session_keyword
                or session_keyword
                in str(
                    session.get("title", "")
                ).casefold()
            )
        ]

        current_session_id = (
            st.session_state.get(
                "current_agent_session_id"
            )
        )

        current_session = (
            get_agent_session(
                current_session_id
            )
            if current_session_id
            else None
        )

        if current_session is None:
            active_sessions = [
                session
                for session in sessions
                if not session["is_archived"]
            ]

            if active_sessions:
                current_session_id = (
                    active_sessions[0]["id"]
                )
            else:
                current_session_id = (
                    create_agent_session()
                )

            st.session_state[
                "current_agent_session_id"
            ] = current_session_id
            current_session = get_agent_session(
                current_session_id
            )

        st.caption(
            f"共{len(sessions)}个可见会话"
        )

        if not filtered_sessions:
            st.info("没有符合条件的会话。")

        for session in filtered_sessions:
            is_current = (
                session["id"]
                == current_session_id
            )

            button_type = (
                "primary"
                if is_current
                else "secondary"
            )

            if st.button(
                _format_agent_session_label(
                    session
                ),
                key=(
                    "open_agent_session_"
                    f"{session['id']}"
                ),
                type=button_type,
                width="stretch",
            ):
                st.session_state[
                    "current_agent_session_id"
                ] = session["id"]
                st.rerun()

        st.divider()

        if current_session:
            if current_session["is_archived"]:
                if st.button(
                    "恢复当前会话",
                    width="stretch",
                ):
                    set_agent_session_archived(
                        current_session_id,
                        False,
                    )
                    st.rerun()
            else:
                if st.button(
                    "归档当前会话",
                    width="stretch",
                ):
                    set_agent_session_archived(
                        current_session_id,
                        True,
                    )
                    st.session_state.pop(
                        "current_agent_session_id",
                        None,
                    )
                    st.rerun()

    with chat_column:
        current_session = get_agent_session(
            current_session_id
        )

        if current_session is None:
            st.error("当前会话不存在。")
            return

        title_columns = st.columns(
            [4, 1]
        )

        with title_columns[0].form(
            "rename_agent_session_form"
        ):
            new_title = st.text_input(
                "会话标题",
                value=current_session["title"],
                label_visibility="collapsed",
            )
            rename_submitted = (
                st.form_submit_button(
                    "保存标题"
                )
            )

        if rename_submitted:
            update_agent_session_title(
                current_session_id,
                new_title,
            )
            st.rerun()

        show_tool_details = (
            title_columns[1].toggle(
                "工具详情",
                value=bool(runtime_config.show_tool_details_default),
            )
        )

        st.caption(
            f"会话ID：{current_session_id}｜"
            f"创建：{current_session['created_at']}｜"
            f"最近更新：{current_session['updated_at']}"
        )

        quick_columns = st.columns(4)
        quick_prompt: str | None = None

        if quick_columns[0].button(
            "查看上传PDF",
            width="stretch",
        ):
            quick_prompt = (
                "列出我已经上传并解析的PDF，"
                "并说明哪些可以进行全文问答。"
            )

        if quick_columns[1].button(
            "全文问答",
            width="stretch",
        ):
            quick_prompt = (
                "根据文档ID 1的全文，"
                "总结文章提出的文献综述三阶段模型。"
            )

        if quick_columns[2].button(
            "查询文献库",
            width="stretch",
        ):
            quick_prompt = (
                "本地文献库现在有多少篇论文？"
            )

        if quick_columns[3].button(
            "在线搜索",
            width="stretch",
        ):
            quick_prompt = (
                "帮我在线搜索1篇有关"
                "RAG评估方法的论文，"
                "核验元数据并保存。"
            )

        st.divider()

        messages = list_agent_messages(
            current_session_id,
            limit=500,
        )

        tool_calls = list_agent_tool_calls(
            session_id=current_session_id,
            limit=1000,
            include_payloads=True,
        )

        traces_by_message: dict[
            int,
            list[dict[str, Any]],
        ] = {}

        for trace in reversed(tool_calls):
            traces_by_message.setdefault(
                int(
                    trace[
                        "assistant_message_id"
                    ]
                ),
                [],
            ).append(trace)

        if not messages:
            st.markdown(
                """
                <div class="scholarflow-note">
                当前会话还没有消息。直接输入自然语言任务，
                Agent会自动选择在线搜索、本地元数据或PDF全文工具。
                </div>
                """,
                unsafe_allow_html=True,
            )

        for message in messages:
            with st.chat_message(
                message["role"]
            ):
                st.markdown(
                    message["content"]
                )

                if message["role"] != "assistant":
                    continue

                run_information = {
                    "message_id": message["id"],
                    "model_name": (
                        message.get("model_name")
                    ),
                    "latency_ms": (
                        message.get("latency_ms")
                    ),
                    **(
                        message.get("metadata")
                        or {}
                    ),
                }

                with st.expander(
                    "运行信息",
                    expanded=False,
                ):
                    st.json(run_information)

                message_traces = (
                    traces_by_message.get(
                        int(message["id"]),
                        [],
                    )
                )

                if (
                    show_tool_details
                    and message_traces
                ):
                    with st.expander(
                        "Agent工具调用详情",
                        expanded=False,
                    ):
                        for index, trace in enumerate(
                            message_traces,
                            start=1,
                        ):
                            st.markdown(
                                f"**{index}. "
                                f"{trace['tool_name']}**"
                            )
                            st.caption(
                                "成功："
                                f"{trace['success']}｜"
                                "耗时："
                                f"{trace.get('duration_ms')}ms｜"
                                "轮次："
                                f"{trace['round_number']}"
                            )
                            st.caption("工具参数")
                            st.json(
                                trace.get(
                                    "arguments",
                                    {},
                                )
                            )
                            st.caption("工具结果")
                            st.json(
                                trace.get("output")
                            )

                            if index < len(
                                message_traces
                            ):
                                st.divider()

                _render_agent_feedback_form(
                    session_id=(
                        current_session_id
                    ),
                    message=message,
                )

        typed_prompt = st.chat_input(
            "输入需要Agent完成的学术任务"
        )

        prompt = quick_prompt or typed_prompt

        if not prompt:
            return

        try:
            with st.status(
                "Agent正在读取历史并调用工具……",
                expanded=True,
            ) as status:
                result = (
                    run_persisted_agent_turn(
                        session_id=(
                            current_session_id
                        ),
                        user_content=prompt,
                        maximum_history_messages=agent_history_limit,
                        maximum_tool_rounds=agent_tool_rounds,
                        model_override=selected_agent_model,
                        default_rag_top_k=agent_rag_top_k,
                    )
                )

                tool_names = [
                    str(
                        trace.get("tool_name")
                    )
                    for trace in result.get(
                        "tool_traces",
                        [],
                    )
                ]

                if tool_names:
                    st.write(
                        "本轮调用工具："
                        + " → ".join(tool_names)
                    )
                else:
                    st.write(
                        "本轮无需调用工具。"
                    )

                status.update(
                    label="Agent任务完成并已保存",
                    state="complete",
                )

            clear_scholarflow_caches()
            st.session_state[
                "agent_workspace_flash"
            ] = {
                "type": "success",
                "text": (
                    "回答、工具调用和运行信息"
                    "已保存到SQLite。"
                ),
            }
            st.rerun()

        except Exception as error:
            st.session_state[
                "agent_workspace_flash"
            ] = {
                "type": "error",
                "text": (
                    f"{type(error).__name__}: "
                    f"{error}"
                ),
            }
            st.rerun()


def agent_audit_page() -> None:
    st.title("Agent审计与反馈")
    st.caption(
        "查看持久化会话、工具调用成功率、工具输入输出和用户反馈。"
    )

    init_streamlit_agent_tables()

    summary = load_agent_summary()

    metric_columns = st.columns(6)
    metric_columns[0].metric(
        "会话总数",
        summary["session_count"],
    )
    metric_columns[1].metric(
        "消息数量",
        summary["message_count"],
    )
    metric_columns[2].metric(
        "工具调用",
        summary["tool_call_count"],
    )
    metric_columns[3].metric(
        "工具成功率",
        format_percent(
            summary["tool_success_rate"]
        ),
    )
    metric_columns[4].metric(
        "用户反馈",
        summary["feedback_count"],
    )
    metric_columns[5].metric(
        "有帮助率",
        format_percent(
            summary["helpful_rate"]
        ),
    )

    st.caption(
        "平均Agent延迟："
        f"{summary['average_agent_latency_ms']}ms｜"
        "平均工具耗时："
        f"{summary['average_tool_duration_ms']}ms"
    )

    tool_tab, feedback_tab, session_tab = st.tabs(
        [
            "工具调用审计",
            "用户反馈",
            "会话概览",
        ]
    )

    sessions = list_agent_sessions(
        include_archived=True,
        limit=500,
    )

    session_options = {
        "全部会话": None,
        **{
            f"{session['title']}｜{session['id'][:8]}": (
                session["id"]
            )
            for session in sessions
        },
    }

    with tool_tab:
        filter_columns = st.columns(
            [2, 2, 1, 1]
        )

        selected_session_label = (
            filter_columns[0].selectbox(
                "会话",
                options=list(
                    session_options.keys()
                ),
                key="audit_tool_session",
            )
        )

        tool_names = list_distinct_tool_names()
        selected_tool = (
            filter_columns[1].selectbox(
                "工具",
                options=["全部工具", *tool_names],
            )
        )

        success_label = (
            filter_columns[2].selectbox(
                "状态",
                options=[
                    "全部",
                    "成功",
                    "失败",
                ],
            )
        )

        audit_limit = int(
            filter_columns[3].number_input(
                "数量",
                min_value=10,
                max_value=1000,
                value=int(load_runtime_config().audit_default_limit),
                step=10,
            )
        )

        success_filter = {
            "全部": None,
            "成功": True,
            "失败": False,
        }[success_label]

        calls = list_agent_tool_calls(
            session_id=session_options[
                selected_session_label
            ],
            tool_name=(
                None
                if selected_tool == "全部工具"
                else selected_tool
            ),
            success=success_filter,
            limit=audit_limit,
            include_payloads=False,
        )

        if not calls:
            st.info("没有符合条件的工具调用。")
        else:
            st.dataframe(
                safe_dataframe(
                    calls,
                    preferred_columns=[
                        "id",
                        "created_at",
                        "session_title",
                        "tool_name",
                        "success",
                        "duration_ms",
                        "round_number",
                        "assistant_message_id",
                    ],
                ),
                width="stretch",
                hide_index=True,
            )

            call_label_map = {
                (
                    f"调用ID {call['id']}｜"
                    f"{call['tool_name']}｜"
                    f"{call['session_title']}"
                ): int(call["id"])
                for call in calls
            }

            selected_call_label = st.selectbox(
                "查看完整调用记录",
                options=list(
                    call_label_map.keys()
                ),
            )

            call_detail = get_agent_tool_call(
                call_label_map[
                    selected_call_label
                ]
            )

            if call_detail:
                detail_columns = st.columns(2)

                with detail_columns[0]:
                    st.markdown("**工具参数**")
                    st.json(
                        call_detail["arguments"]
                    )

                with detail_columns[1]:
                    st.markdown("**工具结果**")
                    st.json(
                        call_detail["output"]
                    )

                with st.expander(
                    "对应助手回答"
                ):
                    st.markdown(
                        call_detail[
                            "assistant_content"
                        ]
                    )

    with feedback_tab:
        feedback_filter_columns = (
            st.columns([2, 1, 1])
        )

        feedback_session_label = (
            feedback_filter_columns[0]
            .selectbox(
                "会话",
                options=list(
                    session_options.keys()
                ),
                key="audit_feedback_session",
            )
        )

        feedback_rating_label = (
            feedback_filter_columns[1]
            .selectbox(
                "评价",
                options=[
                    "全部",
                    "有帮助",
                    "需改进",
                ],
            )
        )

        feedback_limit = int(
            feedback_filter_columns[2]
            .number_input(
                "数量",
                min_value=10,
                max_value=1000,
                value=int(load_runtime_config().audit_default_limit),
                step=10,
                key="feedback_limit",
            )
        )

        rating_filter = {
            "全部": None,
            "有帮助": "helpful",
            "需改进": "not_helpful",
        }[feedback_rating_label]

        feedback_records = (
            list_feedback_records(
                session_id=session_options[
                    feedback_session_label
                ],
                rating=rating_filter,
                limit=feedback_limit,
            )
        )

        if not feedback_records:
            st.info("当前没有符合条件的反馈。")
        else:
            st.dataframe(
                safe_dataframe(
                    feedback_records,
                    preferred_columns=[
                        "updated_at",
                        "session_title",
                        "message_id",
                        "rating",
                        "reason",
                        "comment",
                        "model_name",
                        "latency_ms",
                        "message_preview",
                    ],
                ),
                width="stretch",
                hide_index=True,
            )

    with session_tab:
        if not sessions:
            st.info("当前还没有持久化会话。")
        else:
            st.dataframe(
                safe_dataframe(
                    sessions,
                    preferred_columns=[
                        "title",
                        "is_archived",
                        "message_count",
                        "tool_call_count",
                        "feedback_count",
                        "created_at",
                        "updated_at",
                        "id",
                    ],
                ),
                width="stretch",
                hide_index=True,
            )


# -----------------------------------------------------------------------------
# RAG聊天
# -----------------------------------------------------------------------------


def rag_chat_page() -> None:
    st.title("PDF全文RAG问答")
    st.caption("混合检索 → 原文约束回答 → 引用校验 → 题目、章节和页码来源")

    runtime_config = load_runtime_config()
    llm_settings = get_llm_settings()
    st.caption(f"当前RAG回答模型：{llm_settings.model}")

    try:
        status_result = load_pdf_statuses()
        documents = status_result.get("documents", [])
    except Exception as error:
        st.error(f"读取PDF状态失败：{type(error).__name__}: {error}")
        return

    ready_documents = [
        document
        for document in documents
        if document.get("rag_ready")
    ]

    if not ready_documents:
        st.warning("当前没有完成分块和向量生成的PDF。")
        return

    selection_map: dict[str, int | None] = {
        f"ID {document['document_id']}｜{document.get('title') or document.get('original_filename')}": int(
            document["document_id"]
        )
        for document in ready_documents
    }

    if len(ready_documents) > 1 and len(ready_documents) == len(documents):
        selection_map = {
            "全部已上传PDF（跨文档）": None,
            **selection_map,
        }

    control_columns = st.columns([4, 1])
    selected_label = control_columns[0].selectbox(
        "问答范围",
        options=list(selection_map.keys()),
    )
    clear_chat = control_columns[1].button("清空对话", width="stretch")

    with st.expander("检索与上下文参数", expanded=False):
        retrieval_columns = st.columns(3)
        top_k = int(retrieval_columns[0].number_input(
            "Top K",
            min_value=1,
            max_value=12,
            value=int(runtime_config.rag_top_k),
            step=1,
        ))
        candidate_limit = int(retrieval_columns[1].number_input(
            "候选文本块数量",
            min_value=max(5, top_k),
            max_value=100,
            value=max(int(runtime_config.rag_candidate_limit), top_k),
            step=5,
        ))
        max_context_chars = int(retrieval_columns[2].number_input(
            "最大证据字符数",
            min_value=2000,
            max_value=80000,
            value=int(runtime_config.rag_max_context_chars),
            step=1000,
        ))

    document_id = selection_map[selected_label]
    chat_key = f"rag_chat_messages_{document_id if document_id is not None else 'all'}"

    if clear_chat:
        st.session_state[chat_key] = []
        st.rerun()

    if chat_key not in st.session_state:
        st.session_state[chat_key] = []

    messages = st.session_state[chat_key]

    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("meta"):
                with st.expander("运行信息"):
                    st.json(message["meta"])

            if message.get("sources"):
                with st.expander("本轮检索来源"):
                    st.dataframe(
                        safe_dataframe(
                            message["sources"],
                            preferred_columns=[
                                "source_id",
                                "document_title",
                                "section_title",
                                "start_page",
                                "end_page",
                                "chunk_id",
                                "semantic_score",
                                "hybrid_score",
                            ],
                        ),
                        width="stretch",
                        hide_index=True,
                    )

    prompt = st.chat_input("请输入需要根据PDF全文回答的问题")

    if prompt:
        user_message = {
            "role": "user",
            "content": prompt,
        }
        messages.append(user_message)

        with st.chat_message("user"):
            st.markdown(prompt)

        try:
            with st.chat_message("assistant"):
                with st.status("正在检索原文并生成回答……", expanded=True) as status:
                    result = run_logged_rag_question(
                        question=prompt,
                        document_id=document_id,
                        top_k=int(top_k),
                        candidate_limit=int(candidate_limit),
                        max_context_chars=int(max_context_chars),
                    )
                    status.update(label="回答完成", state="complete")

                answer = str(result.get("display_text", "")).strip()
                st.markdown(answer)

                meta = {
                    "rag_run_id": result.get("rag_run_id"),
                    "used_model": result.get("used_model"),
                    "retrieval_method": result.get("retrieval_method"),
                    "retrieved_candidate_count": result.get("retrieved_candidate_count"),
                    "source_count": result.get("source_count"),
                    "citation_validation_passed": result.get("citation_validation_passed"),
                    "latency_ms": result.get("latency_ms"),
                }
                sources = to_python(result.get("sources", []))

                messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "meta": meta,
                        "sources": sources,
                    }
                )

        except Exception as error:
            error_text = f"RAG问答失败：{type(error).__name__}: {error}"
            with st.chat_message("assistant"):
                st.error(error_text)

            messages.append(
                {
                    "role": "assistant",
                    "content": error_text,
                }
            )


# -----------------------------------------------------------------------------
# RAG评估面板
# -----------------------------------------------------------------------------


def evaluation_page() -> None:
    st.title("RAG评估面板")
    st.caption("查看检索、引用、回答质量与端到端延迟，并完成人工评分")

    try:
        summary = load_rag_summary()
    except Exception as error:
        st.error(f"读取评估汇总失败：{type(error).__name__}: {error}")
        return

    row_one = st.columns(5)
    row_one[0].metric("评估运行", summary.get("result_count", 0))
    row_one[1].metric("成功运行", summary.get("successful_run_count", 0))
    row_one[2].metric("已人工评分", summary.get("reviewed_count", 0))
    row_one[3].metric(
        "检索命中率",
        format_percent(summary.get("retrieval_hit_rate")),
    )
    row_one[4].metric(
        "平均Recall@K",
        format_percent(summary.get("average_retrieval_recall")),
    )

    row_two = st.columns(5)
    row_two[0].metric("MRR", format_score(summary.get("mean_reciprocal_rank")))
    row_two[1].metric(
        "引用有效率",
        format_percent(summary.get("citation_validity_rate")),
    )
    row_two[2].metric(
        "引用准确率",
        format_percent(summary.get("average_citation_precision")),
    )
    row_two[3].metric(
        "引用召回率",
        format_percent(summary.get("average_citation_recall")),
    )
    row_two[4].metric(
        "平均延迟",
        (
            f"{float(summary.get('average_latency_ms')) / 1000:.2f}s"
            if summary.get("average_latency_ms") is not None
            else "暂无数据"
        ),
    )

    row_three = st.columns(3)
    row_three[0].metric(
        "关键词覆盖率",
        format_percent(summary.get("average_keyword_coverage")),
    )
    row_three[1].metric(
        "人工忠实度",
        (
            f"{summary.get('average_faithfulness')}/4"
            if summary.get("average_faithfulness") is not None
            else "待评分"
        ),
    )
    row_three[2].metric(
        "人工完整度",
        (
            f"{summary.get('average_completeness')}/4"
            if summary.get("average_completeness") is not None
            else "待评分"
        ),
    )

    tab_cases, tab_review = st.tabs(["评估题", "人工评分"])

    with tab_cases:
        try:
            cases = list_eval_cases(active_only=False)
        except Exception as error:
            st.error(f"读取评估题失败：{type(error).__name__}: {error}")
            cases = []

        if cases:
            st.dataframe(
                safe_dataframe(
                    to_python(cases),
                    preferred_columns=[
                        "id",
                        "name",
                        "question",
                        "document_id",
                        "top_k",
                        "expected_chunk_ids",
                        "expected_page_numbers",
                        "expected_keywords",
                        "is_active",
                    ],
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("当前没有评估题。")

    with tab_review:
        try:
            pending_results = list_unreviewed_results(limit=100)
        except Exception as error:
            st.error(f"读取待评分结果失败：{type(error).__name__}: {error}")
            pending_results = []

        if not pending_results:
            st.success("当前所有评估结果都已经完成人工评分。")
            return

        selection_map = {
            f"结果 {result['result_id']}｜{result['case_name']}": int(result["result_id"])
            for result in pending_results
        }

        selected_label = st.selectbox(
            "选择待评分结果",
            options=list(selection_map.keys()),
        )
        result_id = selection_map[selected_label]

        try:
            bundle = get_eval_result_bundle(result_id)
        except Exception as error:
            st.error(f"读取评估详情失败：{type(error).__name__}: {error}")
            return

        if bundle is None:
            st.error("没有找到对应评估结果。")
            return

        st.markdown("### 问题")
        st.write(bundle.get("question"))

        st.markdown("### 模型回答")
        st.markdown(str(bundle.get("answer_text") or ""))

        st.markdown("### 模型实际引用的原文")

        cited_sources = [
            source
            for source in bundle.get("sources", [])
            if source.get("cited")
        ]

        if not cited_sources:
            st.warning("该回答没有引用来源。")
        else:
            for source in cited_sources:
                title = (
                    f"[{source.get('source_id')}] "
                    f"{source.get('section_title')}｜"
                    f"第{source.get('start_page')}—{source.get('end_page')}页｜"
                    f"Chunk {source.get('chunk_id')}"
                )

                with st.expander(title):
                    chunk = get_document_chunk(int(source["chunk_id"]))
                    if chunk is None:
                        st.warning("对应文本块已经不存在。")
                    else:
                        st.write(chunk.get("content"))

        with st.form("human_review_form"):
            faithfulness = st.slider(
                "忠实度：0=冲突或编造，4=所有关键结论都有原文支持",
                min_value=0,
                max_value=4,
                value=3,
                step=1,
            )
            completeness = st.slider(
                "完整度：0=没有回答，4=完整覆盖问题要求",
                min_value=0,
                max_value=4,
                value=3,
                step=1,
            )
            notes = st.text_area(
                "人工评审备注",
                placeholder="记录错误结论、遗漏内容或引用问题",
            )
            submitted = st.form_submit_button("保存人工评分", type="primary")

        if submitted:
            try:
                submit_human_review(
                    result_id=result_id,
                    faithfulness=int(faithfulness),
                    completeness=int(completeness),
                    notes=notes.strip() or None,
                )
                clear_scholarflow_caches()
                st.success("人工评分已保存。")
                st.rerun()
            except Exception as error:
                st.error(f"保存评分失败：{type(error).__name__}: {error}")



# -----------------------------------------------------------------------------
# 系统配置、缓存、日志导出与部署检查
# -----------------------------------------------------------------------------


def system_settings_page() -> None:
    st.title("系统配置与部署")
    st.caption(
        "集中管理外层Agent、RAG检索、缓存和导出参数，并检查部署环境。"
    )

    init_scholarflow_config_tables()
    runtime_config = load_runtime_config()
    definitions = get_setting_definitions()

    config_tab, cache_export_tab, deployment_tab, history_tab = st.tabs(
        ["运行配置", "缓存与日志导出", "部署检查", "配置历史"]
    )

    with config_tab:
        llm_settings = get_llm_settings()
        st.info(
            "外层Agent模型可以在这里覆盖；PDF全文RAG回答模型仍由"
            f"LLM_MODEL控制，当前为：{llm_settings.model}。"
        )

        with st.form("scholarflow_runtime_config_form"):
            st.markdown("### Agent参数")
            agent_columns = st.columns(4)
            model_override = agent_columns[0].text_input(
                "Agent模型覆盖",
                value=runtime_config.agent_model_override,
                placeholder=str(llm_settings.model),
                help=definitions["agent_model_override"]["description"],
            )
            history_messages = int(agent_columns[1].number_input(
                "历史消息数量",
                min_value=4,
                max_value=100,
                value=runtime_config.agent_max_history_messages,
            ))
            tool_rounds = int(agent_columns[2].number_input(
                "最大工具轮数",
                min_value=1,
                max_value=20,
                value=runtime_config.agent_max_tool_rounds,
            ))
            agent_rag_top_k = int(agent_columns[3].number_input(
                "Agent全文Top K",
                min_value=1,
                max_value=12,
                value=runtime_config.agent_rag_top_k,
            ))

            st.markdown("### RAG检索参数")
            rag_columns = st.columns(3)
            rag_top_k = int(rag_columns[0].number_input(
                "默认Top K",
                min_value=1,
                max_value=12,
                value=runtime_config.rag_top_k,
            ))
            rag_candidate_limit = int(rag_columns[1].number_input(
                "候选文本块数量",
                min_value=max(5, rag_top_k),
                max_value=100,
                value=max(runtime_config.rag_candidate_limit, rag_top_k),
            ))
            rag_context_chars = int(rag_columns[2].number_input(
                "最大证据字符数",
                min_value=2000,
                max_value=80000,
                value=runtime_config.rag_max_context_chars,
                step=1000,
            ))

            st.markdown("### 界面、缓存与导出")
            other_columns = st.columns(5)
            cache_enabled = other_columns[0].checkbox(
                "启用只读缓存",
                value=runtime_config.cache_enabled,
            )
            cache_ttl = int(other_columns[1].number_input(
                "缓存秒数",
                min_value=5,
                max_value=3600,
                value=runtime_config.cache_ttl_seconds,
            ))
            audit_limit = int(other_columns[2].number_input(
                "审计默认数量",
                min_value=10,
                max_value=2000,
                value=runtime_config.audit_default_limit,
                step=10,
            ))
            export_rows = int(other_columns[3].number_input(
                "单表导出上限",
                min_value=100,
                max_value=50000,
                value=runtime_config.export_max_rows,
                step=100,
            ))
            search_count = int(other_columns[4].number_input(
                "在线搜索默认数",
                min_value=1,
                max_value=20,
                value=runtime_config.online_search_default_count,
            ))
            show_tool_details = st.checkbox(
                "Agent默认显示工具详情",
                value=runtime_config.show_tool_details_default,
            )

            submitted = st.form_submit_button("保存运行配置", type="primary")

        if submitted:
            try:
                update_settings(
                    {
                        "agent_model_override": model_override,
                        "agent_max_history_messages": history_messages,
                        "agent_max_tool_rounds": tool_rounds,
                        "agent_rag_top_k": agent_rag_top_k,
                        "rag_top_k": rag_top_k,
                        "rag_candidate_limit": rag_candidate_limit,
                        "rag_max_context_chars": rag_context_chars,
                        "cache_enabled": cache_enabled,
                        "cache_ttl_seconds": cache_ttl,
                        "audit_default_limit": audit_limit,
                        "export_max_rows": export_rows,
                        "online_search_default_count": search_count,
                        "show_tool_details_default": show_tool_details,
                    },
                    updated_by="streamlit-settings-page",
                )
                clear_scholarflow_caches()
                st.success("配置已保存并清除旧缓存。")
                st.rerun()
            except Exception as error:
                st.error(f"保存配置失败：{type(error).__name__}: {error}")

        if st.button("恢复全部默认值"):
            reset_settings(updated_by="streamlit-settings-reset")
            clear_scholarflow_caches()
            st.success("已恢复默认配置。")
            st.rerun()

        st.markdown("### 当前生效配置")
        st.json(get_safe_runtime_snapshot())

    with cache_export_tab:
        cache_columns = st.columns([1, 3])
        if cache_columns[0].button("立即清除缓存", type="primary", width="stretch"):
            clear_scholarflow_caches()
            st.success("首页、PDF状态、Agent汇总和RAG评估缓存已清除。")

        cache_columns[1].info(
            "缓存只用于跨用户可共享的只读汇总，不缓存具体聊天消息、用户反馈或写操作。"
        )

        st.markdown("### 日志导出")
        sessions = list_agent_sessions(include_archived=True, limit=500)
        session_options = {
            "全部Agent会话": None,
            **{
                f"{item['title']}｜{item['id'][:8]}": item["id"]
                for item in sessions
            },
        }

        export_columns = st.columns(3)
        scope_label = export_columns[0].selectbox(
            "导出范围",
            options=["全部日志", "仅Agent日志", "仅RAG日志"],
        )
        session_label = export_columns[1].selectbox(
            "Agent会话过滤",
            options=list(session_options.keys()),
            disabled=scope_label == "仅RAG日志",
        )
        export_limit = int(export_columns[2].number_input(
            "单表最大记录数",
            min_value=100,
            max_value=50000,
            value=runtime_config.export_max_rows,
            step=100,
        ))

        scope = {
            "全部日志": "all",
            "仅Agent日志": "agent",
            "仅RAG日志": "rag",
        }[scope_label]

        try:
            export_bytes = build_log_export_zip(
                scope=scope,
                max_rows=export_limit,
                session_id=session_options[session_label],
            )
            st.download_button(
                "下载ZIP日志包",
                data=export_bytes,
                file_name="scholarflow_logs.zip",
                mime="application/zip",
                type="primary",
            )
            st.caption(
                "ZIP同时包含CSV、JSON和manifest.json；不会导出.env或API密钥。"
            )
        except Exception as error:
            st.error(f"生成日志包失败：{type(error).__name__}: {error}")

    with deployment_tab:
        checks = run_deployment_checks(PROJECT_ROOT)
        summary = summarize_deployment_checks(checks)

        status_columns = st.columns(4)
        status_columns[0].metric("检查项", len(checks))
        status_columns[1].metric("通过", summary["passed"])
        status_columns[2].metric("失败", summary["failed"])
        status_columns[3].metric("部署就绪", "是" if summary["ready"] else "否")

        st.dataframe(
            safe_dataframe(checks, preferred_columns=["check", "passed", "severity", "detail"]),
            width="stretch",
            hide_index=True,
        )

        st.warning(
            "Community Cloud适合演示，但本项目依赖本地SQLite、上传PDF和本地Embedding模型。"
            "面向多人长期使用时，建议改用持久化数据库、对象存储，并优先考虑Docker或VPS部署。"
        )

        st.markdown(
            """
            **部署前必须确认：**

            1. `requirements.txt`位于项目根目录；
            2. `.streamlit/config.toml`已提交；
            3. `.streamlit/secrets.toml`不提交到Git；
            4. 云端Secrets中填写与本地`.env`等价的密钥；
            5. `data/pdfs/`和模型缓存目录不应直接提交大量文件；
            6. 生产部署需要为SQLite和PDF文件安排持久化存储。
            """
        )

    with history_tab:
        history = list_setting_history(limit=500)
        if history:
            st.dataframe(
                safe_dataframe(
                    history,
                    preferred_columns=[
                        "changed_at",
                        "setting_key",
                        "old_value",
                        "new_value",
                        "updated_by",
                    ],
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("当前还没有配置变更记录。")


# -----------------------------------------------------------------------------
# 应用入口与导航
# -----------------------------------------------------------------------------


st.set_page_config(
    page_title="ScholarFlow",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

display_app_header()

pages = {
    "总览": [
        st.Page(home_page, title="首页", icon="🏠", default=True),
    ],
    "智能Agent": [
        st.Page(agent_workspace_page, title="Agent研究工作台", icon="🤖"),
        st.Page(agent_audit_page, title="Agent审计与反馈", icon="🧾"),
    ],
    "文献工作台": [
        st.Page(online_search_page, title="在线论文搜索", icon="🔎"),
        st.Page(library_page, title="本地文献库", icon="🗂️"),
        st.Page(pdf_management_page, title="PDF上传与处理", icon="📄"),
    ],
    "RAG": [
        st.Page(rag_chat_page, title="PDF全文问答", icon="💬"),
        st.Page(evaluation_page, title="RAG评估面板", icon="📊"),
    ],
    "系统": [
        st.Page(system_settings_page, title="配置与部署", icon="⚙️"),
    ],
}

navigation = st.navigation(pages)
navigation.run()