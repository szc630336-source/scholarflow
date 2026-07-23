from __future__ import annotations

import argparse
import importlib.util
import json
import os
import py_compile
import sqlite3
import subprocess
import sys
import traceback
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CORE_FILES = [
    "streamlit_app.py",
    "streamlit_agent_service.py",
    "manual_agent.py",
    "llm_client.py",
    "llm_tools.py",
    "pdf_service.py",
    "chunk_service.py",
    "embedding_service.py",
    "retrieval_service.py",
    "rag_service.py",
    "rag_agent_tools.py",
    "rag_evaluation_service.py",
    "scholarflow_runtime_config.py",
    "streamlit_cache.py",
    "scholarflow_export_service.py",
    "scholarflow_deployment.py",
    "deployment_check.py",
    "database/connection.py",
    "database/paper_repository.py",
    "database/pdf_repository.py",
    "database/chunk_repository.py",
    "database/embedding_repository.py",
    "database/rag_eval_repository.py",
    "database/streamlit_agent_repository.py",
    "database/scholarflow_config_repository.py",
]

EXPECTED_TABLES = [
    "papers",
    "pdf_documents",
    "pdf_pages",
    "pdf_sections",
    "document_chunks",
    "rag_runs",
    "rag_run_sources",
    "rag_eval_cases",
    "rag_eval_results",
    "streamlit_agent_sessions",
    "streamlit_agent_messages",
    "streamlit_agent_tool_calls",
    "streamlit_agent_feedback",
    "scholarflow_app_settings",
    "scholarflow_app_setting_history",
]

IMPORT_SMOKE_MODULES = [
    "database.streamlit_agent_repository",
    "database.scholarflow_config_repository",
    "scholarflow_runtime_config",
    "scholarflow_export_service",
    "scholarflow_deployment",
    "streamlit_agent_service",
    "rag_evaluation_service",
    "rag_agent_tools",
]


@dataclass
class CheckResult:
    category: str
    name: str
    passed: bool
    severity: str
    detail: str


def add_result(
    results: list[CheckResult],
    *,
    category: str,
    name: str,
    passed: bool,
    detail: str,
    severity: str = "error",
) -> None:
    results.append(
        CheckResult(
            category=category,
            name=name,
            passed=bool(passed),
            severity=severity,
            detail=detail,
        )
    )


def table_exists(connection: sqlite3.Connection, table_name: str) -> bool:
    row = connection.execute(
        """
        SELECT 1
        FROM sqlite_master
        WHERE type IN ('table', 'view')
          AND name = ?;
        """,
        (table_name,),
    ).fetchone()
    return row is not None


def table_columns(connection: sqlite3.Connection, table_name: str) -> set[str]:
    if not table_exists(connection, table_name):
        return set()
    return {
        str(row[1])
        for row in connection.execute(
            f'PRAGMA table_info("{table_name}");'
        ).fetchall()
    }


def scalar(
    connection: sqlite3.Connection,
    sql: str,
    parameters: tuple[Any, ...] = (),
) -> Any:
    row = connection.execute(sql, parameters).fetchone()
    return None if row is None else row[0]


def safe_count(connection: sqlite3.Connection, table_name: str) -> int | None:
    if not table_exists(connection, table_name):
        return None
    return int(
        scalar(
            connection,
            f'SELECT COUNT(*) FROM "{table_name}";',
        )
        or 0
    )


def compile_core_files(
    root: Path,
    results: list[CheckResult],
) -> None:
    failures: list[str] = []

    for relative_path in CORE_FILES:
        path = root / relative_path
        if not path.exists():
            continue
        try:
            py_compile.compile(
                str(path),
                doraise=True,
            )
        except py_compile.PyCompileError as error:
            failures.append(
                f"{relative_path}: {error.msg}"
            )

    add_result(
        results,
        category="代码",
        name="核心Python文件语法",
        passed=not failures,
        detail=(
            "核心Python文件均通过语法检查。"
            if not failures
            else "；".join(failures)
        ),
    )


def import_smoke_test(
    root: Path,
    results: list[CheckResult],
) -> None:
    code = (
        "import importlib\n"
        f"modules = {IMPORT_SMOKE_MODULES!r}\n"
        "for name in modules:\n"
        "    importlib.import_module(name)\n"
        "print('IMPORT_SMOKE_OK')\n"
    )

    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=root,
            text=True,
            capture_output=True,
            timeout=90,
            check=False,
        )
    except subprocess.TimeoutExpired:
        add_result(
            results,
            category="代码",
            name="模块导入冒烟测试",
            passed=False,
            detail="模块导入超过90秒，可能存在模型加载、循环导入或启动阻塞。",
        )
        return

    passed = (
        completed.returncode == 0
        and "IMPORT_SMOKE_OK" in completed.stdout
    )

    detail = (
        "核心模块均可导入。"
        if passed
        else (
            "stdout："
            + completed.stdout[-1500:]
            + " stderr："
            + completed.stderr[-3000:]
        )
    )

    add_result(
        results,
        category="代码",
        name="模块导入冒烟测试",
        passed=passed,
        detail=detail,
    )


def check_database(
    database_path: Path,
    results: list[CheckResult],
    snapshot: dict[str, Any],
) -> None:
    if not database_path.exists():
        add_result(
            results,
            category="数据库",
            name="数据库文件",
            passed=False,
            detail=f"未找到数据库：{database_path}",
        )
        return

    try:
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
    except sqlite3.Error as error:
        add_result(
            results,
            category="数据库",
            name="SQLite连接",
            passed=False,
            detail=str(error),
        )
        return

    try:
        integrity = str(
            scalar(
                connection,
                "PRAGMA integrity_check;",
            )
            or ""
        )
        add_result(
            results,
            category="数据库",
            name="SQLite完整性",
            passed=integrity.lower() == "ok",
            detail=f"PRAGMA integrity_check：{integrity}",
        )

        foreign_key_rows = connection.execute(
            "PRAGMA foreign_key_check;"
        ).fetchall()
        add_result(
            results,
            category="数据库",
            name="外键一致性",
            passed=not foreign_key_rows,
            detail=(
                "未发现外键违规。"
                if not foreign_key_rows
                else f"发现{len(foreign_key_rows)}条外键违规。"
            ),
        )

        present_tables = {
            str(row[0])
            for row in connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type IN ('table', 'view');
                """
            ).fetchall()
        }
        missing_tables = [
            name
            for name in EXPECTED_TABLES
            if name not in present_tables
        ]

        add_result(
            results,
            category="数据库",
            name="项目数据表",
            passed=not missing_tables,
            detail=(
                "阶段1—7核心数据表均存在。"
                if not missing_tables
                else "缺少：" + ", ".join(missing_tables)
            ),
        )

        counts: dict[str, int | None] = {
            table_name: safe_count(
                connection,
                table_name,
            )
            for table_name in EXPECTED_TABLES
        }
        snapshot["table_counts"] = counts

        pdf_readiness: list[dict[str, Any]] = []

        if table_exists(connection, "pdf_documents"):
            pdf_columns = table_columns(
                connection,
                "pdf_documents",
            )
            title_column = next(
                (
                    column
                    for column in (
                        "title",
                        "document_title",
                        "original_filename",
                        "filename",
                    )
                    if column in pdf_columns
                ),
                None,
            )

            id_column = (
                "id"
                if "id" in pdf_columns
                else "document_id"
            )

            select_title = (
                f'"{title_column}"'
                if title_column
                else "NULL"
            )

            pdf_rows = connection.execute(
                f"""
                SELECT
                    "{id_column}" AS document_id,
                    {select_title} AS title
                FROM pdf_documents
                ORDER BY "{id_column}";
                """
            ).fetchall()

            chunk_columns = table_columns(
                connection,
                "document_chunks",
            )

            for row in pdf_rows:
                document_id = int(
                    row["document_id"]
                )

                chunk_count = 0
                embedding_count = 0

                if (
                    table_exists(
                        connection,
                        "document_chunks",
                    )
                    and "document_id"
                    in chunk_columns
                ):
                    chunk_count = int(
                        scalar(
                            connection,
                            """
                            SELECT COUNT(*)
                            FROM document_chunks
                            WHERE document_id = ?;
                            """,
                            (document_id,),
                        )
                        or 0
                    )

                    if "embedding_json" in chunk_columns:
                        embedding_count = int(
                            scalar(
                                connection,
                                """
                                SELECT COUNT(*)
                                FROM document_chunks
                                WHERE document_id = ?
                                  AND embedding_json IS NOT NULL
                                  AND TRIM(embedding_json) <> '';
                                """,
                                (document_id,),
                            )
                            or 0
                        )

                pdf_readiness.append(
                    {
                        "document_id": document_id,
                        "title": row["title"],
                        "chunk_count": chunk_count,
                        "embedding_count": embedding_count,
                        "rag_ready": (
                            chunk_count > 0
                            and embedding_count
                            == chunk_count
                        ),
                    }
                )

        snapshot["pdf_readiness"] = pdf_readiness

        rag_ready_count = sum(
            1
            for item in pdf_readiness
            if item["rag_ready"]
        )

        add_result(
            results,
            category="PDF/RAG",
            name="RAG就绪文档",
            passed=rag_ready_count > 0,
            detail=(
                f"共{len(pdf_readiness)}份PDF，"
                f"其中{rag_ready_count}份文本块和向量完整。"
            ),
        )

        if table_exists(connection, "rag_eval_results"):
            eval_columns = table_columns(
                connection,
                "rag_eval_results",
            )
            run_columns = table_columns(
                connection,
                "rag_runs",
            )

            metric_columns = [
                "retrieval_hit",
                "retrieval_recall",
                "reciprocal_rank",
                "citation_validity",
                "citation_precision",
                "citation_recall",
                "keyword_coverage",
                "human_faithfulness",
                "human_completeness",
            ]

            metric_selects = [
                (
                    f'AVG(er."{column}") AS "{column}"'
                    if column in eval_columns
                    else f'NULL AS "{column}"'
                )
                for column in metric_columns
            ]

            latency_select = (
                "AVG(rr.latency_ms) AS avg_latency_ms"
                if "latency_ms" in run_columns
                else "NULL AS avg_latency_ms"
            )

            success_select = (
                """
                SUM(
                    CASE
                        WHEN rr.success = 1
                        THEN 1
                        ELSE 0
                    END
                ) AS successful_runs
                """
                if "success" in run_columns
                else "NULL AS successful_runs"
            )

            query = f"""
                SELECT
                    COUNT(*) AS result_count,
                    {success_select},
                    {", ".join(metric_selects)},
                    {latency_select}
                FROM rag_eval_results AS er
                LEFT JOIN rag_runs AS rr
                    ON rr.id = er.run_id;
            """

            summary_row = connection.execute(
                query
            ).fetchone()

            eval_summary = {
                key: summary_row[key]
                for key in summary_row.keys()
            }
            snapshot["rag_eval_summary"] = (
                eval_summary
            )

            add_result(
                results,
                category="评估",
                name="RAG评估结果",
                passed=int(
                    eval_summary.get(
                        "result_count"
                    )
                    or 0
                )
                > 0,
                detail=(
                    f"数据库中共有"
                    f"{int(eval_summary.get('result_count') or 0)}"
                    "条评估结果。"
                ),
                severity="warning",
            )

        if table_exists(
            connection,
            "streamlit_agent_tool_calls",
        ):
            tool_summary = connection.execute(
                """
                SELECT
                    COUNT(*) AS call_count,
                    SUM(
                        CASE
                            WHEN success = 1
                            THEN 1
                            ELSE 0
                        END
                    ) AS success_count,
                    AVG(duration_ms) AS avg_duration_ms
                FROM streamlit_agent_tool_calls;
                """
            ).fetchone()

            snapshot["agent_tool_summary"] = {
                key: tool_summary[key]
                for key in tool_summary.keys()
            }

            tool_count = int(
                tool_summary["call_count"]
                or 0
            )
            tool_success = int(
                tool_summary["success_count"]
                or 0
            )

            add_result(
                results,
                category="Agent",
                name="工具调用审计",
                passed=tool_count == 0
                or tool_success == tool_count,
                detail=(
                    f"工具调用{tool_count}次，"
                    f"成功{tool_success}次。"
                ),
                severity="warning",
            )

        if table_exists(
            connection,
            "scholarflow_app_settings",
        ):
            setting_count = int(
                safe_count(
                    connection,
                    "scholarflow_app_settings",
                )
                or 0
            )
            snapshot["setting_count"] = (
                setting_count
            )
            add_result(
                results,
                category="配置",
                name="运行配置",
                passed=setting_count > 0,
                detail=(
                    f"当前保存了{setting_count}项运行配置。"
                ),
            )

    except Exception as error:
        add_result(
            results,
            category="数据库",
            name="数据库综合检查",
            passed=False,
            detail=(
                f"{type(error).__name__}: {error}\n"
                + traceback.format_exc()
            ),
        )
    finally:
        connection.close()


def check_export(
    root: Path,
    results: list[CheckResult],
    snapshot: dict[str, Any],
) -> None:
    try:
        sys.path.insert(
            0,
            str(root),
        )
        from scholarflow_export_service import (
            build_log_export_zip,
        )

        export_bytes = build_log_export_zip(
            scope="all",
            max_rows=50,
        )

        temporary_path = (
            root
            / "data"
            / "reports"
            / ".stage_8_1_export_smoke.zip"
        )
        temporary_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        temporary_path.write_bytes(
            export_bytes
        )

        with zipfile.ZipFile(
            temporary_path,
            "r",
        ) as archive:
            names = archive.namelist()
            manifest = json.loads(
                archive.read(
                    "manifest.json"
                )
            )

        temporary_path.unlink(
            missing_ok=True
        )

        forbidden_names = [
            name
            for name in names
            if (
                ".env" in name.lower()
                or "secrets.toml" in name.lower()
            )
        ]

        sensitive_values = [
            str(
                os.getenv(
                    key,
                    "",
                )
            ).strip()
            for key in (
                "LLM_API_KEY",
                "OPENAI_API_KEY",
                "OPENAI_API_TOKEN",
            )
        ]
        sensitive_values = [
            value
            for value in sensitive_values
            if len(value) >= 8
        ]

        leaked_values = [
            "检测到已配置密钥值"
            for value in sensitive_values
            if value.encode(
                "utf-8"
            )
            in export_bytes
        ]

        passed = (
            "manifest.json" in names
            and any(
                name.startswith("csv/")
                for name in names
            )
            and any(
                name.startswith("json/")
                for name in names
            )
            and not forbidden_names
            and not leaked_values
        )

        snapshot["export_manifest"] = manifest

        add_result(
            results,
            category="导出",
            name="日志ZIP冒烟测试",
            passed=passed,
            detail=(
                f"ZIP包含{len(names)}个文件；"
                f"敏感文件名={forbidden_names or '无'}；"
                f"密钥内容泄漏={'是' if leaked_values else '否'}。"
            ),
        )

    except Exception as error:
        add_result(
            results,
            category="导出",
            name="日志ZIP冒烟测试",
            passed=False,
            detail=(
                f"{type(error).__name__}: {error}"
            ),
        )


def check_deployment(
    root: Path,
    results: list[CheckResult],
    snapshot: dict[str, Any],
) -> None:
    try:
        sys.path.insert(
            0,
            str(root),
        )
        from scholarflow_deployment import (
            run_deployment_checks,
            summarize_deployment_checks,
        )

        checks = run_deployment_checks(
            root
        )
        summary = summarize_deployment_checks(
            checks
        )

        snapshot["deployment_checks"] = (
            checks
        )
        snapshot["deployment_summary"] = (
            summary
        )

        add_result(
            results,
            category="部署",
            name="部署准备检查",
            passed=bool(
                summary.get(
                    "ready"
                )
            ),
            detail=(
                f"通过{summary.get('passed')}项，"
                f"失败{summary.get('failed')}项，"
                f"错误级失败{summary.get('error_failures')}项，"
                f"警告级失败{summary.get('warning_failures')}项。"
            ),
        )

    except Exception as error:
        add_result(
            results,
            category="部署",
            name="部署准备检查",
            passed=False,
            detail=(
                f"{type(error).__name__}: {error}"
            ),
        )


def build_markdown_report(
    *,
    generated_at: str,
    root: Path,
    database_path: Path,
    results: list[CheckResult],
    snapshot: dict[str, Any],
) -> str:
    error_failures = [
        item
        for item in results
        if (
            not item.passed
            and item.severity == "error"
        )
    ]
    warning_failures = [
        item
        for item in results
        if (
            not item.passed
            and item.severity == "warning"
        )
    ]

    lines = [
        "# ScholarFlow 阶段8.1自动验收报告",
        "",
        f"- 生成时间：{generated_at}",
        f"- 项目目录：`{root}`",
        f"- 数据库：`{database_path}`",
        f"- 检查总数：{len(results)}",
        f"- 错误级失败：{len(error_failures)}",
        f"- 警告级失败：{len(warning_failures)}",
        f"- 自动验收结论：{'通过' if not error_failures else '未通过'}",
        "",
        "## 检查结果",
        "",
        "| 类别 | 检查项 | 结果 | 级别 | 说明 |",
        "|---|---|---|---|---|",
    ]

    for item in results:
        detail = (
            item.detail
            .replace("|", "\\|")
            .replace("\n", "<br>")
        )
        lines.append(
            f"| {item.category} | {item.name} | "
            f"{'通过' if item.passed else '失败'} | "
            f"{item.severity} | {detail} |"
        )

    lines.extend(
        [
            "",
            "## 数据快照",
            "",
            "```json",
            json.dumps(
                snapshot,
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            "```",
            "",
            "## 仍需人工完成",
            "",
            "1. Streamlit全部页面逐页验收。",
            "2. 在线搜索、PDF上传和大模型调用的真实网络测试。",
            "3. Agent多轮上下文与错误工具选择测试。",
            "4. 至少10条RAG回答的人工忠实度和完整度评分。",
            "5. 根据问题清单修复后重新运行本脚本。",
        ]
    )

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "ScholarFlow阶段8.1非破坏性自动验收。"
        )
    )
    parser.add_argument(
        "--project-root",
        default=".",
        help="项目根目录，默认当前目录。",
    )
    parser.add_argument(
        "--database",
        default="scholarflow.db",
        help="数据库相对路径或绝对路径。",
    )
    args = parser.parse_args()

    root = Path(
        args.project_root
    ).resolve()

    database_path = Path(
        args.database
    )
    if not database_path.is_absolute():
        database_path = (
            root / database_path
        ).resolve()

    results: list[CheckResult] = []
    snapshot: dict[str, Any] = {}

    missing_files = [
        relative
        for relative in CORE_FILES
        if not (root / relative).exists()
    ]
    add_result(
        results,
        category="代码",
        name="核心项目文件",
        passed=not missing_files,
        detail=(
            "阶段1—7核心文件均存在。"
            if not missing_files
            else "缺少：" + ", ".join(
                missing_files
            )
        ),
    )

    compile_core_files(
        root,
        results,
    )
    import_smoke_test(
        root,
        results,
    )
    check_database(
        database_path,
        results,
        snapshot,
    )
    check_export(
        root,
        results,
        snapshot,
    )
    check_deployment(
        root,
        results,
        snapshot,
    )

    generated_at = datetime.now(
        timezone.utc
    ).astimezone().isoformat(
        timespec="seconds"
    )
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    report_directory = (
        root
        / "data"
        / "reports"
        / "stage_8_1"
        / timestamp
    )
    report_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_json = {
        "generated_at": generated_at,
        "project_root": str(root),
        "database_path": str(
            database_path
        ),
        "results": [
            asdict(item)
            for item in results
        ],
        "snapshot": snapshot,
    }

    json_path = (
        report_directory
        / "automatic_acceptance_report.json"
    )
    markdown_path = (
        report_directory
        / "automatic_acceptance_report.md"
    )

    json_path.write_text(
        json.dumps(
            report_json,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    markdown_path.write_text(
        build_markdown_report(
            generated_at=generated_at,
            root=root,
            database_path=database_path,
            results=results,
            snapshot=snapshot,
        ),
        encoding="utf-8",
    )

    error_failures = [
        item
        for item in results
        if (
            not item.passed
            and item.severity == "error"
        )
    ]
    warning_failures = [
        item
        for item in results
        if (
            not item.passed
            and item.severity == "warning"
        )
    ]

    print("=" * 72)
    print("ScholarFlow 阶段8.1自动验收")
    print("=" * 72)

    for item in results:
        icon = "PASS" if item.passed else "FAIL"
        print(
            f"[{icon}] "
            f"{item.category} / {item.name}"
        )
        print(
            f"       {item.detail}"
        )

    print("-" * 72)
    print(
        f"错误级失败：{len(error_failures)}"
    )
    print(
        f"警告级失败：{len(warning_failures)}"
    )
    print(
        f"JSON报告：{json_path}"
    )
    print(
        f"Markdown报告：{markdown_path}"
    )

    if error_failures:
        print(
            "结论：自动验收未通过。"
        )
        return 1

    print(
        "结论：自动检查通过，"
        "继续完成人工验收清单。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
