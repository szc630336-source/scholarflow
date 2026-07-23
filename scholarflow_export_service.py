from __future__ import annotations

import csv
import io
import json
import platform
import sys
import zipfile
from datetime import datetime, timezone
from typing import Any

from database.connection import get_connection
from scholarflow_runtime_config import get_safe_runtime_snapshot


AGENT_TABLES = [
    "streamlit_agent_sessions",
    "streamlit_agent_messages",
    "streamlit_agent_tool_calls",
    "streamlit_agent_feedback",
]

RAG_TABLES = [
    "rag_runs",
    "rag_run_sources",
    "rag_eval_cases",
    "rag_eval_results",
]

CONFIG_TABLES = [
    "scholarflow_app_settings",
    "scholarflow_app_setting_history",
]


def _table_exists(connection: Any, table_name: str) -> bool:
    row = connection.execute(
        """
        SELECT 1
        FROM sqlite_master
        WHERE type = 'table' AND name = ?;
        """,
        (table_name,),
    ).fetchone()
    return row is not None


def _rows_to_dicts(rows: list[Any]) -> list[dict[str, Any]]:
    return [
        {str(key): row[key] for key in row.keys()}
        for row in rows
    ]


def _read_table(
    connection: Any,
    table_name: str,
    *,
    max_rows: int,
    session_id: str | None,
) -> list[dict[str, Any]]:
    if not _table_exists(connection, table_name):
        return []

    filter_sql = ""
    parameters: list[Any] = []

    if session_id and table_name in AGENT_TABLES:
        if table_name == "streamlit_agent_sessions":
            filter_sql = " WHERE id = ?"
        else:
            filter_sql = " WHERE session_id = ?"
        parameters.append(session_id)

    sql = f"SELECT * FROM {table_name}{filter_sql} ORDER BY rowid DESC LIMIT ?;"
    parameters.append(max_rows)
    rows = connection.execute(sql, tuple(parameters)).fetchall()
    return _rows_to_dicts(rows)


def _serialize_csv(records: list[dict[str, Any]]) -> str:
    if not records:
        return ""

    fieldnames: list[str] = []
    seen: set[str] = set()
    for record in records:
        for key in record.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()

    for record in records:
        clean_record: dict[str, Any] = {}
        for key in fieldnames:
            value = record.get(key)
            if isinstance(value, (dict, list, tuple)):
                value = json.dumps(value, ensure_ascii=False, default=str)
            clean_record[key] = value
        writer.writerow(clean_record)

    return buffer.getvalue()


def build_log_export_zip(
    *,
    scope: str = "all",
    max_rows: int = 5000,
    session_id: str | None = None,
) -> bytes:
    """
    导出Agent会话、工具审计、RAG运行与配置历史。

    scope可选：agent、rag、all。
    """

    if scope not in {"agent", "rag", "all"}:
        raise ValueError("scope必须是agent、rag或all。")

    if max_rows < 1 or max_rows > 50000:
        raise ValueError("max_rows必须在1到50000之间。")

    tables: list[str] = []
    if scope in {"agent", "all"}:
        tables.extend(AGENT_TABLES)
    if scope in {"rag", "all"}:
        tables.extend(RAG_TABLES)
    if scope == "all":
        tables.extend(CONFIG_TABLES)

    export_buffer = io.BytesIO()
    manifest: dict[str, Any] = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": scope,
        "session_id": session_id,
        "maximum_rows_per_table": max_rows,
        "python_version": sys.version,
        "platform": platform.platform(),
        "runtime_config": get_safe_runtime_snapshot(),
        "tables": {},
    }

    with get_connection() as connection:
        with zipfile.ZipFile(
            export_buffer,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
        ) as archive:
            for table_name in tables:
                records = _read_table(
                    connection,
                    table_name,
                    max_rows=max_rows,
                    session_id=session_id,
                )

                manifest["tables"][table_name] = {
                    "row_count": len(records),
                    "exists": _table_exists(connection, table_name),
                }

                archive.writestr(
                    f"json/{table_name}.json",
                    json.dumps(
                        records,
                        ensure_ascii=False,
                        indent=2,
                        default=str,
                    ),
                )

                archive.writestr(
                    f"csv/{table_name}.csv",
                    _serialize_csv(records),
                )

            archive.writestr(
                "manifest.json",
                json.dumps(
                    manifest,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                ),
            )

    export_buffer.seek(0)
    return export_buffer.getvalue()