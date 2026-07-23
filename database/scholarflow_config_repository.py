from __future__ import annotations

import json
from contextlib import closing
from typing import Any

from database.connection import get_connection


SETTING_DEFINITIONS: dict[str, dict[str, Any]] = {
    "agent_model_override": {
        "default": "",
        "type": "str",
        "group": "agent",
        "description": "外层Agent主模型覆盖；留空时使用.env或secrets中的LLM_MODEL。",
        "maximum_length": 120,
    },
    "agent_max_history_messages": {
        "default": 20,
        "type": "int",
        "group": "agent",
        "description": "每轮发送给外层Agent的最近消息数量。",
        "minimum": 4,
        "maximum": 100,
    },
    "agent_max_tool_rounds": {
        "default": 8,
        "type": "int",
        "group": "agent",
        "description": "单轮Agent允许的最大工具调用循环次数。",
        "minimum": 1,
        "maximum": 20,
    },
    "agent_rag_top_k": {
        "default": 6,
        "type": "int",
        "group": "agent",
        "description": "Agent调用PDF全文RAG工具时使用的Top K。",
        "minimum": 1,
        "maximum": 12,
    },
    "rag_top_k": {
        "default": 6,
        "type": "int",
        "group": "rag",
        "description": "PDF全文问答页面默认返回的来源数量。",
        "minimum": 1,
        "maximum": 12,
    },
    "rag_candidate_limit": {
        "default": 20,
        "type": "int",
        "group": "rag",
        "description": "混合检索进入融合和筛选阶段的候选文本块数量。",
        "minimum": 5,
        "maximum": 100,
    },
    "rag_max_context_chars": {
        "default": 14000,
        "type": "int",
        "group": "rag",
        "description": "发送给RAG回答模型的最大证据字符数。",
        "minimum": 2000,
        "maximum": 80000,
    },
    "cache_enabled": {
        "default": True,
        "type": "bool",
        "group": "cache",
        "description": "是否缓存首页、PDF状态和评估汇总等只读数据。",
    },
    "cache_ttl_seconds": {
        "default": 60,
        "type": "int",
        "group": "cache",
        "description": "只读数据缓存的有效时间。",
        "minimum": 5,
        "maximum": 3600,
    },
    "audit_default_limit": {
        "default": 100,
        "type": "int",
        "group": "audit",
        "description": "审计页面默认加载记录数量。",
        "minimum": 10,
        "maximum": 2000,
    },
    "export_max_rows": {
        "default": 5000,
        "type": "int",
        "group": "export",
        "description": "单张表导出时允许的最大记录数。",
        "minimum": 100,
        "maximum": 50000,
    },
    "online_search_default_count": {
        "default": 3,
        "type": "int",
        "group": "search",
        "description": "在线论文搜索页面的默认结果数量。",
        "minimum": 1,
        "maximum": 20,
    },
    "show_tool_details_default": {
        "default": True,
        "type": "bool",
        "group": "agent",
        "description": "Agent工作台是否默认显示工具调用详情。",
    },
}


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _json_loads(value: str | None, fallback: Any) -> Any:
    if value is None:
        return fallback
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return fallback


def init_scholarflow_config_tables() -> None:
    """初始化运行配置及配置变更历史表，并写入缺失的默认项。"""

    schema_sql = """
    CREATE TABLE IF NOT EXISTS scholarflow_app_settings (
        setting_key TEXT PRIMARY KEY,
        value_json TEXT NOT NULL,
        description TEXT,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS scholarflow_app_setting_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        setting_key TEXT NOT NULL,
        old_value_json TEXT,
        new_value_json TEXT NOT NULL,
        updated_by TEXT NOT NULL,
        changed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    );

    CREATE INDEX IF NOT EXISTS idx_scholarflow_setting_history_key
    ON scholarflow_app_setting_history(setting_key, id DESC);
    """

    with closing(get_connection()) as connection:
        connection.executescript(schema_sql)

        for key, definition in SETTING_DEFINITIONS.items():
            connection.execute(
                """
                INSERT OR IGNORE INTO scholarflow_app_settings (
                    setting_key,
                    value_json,
                    description
                )
                VALUES (?, ?, ?);
                """,
                (
                    key,
                    _json_dumps(definition["default"]),
                    definition.get("description"),
                ),
            )

        connection.commit()


def _validate_value(key: str, value: Any) -> Any:
    if key not in SETTING_DEFINITIONS:
        raise ValueError(f"不支持的配置项：{key}")

    definition = SETTING_DEFINITIONS[key]
    value_type = definition["type"]

    if value_type == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{key}必须是布尔值。")
        return value

    if value_type == "int":
        if isinstance(value, bool):
            raise ValueError(f"{key}必须是整数。")
        try:
            clean_value = int(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{key}必须是整数。") from error

        minimum = definition.get("minimum")
        maximum = definition.get("maximum")

        if minimum is not None and clean_value < int(minimum):
            raise ValueError(f"{key}不能小于{minimum}。")
        if maximum is not None and clean_value > int(maximum):
            raise ValueError(f"{key}不能大于{maximum}。")
        return clean_value

    if value_type == "str":
        clean_value = str(value or "").strip()
        maximum_length = definition.get("maximum_length")
        if maximum_length is not None and len(clean_value) > int(maximum_length):
            raise ValueError(f"{key}长度不能超过{maximum_length}。")
        return clean_value

    raise ValueError(f"配置项{key}使用了未知类型：{value_type}")


def validate_settings(values: dict[str, Any]) -> dict[str, Any]:
    clean_values = {
        key: _validate_value(key, value)
        for key, value in values.items()
    }

    current = get_all_settings()
    merged = {**current, **clean_values}

    if int(merged["rag_candidate_limit"]) < int(merged["rag_top_k"]):
        raise ValueError("rag_candidate_limit不能小于rag_top_k。")

    return clean_values


def get_all_settings() -> dict[str, Any]:
    """读取全部有效配置；数据库缺项时自动使用代码默认值。"""

    init_scholarflow_config_tables()

    with closing(get_connection()) as connection:
        rows = connection.execute(
            """
            SELECT setting_key, value_json
            FROM scholarflow_app_settings;
            """
        ).fetchall()

    stored = {
        str(row["setting_key"]): _json_loads(row["value_json"], None)
        for row in rows
    }

    result: dict[str, Any] = {}
    for key, definition in SETTING_DEFINITIONS.items():
        candidate = stored.get(key, definition["default"])
        try:
            result[key] = _validate_value(key, candidate)
        except ValueError:
            result[key] = definition["default"]

    return result


def update_settings(
    values: dict[str, Any],
    *,
    updated_by: str = "streamlit",
) -> dict[str, Any]:
    """批量更新配置，并记录旧值和新值。"""

    if not values:
        return get_all_settings()

    clean_values = validate_settings(values)
    init_scholarflow_config_tables()

    with closing(get_connection()) as connection:
        for key, new_value in clean_values.items():
            row = connection.execute(
                """
                SELECT value_json
                FROM scholarflow_app_settings
                WHERE setting_key = ?;
                """,
                (key,),
            ).fetchone()

            old_value_json = row["value_json"] if row is not None else None
            new_value_json = _json_dumps(new_value)

            if old_value_json == new_value_json:
                continue

            connection.execute(
                """
                INSERT INTO scholarflow_app_settings (
                    setting_key,
                    value_json,
                    description,
                    updated_at
                )
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(setting_key)
                DO UPDATE SET
                    value_json = excluded.value_json,
                    description = excluded.description,
                    updated_at = CURRENT_TIMESTAMP;
                """,
                (
                    key,
                    new_value_json,
                    SETTING_DEFINITIONS[key].get("description"),
                ),
            )

            connection.execute(
                """
                INSERT INTO scholarflow_app_setting_history (
                    setting_key,
                    old_value_json,
                    new_value_json,
                    updated_by
                )
                VALUES (?, ?, ?, ?);
                """,
                (
                    key,
                    old_value_json,
                    new_value_json,
                    updated_by.strip() or "streamlit",
                ),
            )

        connection.commit()

    return get_all_settings()


def reset_settings(
    keys: list[str] | None = None,
    *,
    updated_by: str = "streamlit-reset",
) -> dict[str, Any]:
    target_keys = keys or list(SETTING_DEFINITIONS.keys())
    defaults = {
        key: SETTING_DEFINITIONS[key]["default"]
        for key in target_keys
    }
    return update_settings(defaults, updated_by=updated_by)


def list_setting_history(limit: int = 200) -> list[dict[str, Any]]:
    if limit < 1 or limit > 5000:
        raise ValueError("limit必须在1到5000之间。")

    init_scholarflow_config_tables()

    with closing(get_connection()) as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM scholarflow_app_setting_history
            ORDER BY id DESC
            LIMIT ?;
            """,
            (limit,),
        ).fetchall()

    return [
        {
            "id": int(row["id"]),
            "setting_key": row["setting_key"],
            "old_value": _json_loads(row["old_value_json"], None),
            "new_value": _json_loads(row["new_value_json"], None),
            "updated_by": row["updated_by"],
            "changed_at": row["changed_at"],
        }
        for row in rows
    ]


def get_setting_definitions() -> dict[str, dict[str, Any]]:
    return {
        key: dict(value)
        for key, value in SETTING_DEFINITIONS.items()
    }