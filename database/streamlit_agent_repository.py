from __future__ import annotations

import json
import re
import uuid
from contextlib import closing
from typing import Any

from database.connection import get_connection


DEFAULT_SESSION_TITLE = "新对话"


def init_streamlit_agent_tables() -> None:
    """初始化Streamlit Agent会话、消息、工具审计和反馈表。"""

    schema_sql = """
    CREATE TABLE IF NOT EXISTS streamlit_agent_sessions (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        is_archived INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        last_message_at TEXT,

        CHECK (is_archived IN (0, 1))
    );

    CREATE TABLE IF NOT EXISTS streamlit_agent_messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        model_name TEXT,
        latency_ms REAL,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (session_id)
            REFERENCES streamlit_agent_sessions(id)
            ON DELETE CASCADE,

        CHECK (role IN ('user', 'assistant')),
        CHECK (latency_ms IS NULL OR latency_ms >= 0)
    );

    CREATE TABLE IF NOT EXISTS streamlit_agent_tool_calls (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        assistant_message_id INTEGER NOT NULL,
        round_number INTEGER NOT NULL,
        call_index INTEGER NOT NULL,
        call_id TEXT,
        tool_name TEXT NOT NULL,
        arguments_json TEXT NOT NULL,
        output_json TEXT NOT NULL,
        success INTEGER NOT NULL,
        duration_ms REAL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (session_id)
            REFERENCES streamlit_agent_sessions(id)
            ON DELETE CASCADE,

        FOREIGN KEY (assistant_message_id)
            REFERENCES streamlit_agent_messages(id)
            ON DELETE CASCADE,

        UNIQUE (assistant_message_id, call_index),

        CHECK (round_number >= 1),
        CHECK (call_index >= 1),
        CHECK (success IN (0, 1)),
        CHECK (duration_ms IS NULL OR duration_ms >= 0)
    );

    CREATE TABLE IF NOT EXISTS streamlit_agent_feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        message_id INTEGER NOT NULL UNIQUE,
        rating TEXT NOT NULL,
        reason TEXT,
        comment TEXT,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (session_id)
            REFERENCES streamlit_agent_sessions(id)
            ON DELETE CASCADE,

        FOREIGN KEY (message_id)
            REFERENCES streamlit_agent_messages(id)
            ON DELETE CASCADE,

        CHECK (rating IN ('helpful', 'not_helpful'))
    );

    CREATE INDEX IF NOT EXISTS
        idx_streamlit_agent_sessions_updated
    ON streamlit_agent_sessions(
        is_archived,
        updated_at DESC
    );

    CREATE INDEX IF NOT EXISTS
        idx_streamlit_agent_messages_session
    ON streamlit_agent_messages(
        session_id,
        id
    );

    CREATE INDEX IF NOT EXISTS
        idx_streamlit_agent_tools_session
    ON streamlit_agent_tool_calls(
        session_id,
        id
    );

    CREATE INDEX IF NOT EXISTS
        idx_streamlit_agent_tools_name
    ON streamlit_agent_tool_calls(
        tool_name,
        success,
        id
    );

    CREATE INDEX IF NOT EXISTS
        idx_streamlit_agent_feedback_session
    ON streamlit_agent_feedback(
        session_id,
        id
    );

    CREATE TRIGGER IF NOT EXISTS
        trg_streamlit_agent_message_updates_session
    AFTER INSERT ON streamlit_agent_messages
    BEGIN
        UPDATE streamlit_agent_sessions
        SET
            updated_at = CURRENT_TIMESTAMP,
            last_message_at = CURRENT_TIMESTAMP
        WHERE id = NEW.session_id;
    END;
    """

    with closing(get_connection()) as connection:
        connection.executescript(schema_sql)
        connection.commit()


def _json_dumps(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        default=str,
    )


def _json_loads(value: str | None, fallback: Any) -> Any:
    if not value:
        return fallback

    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return fallback


def build_session_title(text: str, maximum_length: int = 36) -> str:
    """根据首条用户消息生成简洁会话标题。"""

    title = re.sub(r"\s+", " ", text).strip()

    if not title:
        return DEFAULT_SESSION_TITLE

    if len(title) <= maximum_length:
        return title

    return title[: maximum_length - 1].rstrip() + "…"


def create_agent_session(title: str | None = None) -> str:
    """创建一个新的持久化Agent会话。"""

    init_streamlit_agent_tables()

    session_id = uuid.uuid4().hex
    clean_title = (title or DEFAULT_SESSION_TITLE).strip()

    if not clean_title:
        clean_title = DEFAULT_SESSION_TITLE

    with closing(get_connection()) as connection:
        connection.execute(
            """
            INSERT INTO streamlit_agent_sessions (
                id,
                title
            )
            VALUES (?, ?);
            """,
            (session_id, clean_title),
        )
        connection.commit()

    return session_id


def get_agent_session(session_id: str) -> dict[str, Any] | None:
    """读取单个Agent会话。"""

    init_streamlit_agent_tables()

    with closing(get_connection()) as connection:
        row = connection.execute(
            """
            SELECT
                s.*,
                (
                    SELECT COUNT(*)
                    FROM streamlit_agent_messages AS m
                    WHERE m.session_id = s.id
                ) AS message_count,
                (
                    SELECT COUNT(*)
                    FROM streamlit_agent_tool_calls AS t
                    WHERE t.session_id = s.id
                ) AS tool_call_count
            FROM streamlit_agent_sessions AS s
            WHERE s.id = ?;
            """,
            (session_id,),
        ).fetchone()

    if row is None:
        return None

    return {
        "id": row["id"],
        "title": row["title"],
        "is_archived": bool(row["is_archived"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "last_message_at": row["last_message_at"],
        "message_count": int(row["message_count"] or 0),
        "tool_call_count": int(row["tool_call_count"] or 0),
    }


def list_agent_sessions(
    *,
    include_archived: bool = False,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """列出Agent会话，最近更新的会话排在前面。"""

    if limit < 1 or limit > 500:
        raise ValueError("limit必须在1到500之间。")

    init_streamlit_agent_tables()

    sql = """
        SELECT
            s.*,
            (
                SELECT COUNT(*)
                FROM streamlit_agent_messages AS m
                WHERE m.session_id = s.id
            ) AS message_count,
            (
                SELECT COUNT(*)
                FROM streamlit_agent_tool_calls AS t
                WHERE t.session_id = s.id
            ) AS tool_call_count,
            (
                SELECT COUNT(*)
                FROM streamlit_agent_feedback AS f
                WHERE f.session_id = s.id
            ) AS feedback_count
        FROM streamlit_agent_sessions AS s
    """

    parameters: list[Any] = []

    if not include_archived:
        sql += " WHERE s.is_archived = 0 "

    sql += """
        ORDER BY
            COALESCE(s.last_message_at, s.created_at) DESC,
            s.id DESC
        LIMIT ?;
    """
    parameters.append(limit)

    with closing(get_connection()) as connection:
        rows = connection.execute(
            sql,
            tuple(parameters),
        ).fetchall()

    return [
        {
            "id": row["id"],
            "title": row["title"],
            "is_archived": bool(row["is_archived"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "last_message_at": row["last_message_at"],
            "message_count": int(row["message_count"] or 0),
            "tool_call_count": int(row["tool_call_count"] or 0),
            "feedback_count": int(row["feedback_count"] or 0),
        }
        for row in rows
    ]


def update_agent_session_title(session_id: str, title: str) -> None:
    """修改会话标题。"""

    clean_title = re.sub(r"\s+", " ", title).strip()

    if not clean_title:
        raise ValueError("会话标题不能为空。")

    init_streamlit_agent_tables()

    with closing(get_connection()) as connection:
        cursor = connection.execute(
            """
            UPDATE streamlit_agent_sessions
            SET
                title = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?;
            """,
            (clean_title, session_id),
        )

        if cursor.rowcount != 1:
            raise ValueError("没有找到对应会话。")

        connection.commit()


def set_agent_session_archived(
    session_id: str,
    archived: bool,
) -> None:
    """归档或恢复会话。"""

    init_streamlit_agent_tables()

    with closing(get_connection()) as connection:
        cursor = connection.execute(
            """
            UPDATE streamlit_agent_sessions
            SET
                is_archived = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?;
            """,
            (int(archived), session_id),
        )

        if cursor.rowcount != 1:
            raise ValueError("没有找到对应会话。")

        connection.commit()


def save_agent_message(
    *,
    session_id: str,
    role: str,
    content: str,
    model_name: str | None = None,
    latency_ms: float | None = None,
    metadata: dict[str, Any] | None = None,
) -> int:
    """保存一条用户或助手消息，并自动生成首轮会话标题。"""

    if role not in {"user", "assistant"}:
        raise ValueError("role必须是user或assistant。")

    clean_content = content.strip()

    if not clean_content:
        raise ValueError("消息内容不能为空。")

    init_streamlit_agent_tables()

    with closing(get_connection()) as connection:
        session_row = connection.execute(
            """
            SELECT
                title,
                (
                    SELECT COUNT(*)
                    FROM streamlit_agent_messages
                    WHERE
                        session_id = ?
                        AND role = 'user'
                ) AS user_message_count
            FROM streamlit_agent_sessions
            WHERE id = ?;
            """,
            (session_id, session_id),
        ).fetchone()

        if session_row is None:
            raise ValueError("没有找到对应会话。")

        cursor = connection.execute(
            """
            INSERT INTO streamlit_agent_messages (
                session_id,
                role,
                content,
                model_name,
                latency_ms,
                metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (
                session_id,
                role,
                clean_content,
                model_name,
                latency_ms,
                _json_dumps(metadata or {}),
            ),
        )

        message_id = int(cursor.lastrowid)

        should_set_title = (
            role == "user"
            and int(session_row["user_message_count"] or 0) == 0
            and str(session_row["title"]).strip()
            in {"", DEFAULT_SESSION_TITLE}
        )

        if should_set_title:
            connection.execute(
                """
                UPDATE streamlit_agent_sessions
                SET title = ?
                WHERE id = ?;
                """,
                (
                    build_session_title(clean_content),
                    session_id,
                ),
            )

        connection.commit()

    return message_id


def list_agent_messages(
    session_id: str,
    *,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """读取会话历史，并附带已有用户反馈。"""

    if limit < 1 or limit > 2000:
        raise ValueError("limit必须在1到2000之间。")

    init_streamlit_agent_tables()

    with closing(get_connection()) as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM (
                SELECT
                    m.*,
                    f.id AS feedback_id,
                    f.rating AS feedback_rating,
                    f.reason AS feedback_reason,
                    f.comment AS feedback_comment,
                    f.updated_at AS feedback_updated_at
                FROM streamlit_agent_messages AS m
                LEFT JOIN streamlit_agent_feedback AS f
                    ON f.message_id = m.id
                WHERE m.session_id = ?
                ORDER BY m.id DESC
                LIMIT ?
            )
            ORDER BY id ASC;
            """,
            (session_id, limit),
        ).fetchall()

    return [
        {
            "id": int(row["id"]),
            "session_id": row["session_id"],
            "role": row["role"],
            "content": row["content"],
            "model_name": row["model_name"],
            "latency_ms": row["latency_ms"],
            "metadata": _json_loads(row["metadata_json"], {}),
            "created_at": row["created_at"],
            "feedback": (
                {
                    "id": int(row["feedback_id"]),
                    "rating": row["feedback_rating"],
                    "reason": row["feedback_reason"],
                    "comment": row["feedback_comment"],
                    "updated_at": row["feedback_updated_at"],
                }
                if row["feedback_id"] is not None
                else None
            ),
        }
        for row in rows
    ]


def save_agent_tool_calls(
    *,
    session_id: str,
    assistant_message_id: int,
    traces: list[dict[str, Any]],
) -> list[int]:
    """保存一次助手回答中发生的全部工具调用。"""

    init_streamlit_agent_tables()

    saved_ids: list[int] = []

    with closing(get_connection()) as connection:
        message_row = connection.execute(
            """
            SELECT id
            FROM streamlit_agent_messages
            WHERE
                id = ?
                AND session_id = ?
                AND role = 'assistant';
            """,
            (assistant_message_id, session_id),
        ).fetchone()

        if message_row is None:
            raise ValueError("助手消息不存在或不属于当前会话。")

        for call_index, trace in enumerate(traces, start=1):
            cursor = connection.execute(
                """
                INSERT INTO streamlit_agent_tool_calls (
                    session_id,
                    assistant_message_id,
                    round_number,
                    call_index,
                    call_id,
                    tool_name,
                    arguments_json,
                    output_json,
                    success,
                    duration_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    session_id,
                    assistant_message_id,
                    int(trace.get("round") or 1),
                    call_index,
                    trace.get("call_id"),
                    str(trace.get("tool_name") or "unknown"),
                    _json_dumps(trace.get("arguments") or {}),
                    _json_dumps(trace.get("output")),
                    int(bool(trace.get("success", False))),
                    (
                        float(trace["duration_ms"])
                        if trace.get("duration_ms") is not None
                        else None
                    ),
                ),
            )
            saved_ids.append(int(cursor.lastrowid))

        connection.commit()

    return saved_ids


def list_agent_tool_calls(
    *,
    session_id: str | None = None,
    tool_name: str | None = None,
    success: bool | None = None,
    limit: int = 200,
    include_payloads: bool = False,
) -> list[dict[str, Any]]:
    """按会话、工具和成功状态查询工具审计记录。"""

    if limit < 1 or limit > 2000:
        raise ValueError("limit必须在1到2000之间。")

    init_streamlit_agent_tables()

    conditions: list[str] = []
    parameters: list[Any] = []

    if session_id is not None:
        conditions.append("t.session_id = ?")
        parameters.append(session_id)

    if tool_name:
        conditions.append("t.tool_name = ?")
        parameters.append(tool_name)

    if success is not None:
        conditions.append("t.success = ?")
        parameters.append(int(success))

    where_sql = (
        " WHERE " + " AND ".join(conditions)
        if conditions
        else ""
    )

    sql = f"""
        SELECT
            t.*,
            s.title AS session_title,
            m.content AS assistant_content
        FROM streamlit_agent_tool_calls AS t
        JOIN streamlit_agent_sessions AS s
            ON s.id = t.session_id
        JOIN streamlit_agent_messages AS m
            ON m.id = t.assistant_message_id
        {where_sql}
        ORDER BY t.id DESC
        LIMIT ?;
    """
    parameters.append(limit)

    with closing(get_connection()) as connection:
        rows = connection.execute(
            sql,
            tuple(parameters),
        ).fetchall()

    results: list[dict[str, Any]] = []

    for row in rows:
        record = {
            "id": int(row["id"]),
            "session_id": row["session_id"],
            "session_title": row["session_title"],
            "assistant_message_id": int(row["assistant_message_id"]),
            "round_number": int(row["round_number"]),
            "call_index": int(row["call_index"]),
            "call_id": row["call_id"],
            "tool_name": row["tool_name"],
            "success": bool(row["success"]),
            "duration_ms": row["duration_ms"],
            "created_at": row["created_at"],
            "assistant_preview": str(row["assistant_content"])[:160],
        }

        if include_payloads:
            record["arguments"] = _json_loads(
                row["arguments_json"],
                {},
            )
            record["output"] = _json_loads(
                row["output_json"],
                None,
            )

        results.append(record)

    return results


def get_agent_tool_call(tool_call_id: int) -> dict[str, Any] | None:
    """读取一条完整工具审计记录。"""

    init_streamlit_agent_tables()

    with closing(get_connection()) as connection:
        row = connection.execute(
            """
            SELECT
                t.*,
                s.title AS session_title,
                m.content AS assistant_content
            FROM streamlit_agent_tool_calls AS t
            JOIN streamlit_agent_sessions AS s
                ON s.id = t.session_id
            JOIN streamlit_agent_messages AS m
                ON m.id = t.assistant_message_id
            WHERE t.id = ?;
            """,
            (tool_call_id,),
        ).fetchone()

    if row is None:
        return None

    return {
        "id": int(row["id"]),
        "session_id": row["session_id"],
        "session_title": row["session_title"],
        "assistant_message_id": int(row["assistant_message_id"]),
        "round_number": int(row["round_number"]),
        "call_index": int(row["call_index"]),
        "call_id": row["call_id"],
        "tool_name": row["tool_name"],
        "arguments": _json_loads(row["arguments_json"], {}),
        "output": _json_loads(row["output_json"], None),
        "success": bool(row["success"]),
        "duration_ms": row["duration_ms"],
        "assistant_content": row["assistant_content"],
        "created_at": row["created_at"],
    }


def list_distinct_tool_names() -> list[str]:
    """列出已经实际调用过的工具名称。"""

    init_streamlit_agent_tables()

    with closing(get_connection()) as connection:
        rows = connection.execute(
            """
            SELECT DISTINCT tool_name
            FROM streamlit_agent_tool_calls
            ORDER BY tool_name ASC;
            """
        ).fetchall()

    return [str(row["tool_name"]) for row in rows]


def save_message_feedback(
    *,
    session_id: str,
    message_id: int,
    rating: str,
    reason: str | None = None,
    comment: str | None = None,
) -> int:
    """新增或更新一条助手回答反馈。"""

    if rating not in {"helpful", "not_helpful"}:
        raise ValueError("rating必须是helpful或not_helpful。")

    init_streamlit_agent_tables()

    with closing(get_connection()) as connection:
        message_row = connection.execute(
            """
            SELECT id
            FROM streamlit_agent_messages
            WHERE
                id = ?
                AND session_id = ?
                AND role = 'assistant';
            """,
            (message_id, session_id),
        ).fetchone()

        if message_row is None:
            raise ValueError("只能评价当前会话中的助手消息。")

        connection.execute(
            """
            INSERT INTO streamlit_agent_feedback (
                session_id,
                message_id,
                rating,
                reason,
                comment
            )
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(message_id)
            DO UPDATE SET
                rating = excluded.rating,
                reason = excluded.reason,
                comment = excluded.comment,
                updated_at = CURRENT_TIMESTAMP;
            """,
            (
                session_id,
                message_id,
                rating,
                reason.strip() if reason else None,
                comment.strip() if comment else None,
            ),
        )

        row = connection.execute(
            """
            SELECT id
            FROM streamlit_agent_feedback
            WHERE message_id = ?;
            """,
            (message_id,),
        ).fetchone()

        connection.commit()

    if row is None:
        raise RuntimeError("保存反馈失败。")

    return int(row["id"])


def list_feedback_records(
    *,
    session_id: str | None = None,
    rating: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """查询用户反馈记录。"""

    if rating is not None and rating not in {
        "helpful",
        "not_helpful",
    }:
        raise ValueError("rating参数无效。")

    init_streamlit_agent_tables()

    conditions: list[str] = []
    parameters: list[Any] = []

    if session_id is not None:
        conditions.append("f.session_id = ?")
        parameters.append(session_id)

    if rating is not None:
        conditions.append("f.rating = ?")
        parameters.append(rating)

    where_sql = (
        " WHERE " + " AND ".join(conditions)
        if conditions
        else ""
    )

    sql = f"""
        SELECT
            f.*,
            s.title AS session_title,
            m.content AS message_content,
            m.model_name,
            m.latency_ms
        FROM streamlit_agent_feedback AS f
        JOIN streamlit_agent_sessions AS s
            ON s.id = f.session_id
        JOIN streamlit_agent_messages AS m
            ON m.id = f.message_id
        {where_sql}
        ORDER BY f.updated_at DESC
        LIMIT ?;
    """
    parameters.append(limit)

    with closing(get_connection()) as connection:
        rows = connection.execute(
            sql,
            tuple(parameters),
        ).fetchall()

    return [
        {
            "id": int(row["id"]),
            "session_id": row["session_id"],
            "session_title": row["session_title"],
            "message_id": int(row["message_id"]),
            "rating": row["rating"],
            "reason": row["reason"],
            "comment": row["comment"],
            "message_preview": str(row["message_content"])[:220],
            "model_name": row["model_name"],
            "latency_ms": row["latency_ms"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        for row in rows
    ]


def get_agent_persistence_summary() -> dict[str, Any]:
    """汇总会话持久化、工具审计和反馈指标。"""

    init_streamlit_agent_tables()

    with closing(get_connection()) as connection:
        row = connection.execute(
            """
            SELECT
                (
                    SELECT COUNT(*)
                    FROM streamlit_agent_sessions
                ) AS session_count,
                (
                    SELECT COUNT(*)
                    FROM streamlit_agent_sessions
                    WHERE is_archived = 0
                ) AS active_session_count,
                (
                    SELECT COUNT(*)
                    FROM streamlit_agent_messages
                ) AS message_count,
                (
                    SELECT COUNT(*)
                    FROM streamlit_agent_tool_calls
                ) AS tool_call_count,
                (
                    SELECT SUM(success)
                    FROM streamlit_agent_tool_calls
                ) AS successful_tool_call_count,
                (
                    SELECT AVG(duration_ms)
                    FROM streamlit_agent_tool_calls
                    WHERE duration_ms IS NOT NULL
                ) AS average_tool_duration_ms,
                (
                    SELECT AVG(latency_ms)
                    FROM streamlit_agent_messages
                    WHERE
                        role = 'assistant'
                        AND latency_ms IS NOT NULL
                ) AS average_agent_latency_ms,
                (
                    SELECT COUNT(*)
                    FROM streamlit_agent_feedback
                ) AS feedback_count,
                (
                    SELECT COUNT(*)
                    FROM streamlit_agent_feedback
                    WHERE rating = 'helpful'
                ) AS helpful_count,
                (
                    SELECT COUNT(*)
                    FROM streamlit_agent_feedback
                    WHERE rating = 'not_helpful'
                ) AS not_helpful_count;
            """
        ).fetchone()

    tool_count = int(row["tool_call_count"] or 0)
    feedback_count = int(row["feedback_count"] or 0)

    return {
        "session_count": int(row["session_count"] or 0),
        "active_session_count": int(row["active_session_count"] or 0),
        "message_count": int(row["message_count"] or 0),
        "tool_call_count": tool_count,
        "successful_tool_call_count": int(
            row["successful_tool_call_count"] or 0
        ),
        "tool_success_rate": (
            float(row["successful_tool_call_count"] or 0) / tool_count
            if tool_count
            else None
        ),
        "average_tool_duration_ms": (
            round(float(row["average_tool_duration_ms"]), 2)
            if row["average_tool_duration_ms"] is not None
            else None
        ),
        "average_agent_latency_ms": (
            round(float(row["average_agent_latency_ms"]), 2)
            if row["average_agent_latency_ms"] is not None
            else None
        ),
        "feedback_count": feedback_count,
        "helpful_count": int(row["helpful_count"] or 0),
        "not_helpful_count": int(row["not_helpful_count"] or 0),
        "helpful_rate": (
            float(row["helpful_count"] or 0) / feedback_count
            if feedback_count
            else None
        ),
    }