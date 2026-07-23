from __future__ import annotations

import json
from contextlib import closing
from typing import Any
from uuid import uuid4

from database.connection import (
    get_connection,
    init_database,
)


def create_session(
    session_id: str | None = None,
) -> str:
    """创建新的 Agent 会话。"""

    init_database()

    actual_session_id = (
        session_id.strip()
        if session_id
        else uuid4().hex
    )

    if not actual_session_id:
        actual_session_id = uuid4().hex

    with closing(get_connection()) as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO agent_sessions (
                session_id,
                context_json
            )
            VALUES (?, '[]');
            """,
            (actual_session_id,),
        )

        connection.commit()

    return actual_session_id


def session_exists(
    session_id: str,
) -> bool:
    """判断会话是否存在。"""

    init_database()

    with closing(get_connection()) as connection:
        row = connection.execute(
            """
            SELECT session_id
            FROM agent_sessions
            WHERE session_id = ?;
            """,
            (session_id,),
        ).fetchone()

    return row is not None


def load_context(
    session_id: str,
) -> list[dict[str, Any]] | None:
    """读取会话的完整模型上下文。"""

    init_database()

    with closing(get_connection()) as connection:
        row = connection.execute(
            """
            SELECT context_json
            FROM agent_sessions
            WHERE session_id = ?;
            """,
            (session_id,),
        ).fetchone()

    if row is None:
        return None

    try:
        context = json.loads(
            row["context_json"]
        )

    except json.JSONDecodeError:
        return []

    if not isinstance(context, list):
        return []

    return context


def save_context(
    session_id: str,
    input_items: list[dict[str, Any]],
) -> None:
    """保存完整模型上下文。"""

    context_json = json.dumps(
        input_items,
        ensure_ascii=False,
        default=str,
    )

    with closing(get_connection()) as connection:
        connection.execute(
            """
            UPDATE agent_sessions
            SET
                context_json = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE session_id = ?;
            """,
            (
                context_json,
                session_id,
            ),
        )

        connection.commit()


def save_message(
    session_id: str,
    role: str,
    content: str,
) -> None:
    """保存一条用户或助手消息。"""

    if role not in {
        "user",
        "assistant",
        "system",
    }:
        raise ValueError(
            f"不支持的消息角色：{role}"
        )

    with closing(get_connection()) as connection:
        connection.execute(
            """
            INSERT INTO agent_messages (
                session_id,
                role,
                content
            )
            VALUES (?, ?, ?);
            """,
            (
                session_id,
                role,
                content,
            ),
        )

        connection.execute(
            """
            UPDATE agent_sessions
            SET updated_at = CURRENT_TIMESTAMP
            WHERE session_id = ?;
            """,
            (session_id,),
        )

        connection.commit()


def list_messages(
    session_id: str,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """读取最近的会话消息。"""

    if limit < 1 or limit > 200:
        raise ValueError(
            "消息查询数量必须在1到200之间。"
        )

    with closing(get_connection()) as connection:
        rows = connection.execute(
            """
            SELECT
                id,
                role,
                content,
                created_at
            FROM agent_messages
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?;
            """,
            (
                session_id,
                limit,
            ),
        ).fetchall()

    results = [
        {
            "id": row["id"],
            "role": row["role"],
            "content": row["content"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]

    results.reverse()

    return results


def save_tool_log(
    session_id: str,
    tool_name: str,
    arguments: dict[str, Any],
    output_json: str,
    success: bool,
) -> None:
    """保存一次工具调用日志。"""

    arguments_json = json.dumps(
        arguments,
        ensure_ascii=False,
        default=str,
    )

    with closing(get_connection()) as connection:
        connection.execute(
            """
            INSERT INTO tool_logs (
                session_id,
                tool_name,
                arguments_json,
                output_json,
                success
            )
            VALUES (?, ?, ?, ?, ?);
            """,
            (
                session_id,
                tool_name,
                arguments_json,
                output_json,
                int(success),
            ),
        )

        connection.commit()


def list_tool_logs(
    session_id: str,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """查询最近的工具调用日志。"""

    if limit < 1 or limit > 200:
        raise ValueError(
            "日志查询数量必须在1到200之间。"
        )

    with closing(get_connection()) as connection:
        rows = connection.execute(
            """
            SELECT
                id,
                tool_name,
                arguments_json,
                output_json,
                success,
                created_at
            FROM tool_logs
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?;
            """,
            (
                session_id,
                limit,
            ),
        ).fetchall()

    results = [
        {
            "id": row["id"],
            "tool_name": row["tool_name"],
            "arguments_json": row["arguments_json"],
            "output_json": row["output_json"],
            "success": bool(row["success"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]

    results.reverse()

    return results


def create_pending_delete_action(
    session_id: str,
    paper_id: int,
    title: str,
) -> str:
    """创建等待人工确认的删除操作。"""

    action_id = uuid4().hex

    payload = {
        "paper_id": paper_id,
        "title": title,
    }

    payload_json = json.dumps(
        payload,
        ensure_ascii=False,
    )

    with closing(get_connection()) as connection:
        try:
            # 同一会话只保留一个待确认操作
            connection.execute(
                """
                UPDATE pending_actions
                SET
                    status = 'cancelled',
                    updated_at = CURRENT_TIMESTAMP
                WHERE
                    session_id = ?
                    AND status = 'pending';
                """,
                (session_id,),
            )

            connection.execute(
                """
                INSERT INTO pending_actions (
                    action_id,
                    session_id,
                    action_type,
                    payload_json,
                    status
                )
                VALUES (
                    ?,
                    ?,
                    'delete_paper',
                    ?,
                    'pending'
                );
                """,
                (
                    action_id,
                    session_id,
                    payload_json,
                ),
            )

            connection.commit()

        except Exception:
            connection.rollback()
            raise

    return action_id


def get_pending_action(
    session_id: str,
) -> dict[str, Any] | None:
    """读取当前会话等待确认的操作。"""

    with closing(get_connection()) as connection:
        row = connection.execute(
            """
            SELECT
                action_id,
                action_type,
                payload_json,
                created_at
            FROM pending_actions
            WHERE
                session_id = ?
                AND status = 'pending'
            ORDER BY created_at DESC
            LIMIT 1;
            """,
            (session_id,),
        ).fetchone()

    if row is None:
        return None

    try:
        payload = json.loads(
            row["payload_json"]
        )

    except json.JSONDecodeError:
        payload = {}

    return {
        "action_id": row["action_id"],
        "action_type": row["action_type"],
        "payload": payload,
        "created_at": row["created_at"],
    }


def finish_pending_action(
    action_id: str,
    status: str,
) -> None:
    """更新待确认操作的最终状态。"""

    if status not in {
        "confirmed",
        "cancelled",
        "failed",
    }:
        raise ValueError(
            f"无效的操作状态：{status}"
        )

    with closing(get_connection()) as connection:
        connection.execute(
            """
            UPDATE pending_actions
            SET
                status = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE action_id = ?;
            """,
            (
                status,
                action_id,
            ),
        )

        connection.commit()