from __future__ import annotations

import sqlite3
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_ROOT / "scholarflow.db"


def get_connection() -> sqlite3.Connection:
    """创建并返回 SQLite 数据库连接。"""

    connection = sqlite3.connect(DATABASE_PATH)

    # 查询结果可以使用 row["字段名"] 读取
    connection.row_factory = sqlite3.Row

    # 启用外键约束
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def init_database() -> None:
    """初始化 ScholarFlow 使用的全部数据表。"""

    schema_sql = """
    CREATE TABLE IF NOT EXISTS papers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,

        openalex_id TEXT UNIQUE,

        title TEXT NOT NULL,

        authors_json TEXT NOT NULL DEFAULT '[]',

        publication_year INTEGER,

        journal TEXT,

        doi TEXT UNIQUE,

        cited_by_count INTEGER NOT NULL DEFAULT 0,

        verification_status TEXT NOT NULL DEFAULT 'not_verified',

        doi_matches INTEGER,

        title_similarity REAL,

        year_matches INTEGER,

        author_overlap REAL,

        crossref_title TEXT,

        crossref_year INTEGER,

        crossref_journal TEXT,

        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

        CHECK (cited_by_count >= 0),

        CHECK (
            verification_status IN (
                'verified',
                'partially_verified',
                'not_verified',
                'no_doi',
                'error'
            )
        ),

        CHECK (
            title_similarity IS NULL
            OR (
                title_similarity >= 0
                AND title_similarity <= 1
            )
        ),

        CHECK (
            author_overlap IS NULL
            OR (
                author_overlap >= 0
                AND author_overlap <= 1
            )
        )
    );


    CREATE TABLE IF NOT EXISTS agent_sessions (
        session_id TEXT PRIMARY KEY,

        context_json TEXT NOT NULL DEFAULT '[]',

        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    );


    CREATE TABLE IF NOT EXISTS agent_messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,

        session_id TEXT NOT NULL,

        role TEXT NOT NULL,

        content TEXT NOT NULL,

        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (session_id)
            REFERENCES agent_sessions(session_id)
            ON DELETE CASCADE,

        CHECK (
            role IN (
                'user',
                'assistant',
                'system'
            )
        )
    );


    CREATE TABLE IF NOT EXISTS tool_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,

        session_id TEXT NOT NULL,

        tool_name TEXT NOT NULL,

        arguments_json TEXT NOT NULL,

        output_json TEXT NOT NULL,

        success INTEGER NOT NULL,

        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (session_id)
            REFERENCES agent_sessions(session_id)
            ON DELETE CASCADE,

        CHECK (success IN (0, 1))
    );


    CREATE TABLE IF NOT EXISTS pending_actions (
        action_id TEXT PRIMARY KEY,

        session_id TEXT NOT NULL,

        action_type TEXT NOT NULL,

        payload_json TEXT NOT NULL,

        status TEXT NOT NULL DEFAULT 'pending',

        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (session_id)
            REFERENCES agent_sessions(session_id)
            ON DELETE CASCADE,

        CHECK (
            status IN (
                'pending',
                'confirmed',
                'cancelled',
                'failed'
            )
        )
    );


    CREATE INDEX IF NOT EXISTS idx_agent_messages_session
    ON agent_messages(session_id, id);


    CREATE INDEX IF NOT EXISTS idx_tool_logs_session
    ON tool_logs(session_id, id);


    CREATE INDEX IF NOT EXISTS idx_pending_actions_session
    ON pending_actions(session_id, status);
    """

    with get_connection() as connection:
        connection.executescript(schema_sql)
        connection.commit()


def get_database_path() -> Path:
    """返回数据库文件路径。"""

    return DATABASE_PATH