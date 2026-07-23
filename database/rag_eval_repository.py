from __future__ import annotations

import json
from contextlib import closing
from typing import Any

from database.chunk_repository import (
    init_chunk_tables,
)
from database.connection import (
    get_connection,
)


def init_rag_eval_tables() -> None:
    """初始化RAG运行记录和评估数据表。"""

    init_chunk_tables()

    schema_sql = """
    CREATE TABLE IF NOT EXISTS rag_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,

        question TEXT NOT NULL,

        document_id INTEGER,

        top_k INTEGER NOT NULL,

        candidate_limit INTEGER NOT NULL,

        max_context_chars INTEGER NOT NULL,

        embedding_model TEXT,

        answer_model TEXT,

        retrieval_method TEXT,

        answer_text TEXT,

        result_json TEXT,

        success INTEGER NOT NULL,

        citation_validation_passed INTEGER,

        retrieved_candidate_count INTEGER,

        source_count INTEGER,

        latency_ms REAL NOT NULL,

        error_type TEXT,

        error_message TEXT,

        created_at TEXT NOT NULL
            DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (document_id)
            REFERENCES pdf_documents(id)
            ON DELETE SET NULL,

        CHECK (top_k >= 1),

        CHECK (candidate_limit >= top_k),

        CHECK (max_context_chars >= 1000),

        CHECK (success IN (0, 1)),

        CHECK (
            citation_validation_passed IS NULL
            OR citation_validation_passed IN (0, 1)
        ),

        CHECK (latency_ms >= 0)
    );


    CREATE TABLE IF NOT EXISTS rag_run_sources (
        id INTEGER PRIMARY KEY AUTOINCREMENT,

        run_id INTEGER NOT NULL,

        source_id TEXT NOT NULL,

        rank_position INTEGER NOT NULL,

        chunk_id INTEGER NOT NULL,

        document_id INTEGER NOT NULL,

        document_title TEXT,

        section_title TEXT,

        start_page INTEGER NOT NULL,

        end_page INTEGER NOT NULL,

        page_numbers_json TEXT NOT NULL,

        hybrid_score REAL,

        semantic_score REAL,

        cited INTEGER NOT NULL DEFAULT 0,

        created_at TEXT NOT NULL
            DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (run_id)
            REFERENCES rag_runs(id)
            ON DELETE CASCADE,

        FOREIGN KEY (chunk_id)
            REFERENCES document_chunks(id)
            ON DELETE CASCADE,

        FOREIGN KEY (document_id)
            REFERENCES pdf_documents(id)
            ON DELETE CASCADE,

        UNIQUE (
            run_id,
            source_id
        ),

        CHECK (rank_position >= 1),

        CHECK (start_page >= 1),

        CHECK (end_page >= start_page),

        CHECK (cited IN (0, 1))
    );


    CREATE TABLE IF NOT EXISTS rag_eval_cases (
        id INTEGER PRIMARY KEY AUTOINCREMENT,

        name TEXT NOT NULL UNIQUE,

        question TEXT NOT NULL,

        document_id INTEGER,

        top_k INTEGER NOT NULL DEFAULT 6,

        expected_chunk_ids_json TEXT NOT NULL
            DEFAULT '[]',

        expected_page_numbers_json TEXT NOT NULL
            DEFAULT '[]',

        expected_keywords_json TEXT NOT NULL
            DEFAULT '[]',

        notes TEXT,

        is_active INTEGER NOT NULL DEFAULT 1,

        created_at TEXT NOT NULL
            DEFAULT CURRENT_TIMESTAMP,

        updated_at TEXT NOT NULL
            DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (document_id)
            REFERENCES pdf_documents(id)
            ON DELETE SET NULL,

        CHECK (top_k >= 1 AND top_k <= 12),

        CHECK (is_active IN (0, 1))
    );


    CREATE TABLE IF NOT EXISTS rag_eval_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,

        case_id INTEGER NOT NULL,

        run_id INTEGER NOT NULL,

        retrieval_hit INTEGER,

        retrieval_recall REAL,

        reciprocal_rank REAL,

        citation_validity INTEGER,

        citation_precision REAL,

        citation_recall REAL,

        keyword_coverage REAL,

        human_faithfulness INTEGER,

        human_completeness INTEGER,

        human_notes TEXT,

        created_at TEXT NOT NULL
            DEFAULT CURRENT_TIMESTAMP,

        updated_at TEXT NOT NULL
            DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY (case_id)
            REFERENCES rag_eval_cases(id)
            ON DELETE CASCADE,

        FOREIGN KEY (run_id)
            REFERENCES rag_runs(id)
            ON DELETE CASCADE,

        UNIQUE (
            case_id,
            run_id
        ),

        CHECK (
            retrieval_hit IS NULL
            OR retrieval_hit IN (0, 1)
        ),

        CHECK (
            retrieval_recall IS NULL
            OR (
                retrieval_recall >= 0
                AND retrieval_recall <= 1
            )
        ),

        CHECK (
            reciprocal_rank IS NULL
            OR (
                reciprocal_rank >= 0
                AND reciprocal_rank <= 1
            )
        ),

        CHECK (
            citation_validity IS NULL
            OR citation_validity IN (0, 1)
        ),

        CHECK (
            citation_precision IS NULL
            OR (
                citation_precision >= 0
                AND citation_precision <= 1
            )
        ),

        CHECK (
            citation_recall IS NULL
            OR (
                citation_recall >= 0
                AND citation_recall <= 1
            )
        ),

        CHECK (
            keyword_coverage IS NULL
            OR (
                keyword_coverage >= 0
                AND keyword_coverage <= 1
            )
        ),

        CHECK (
            human_faithfulness IS NULL
            OR (
                human_faithfulness >= 0
                AND human_faithfulness <= 4
            )
        ),

        CHECK (
            human_completeness IS NULL
            OR (
                human_completeness >= 0
                AND human_completeness <= 4
            )
        )
    );


    CREATE INDEX IF NOT EXISTS
        idx_rag_runs_created
    ON rag_runs(created_at);


    CREATE INDEX IF NOT EXISTS
        idx_rag_run_sources_run
    ON rag_run_sources(
        run_id,
        rank_position
    );


    CREATE INDEX IF NOT EXISTS
        idx_rag_eval_cases_active
    ON rag_eval_cases(
        is_active,
        id
    );


    CREATE INDEX IF NOT EXISTS
        idx_rag_eval_results_case
    ON rag_eval_results(
        case_id,
        id
    );
    """

    with closing(
        get_connection()
    ) as connection:
        connection.executescript(
            schema_sql
        )

        connection.commit()


def _load_json_list(
    value: str | None,
) -> list[Any]:
    """安全读取数据库中的JSON列表。"""

    if not value:
        return []

    try:
        result = json.loads(value)

    except json.JSONDecodeError:
        return []

    if not isinstance(result, list):
        return []

    return result


def save_rag_run(
    *,
    question: str,
    document_id: int | None,
    top_k: int,
    candidate_limit: int,
    max_context_chars: int,
    embedding_model: str | None,
    latency_ms: float,
    result: dict[str, Any] | None = None,
    error: Exception | None = None,
) -> int:
    """保存一次RAG运行及其检索来源。"""

    init_rag_eval_tables()

    success = (
        result is not None
        and error is None
    )

    answer_text: str | None = None
    answer_model: str | None = None
    retrieval_method: str | None = None
    citation_validation: bool | None = None
    retrieved_candidate_count: int | None = None
    source_count: int | None = None
    result_json: str | None = None

    if result is not None:
        answer_text = str(
            result.get(
                "answer",
                "",
            )
        )

        answer_model_value = result.get(
            "used_model"
        )

        if answer_model_value is not None:
            answer_model = str(
                answer_model_value
            )

        retrieval_value = result.get(
            "retrieval_method"
        )

        if retrieval_value is not None:
            retrieval_method = str(
                retrieval_value
            )

        citation_value = result.get(
            "citation_validation_passed"
        )

        if citation_value is not None:
            citation_validation = bool(
                citation_value
            )

        candidate_value = result.get(
            "retrieved_candidate_count"
        )

        if candidate_value is not None:
            retrieved_candidate_count = int(
                candidate_value
            )

        source_count_value = result.get(
            "source_count"
        )

        if source_count_value is not None:
            source_count = int(
                source_count_value
            )

        result_json = json.dumps(
            result,
            ensure_ascii=False,
            default=str,
        )

    error_type = (
        type(error).__name__
        if error is not None
        else None
    )

    error_message = (
        str(error)
        if error is not None
        else None
    )

    with closing(
        get_connection()
    ) as connection:
        try:
            cursor = connection.execute(
                """
                INSERT INTO rag_runs (
                    question,
                    document_id,
                    top_k,
                    candidate_limit,
                    max_context_chars,
                    embedding_model,
                    answer_model,
                    retrieval_method,
                    answer_text,
                    result_json,
                    success,
                    citation_validation_passed,
                    retrieved_candidate_count,
                    source_count,
                    latency_ms,
                    error_type,
                    error_message
                )
                VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?
                );
                """,
                (
                    question,
                    document_id,
                    top_k,
                    candidate_limit,
                    max_context_chars,
                    embedding_model,
                    answer_model,
                    retrieval_method,
                    answer_text,
                    result_json,
                    int(success),
                    (
                        int(citation_validation)
                        if citation_validation
                        is not None
                        else None
                    ),
                    retrieved_candidate_count,
                    source_count,
                    latency_ms,
                    error_type,
                    error_message,
                ),
            )

            run_id = int(
                cursor.lastrowid
            )

            if result is not None:
                cited_source_ids = {
                    str(source_id)
                    for source_id
                    in result.get(
                        "cited_source_ids",
                        [],
                    )
                }

                sources = result.get(
                    "sources",
                    [],
                )

                for rank_position, source in enumerate(
                    sources,
                    start=1,
                ):
                    source_id = str(
                        source["source_id"]
                    )

                    connection.execute(
                        """
                        INSERT INTO rag_run_sources (
                            run_id,
                            source_id,
                            rank_position,
                            chunk_id,
                            document_id,
                            document_title,
                            section_title,
                            start_page,
                            end_page,
                            page_numbers_json,
                            hybrid_score,
                            semantic_score,
                            cited
                        )
                        VALUES (
                            ?, ?, ?, ?, ?, ?,
                            ?, ?, ?, ?, ?, ?, ?
                        );
                        """,
                        (
                            run_id,
                            source_id,
                            rank_position,
                            int(
                                source[
                                    "chunk_id"
                                ]
                            ),
                            int(
                                source[
                                    "document_id"
                                ]
                            ),
                            source.get(
                                "document_title"
                            ),
                            source.get(
                                "section_title"
                            ),
                            int(
                                source[
                                    "start_page"
                                ]
                            ),
                            int(
                                source[
                                    "end_page"
                                ]
                            ),
                            json.dumps(
                                source.get(
                                    "page_numbers",
                                    [],
                                ),
                                ensure_ascii=False,
                            ),
                            source.get(
                                "hybrid_score"
                            ),
                            source.get(
                                "semantic_score"
                            ),
                            int(
                                source_id
                                in cited_source_ids
                            ),
                        ),
                    )

            connection.commit()

            return run_id

        except Exception:
            connection.rollback()
            raise


def get_rag_run(
    run_id: int,
) -> dict[str, Any] | None:
    """读取一条RAG运行记录。"""

    init_rag_eval_tables()

    with closing(
        get_connection()
    ) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM rag_runs
            WHERE id = ?;
            """,
            (run_id,),
        ).fetchone()

    if row is None:
        return None

    result_data: dict[str, Any] = {}

    if row["result_json"]:
        try:
            parsed = json.loads(
                row["result_json"]
            )

            if isinstance(parsed, dict):
                result_data = parsed

        except json.JSONDecodeError:
            pass

    return {
        "id": row["id"],
        "question": row["question"],
        "document_id": (
            row["document_id"]
        ),
        "top_k": row["top_k"],
        "candidate_limit": (
            row["candidate_limit"]
        ),
        "max_context_chars": (
            row["max_context_chars"]
        ),
        "embedding_model": (
            row["embedding_model"]
        ),
        "answer_model": (
            row["answer_model"]
        ),
        "retrieval_method": (
            row["retrieval_method"]
        ),
        "answer_text": (
            row["answer_text"]
        ),
        "success": bool(
            row["success"]
        ),
        "citation_validation_passed": (
            bool(
                row[
                    "citation_validation_passed"
                ]
            )
            if row[
                "citation_validation_passed"
            ]
            is not None
            else None
        ),
        "retrieved_candidate_count": (
            row[
                "retrieved_candidate_count"
            ]
        ),
        "source_count": (
            row["source_count"]
        ),
        "latency_ms": (
            row["latency_ms"]
        ),
        "error_type": row["error_type"],
        "error_message": (
            row["error_message"]
        ),
        "created_at": row["created_at"],
        "result": result_data,
    }


def list_rag_run_sources(
    run_id: int,
) -> list[dict[str, Any]]:
    """读取某次RAG运行使用的来源。"""

    init_rag_eval_tables()

    with closing(
        get_connection()
    ) as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM rag_run_sources
            WHERE run_id = ?
            ORDER BY rank_position ASC;
            """,
            (run_id,),
        ).fetchall()

    results: list[
        dict[str, Any]
    ] = []

    for row in rows:
        page_numbers = _load_json_list(
            row["page_numbers_json"]
        )

        results.append(
            {
                "id": row["id"],
                "run_id": row["run_id"],
                "source_id": (
                    row["source_id"]
                ),
                "rank_position": (
                    row["rank_position"]
                ),
                "chunk_id": (
                    row["chunk_id"]
                ),
                "document_id": (
                    row["document_id"]
                ),
                "document_title": (
                    row["document_title"]
                ),
                "section_title": (
                    row["section_title"]
                ),
                "start_page": (
                    row["start_page"]
                ),
                "end_page": (
                    row["end_page"]
                ),
                "page_numbers": [
                    int(value)
                    for value in page_numbers
                ],
                "hybrid_score": (
                    row["hybrid_score"]
                ),
                "semantic_score": (
                    row["semantic_score"]
                ),
                "cited": bool(
                    row["cited"]
                ),
            }
        )

    return results


def create_or_update_eval_case(
    *,
    name: str,
    question: str,
    document_id: int | None,
    top_k: int,
    expected_chunk_ids: list[int],
    expected_page_numbers: list[int],
    expected_keywords: list[str],
    notes: str | None = None,
    is_active: bool = True,
) -> int:
    """创建或更新一条RAG评估题。"""

    init_rag_eval_tables()

    name = name.strip()
    question = question.strip()

    if not name:
        raise ValueError(
            "评估题名称不能为空。"
        )

    if not question:
        raise ValueError(
            "评估问题不能为空。"
        )

    if top_k < 1 or top_k > 12:
        raise ValueError(
            "top_k必须在1到12之间。"
        )

    clean_chunk_ids = sorted(
        {
            int(value)
            for value in expected_chunk_ids
            if int(value) > 0
        }
    )

    clean_page_numbers = sorted(
        {
            int(value)
            for value in expected_page_numbers
            if int(value) > 0
        }
    )

    clean_keywords: list[str] = []

    for keyword in expected_keywords:
        keyword = keyword.strip()

        if (
            keyword
            and keyword.casefold()
            not in {
                existing.casefold()
                for existing
                in clean_keywords
            }
        ):
            clean_keywords.append(
                keyword
            )

    with closing(
        get_connection()
    ) as connection:
        connection.execute(
            """
            INSERT INTO rag_eval_cases (
                name,
                question,
                document_id,
                top_k,
                expected_chunk_ids_json,
                expected_page_numbers_json,
                expected_keywords_json,
                notes,
                is_active
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(name)
            DO UPDATE SET
                question =
                    excluded.question,
                document_id =
                    excluded.document_id,
                top_k =
                    excluded.top_k,
                expected_chunk_ids_json =
                    excluded.expected_chunk_ids_json,
                expected_page_numbers_json =
                    excluded.expected_page_numbers_json,
                expected_keywords_json =
                    excluded.expected_keywords_json,
                notes =
                    excluded.notes,
                is_active =
                    excluded.is_active,
                updated_at =
                    CURRENT_TIMESTAMP;
            """,
            (
                name,
                question,
                document_id,
                top_k,
                json.dumps(
                    clean_chunk_ids,
                    ensure_ascii=False,
                ),
                json.dumps(
                    clean_page_numbers,
                    ensure_ascii=False,
                ),
                json.dumps(
                    clean_keywords,
                    ensure_ascii=False,
                ),
                notes,
                int(is_active),
            ),
        )

        row = connection.execute(
            """
            SELECT id
            FROM rag_eval_cases
            WHERE name = ?;
            """,
            (name,),
        ).fetchone()

        connection.commit()

    if row is None:
        raise RuntimeError(
            "保存评估题失败。"
        )

    return int(row["id"])


def _eval_case_from_row(
    row: Any,
) -> dict[str, Any]:
    """将评估题数据库记录转换为字典。"""

    return {
        "id": row["id"],
        "name": row["name"],
        "question": row["question"],
        "document_id": (
            row["document_id"]
        ),
        "top_k": row["top_k"],
        "expected_chunk_ids": [
            int(value)
            for value in _load_json_list(
                row[
                    "expected_chunk_ids_json"
                ]
            )
        ],
        "expected_page_numbers": [
            int(value)
            for value in _load_json_list(
                row[
                    "expected_page_numbers_json"
                ]
            )
        ],
        "expected_keywords": [
            str(value)
            for value in _load_json_list(
                row[
                    "expected_keywords_json"
                ]
            )
        ],
        "notes": row["notes"],
        "is_active": bool(
            row["is_active"]
        ),
        "created_at": (
            row["created_at"]
        ),
        "updated_at": (
            row["updated_at"]
        ),
    }


def get_eval_case(
    case_id: int,
) -> dict[str, Any] | None:
    """读取一条评估题。"""

    init_rag_eval_tables()

    with closing(
        get_connection()
    ) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM rag_eval_cases
            WHERE id = ?;
            """,
            (case_id,),
        ).fetchone()

    if row is None:
        return None

    return _eval_case_from_row(
        row
    )


def list_eval_cases(
    active_only: bool = False,
) -> list[dict[str, Any]]:
    """列出RAG评估题。"""

    init_rag_eval_tables()

    sql = """
        SELECT *
        FROM rag_eval_cases
    """

    parameters: tuple[Any, ...] = ()

    if active_only:
        sql += """
            WHERE is_active = 1
        """

    sql += """
        ORDER BY id ASC;
    """

    with closing(
        get_connection()
    ) as connection:
        rows = connection.execute(
            sql,
            parameters,
        ).fetchall()

    return [
        _eval_case_from_row(row)
        for row in rows
    ]


def save_eval_result(
    *,
    case_id: int,
    run_id: int,
    retrieval_hit: bool | None,
    retrieval_recall: float | None,
    reciprocal_rank: float | None,
    citation_validity: bool | None,
    citation_precision: float | None,
    citation_recall: float | None,
    keyword_coverage: float | None,
) -> int:
    """保存自动计算的RAG评估指标。"""

    init_rag_eval_tables()

    with closing(
        get_connection()
    ) as connection:
        connection.execute(
            """
            INSERT INTO rag_eval_results (
                case_id,
                run_id,
                retrieval_hit,
                retrieval_recall,
                reciprocal_rank,
                citation_validity,
                citation_precision,
                citation_recall,
                keyword_coverage
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(case_id, run_id)
            DO UPDATE SET
                retrieval_hit =
                    excluded.retrieval_hit,
                retrieval_recall =
                    excluded.retrieval_recall,
                reciprocal_rank =
                    excluded.reciprocal_rank,
                citation_validity =
                    excluded.citation_validity,
                citation_precision =
                    excluded.citation_precision,
                citation_recall =
                    excluded.citation_recall,
                keyword_coverage =
                    excluded.keyword_coverage,
                updated_at =
                    CURRENT_TIMESTAMP;
            """,
            (
                case_id,
                run_id,
                (
                    int(retrieval_hit)
                    if retrieval_hit
                    is not None
                    else None
                ),
                retrieval_recall,
                reciprocal_rank,
                (
                    int(citation_validity)
                    if citation_validity
                    is not None
                    else None
                ),
                citation_precision,
                citation_recall,
                keyword_coverage,
            ),
        )

        row = connection.execute(
            """
            SELECT id
            FROM rag_eval_results
            WHERE
                case_id = ?
                AND run_id = ?;
            """,
            (
                case_id,
                run_id,
            ),
        ).fetchone()

        connection.commit()

    if row is None:
        raise RuntimeError(
            "保存评估结果失败。"
        )

    return int(row["id"])


def update_human_review(
    *,
    result_id: int,
    faithfulness: int,
    completeness: int,
    notes: str | None,
) -> None:
    """保存人工忠实度与完整度评分。"""

    if faithfulness < 0 or faithfulness > 4:
        raise ValueError(
            "忠实度评分必须在0到4之间。"
        )

    if completeness < 0 or completeness > 4:
        raise ValueError(
            "完整度评分必须在0到4之间。"
        )

    init_rag_eval_tables()

    with closing(
        get_connection()
    ) as connection:
        cursor = connection.execute(
            """
            UPDATE rag_eval_results
            SET
                human_faithfulness = ?,
                human_completeness = ?,
                human_notes = ?,
                updated_at =
                    CURRENT_TIMESTAMP
            WHERE id = ?;
            """,
            (
                faithfulness,
                completeness,
                notes,
                result_id,
            ),
        )

        if cursor.rowcount != 1:
            raise ValueError(
                "没有找到对应评估结果。"
            )

        connection.commit()


def list_unreviewed_results(
    limit: int = 20,
) -> list[dict[str, Any]]:
    """列出尚未完成人工评分的结果。"""

    init_rag_eval_tables()

    with closing(
        get_connection()
    ) as connection:
        rows = connection.execute(
            """
            SELECT
                er.id,
                er.case_id,
                er.run_id,
                ec.name,
                ec.question,
                rr.answer_text,
                rr.created_at
            FROM rag_eval_results AS er
            JOIN rag_eval_cases AS ec
                ON ec.id = er.case_id
            JOIN rag_runs AS rr
                ON rr.id = er.run_id
            WHERE
                er.human_faithfulness
                    IS NULL
                OR er.human_completeness
                    IS NULL
            ORDER BY er.id ASC
            LIMIT ?;
            """,
            (limit,),
        ).fetchall()

    return [
        {
            "result_id": row["id"],
            "case_id": row["case_id"],
            "run_id": row["run_id"],
            "case_name": row["name"],
            "question": row["question"],
            "answer_text": (
                row["answer_text"]
            ),
            "created_at": (
                row["created_at"]
            ),
        }
        for row in rows
    ]


def get_eval_result_bundle(
    result_id: int,
) -> dict[str, Any] | None:
    """读取人工评审所需的完整信息。"""

    init_rag_eval_tables()

    with closing(
        get_connection()
    ) as connection:
        row = connection.execute(
            """
            SELECT
                er.*,
                ec.name AS case_name,
                ec.question,
                ec.expected_keywords_json,
                rr.answer_text,
                rr.latency_ms,
                rr.answer_model,
                rr.citation_validation_passed
            FROM rag_eval_results AS er
            JOIN rag_eval_cases AS ec
                ON ec.id = er.case_id
            JOIN rag_runs AS rr
                ON rr.id = er.run_id
            WHERE er.id = ?;
            """,
            (result_id,),
        ).fetchone()

    if row is None:
        return None

    sources = list_rag_run_sources(
        int(row["run_id"])
    )

    return {
        "result_id": row["id"],
        "case_id": row["case_id"],
        "run_id": row["run_id"],
        "case_name": row["case_name"],
        "question": row["question"],
        "answer_text": (
            row["answer_text"]
        ),
        "answer_model": (
            row["answer_model"]
        ),
        "latency_ms": (
            row["latency_ms"]
        ),
        "expected_keywords": [
            str(value)
            for value in _load_json_list(
                row[
                    "expected_keywords_json"
                ]
            )
        ],
        "retrieval_hit": (
            bool(row["retrieval_hit"])
            if row["retrieval_hit"]
            is not None
            else None
        ),
        "retrieval_recall": (
            row["retrieval_recall"]
        ),
        "reciprocal_rank": (
            row["reciprocal_rank"]
        ),
        "citation_validity": (
            bool(
                row["citation_validity"]
            )
            if row["citation_validity"]
            is not None
            else None
        ),
        "citation_precision": (
            row["citation_precision"]
        ),
        "citation_recall": (
            row["citation_recall"]
        ),
        "keyword_coverage": (
            row["keyword_coverage"]
        ),
        "human_faithfulness": (
            row["human_faithfulness"]
        ),
        "human_completeness": (
            row["human_completeness"]
        ),
        "human_notes": (
            row["human_notes"]
        ),
        "sources": sources,
    }


def get_eval_summary() -> dict[str, Any]:
    """汇总当前评估集的核心指标。"""

    init_rag_eval_tables()

    with closing(
        get_connection()
    ) as connection:
        row = connection.execute(
            """
            SELECT
                COUNT(*) AS result_count,

                AVG(retrieval_hit)
                    AS retrieval_hit_rate,

                AVG(retrieval_recall)
                    AS average_retrieval_recall,

                AVG(reciprocal_rank)
                    AS mean_reciprocal_rank,

                AVG(citation_validity)
                    AS citation_validity_rate,

                AVG(citation_precision)
                    AS average_citation_precision,

                AVG(citation_recall)
                    AS average_citation_recall,

                AVG(keyword_coverage)
                    AS average_keyword_coverage,

                AVG(human_faithfulness)
                    AS average_faithfulness,

                AVG(human_completeness)
                    AS average_completeness,

                COUNT(human_faithfulness)
                    AS reviewed_count,

                AVG(rr.latency_ms)
                    AS average_latency_ms,

                SUM(
                    CASE
                        WHEN rr.success = 1
                        THEN 1
                        ELSE 0
                    END
                ) AS successful_run_count
            FROM rag_eval_results AS er
            JOIN rag_runs AS rr
                ON rr.id = er.run_id;
            """
        ).fetchone()

    def rounded(
        value: Any,
        digits: int = 4,
    ) -> float | None:
        if value is None:
            return None

        return round(
            float(value),
            digits,
        )

    return {
        "result_count": int(
            row["result_count"]
        ),
        "successful_run_count": int(
            row["successful_run_count"]
            or 0
        ),
        "reviewed_count": int(
            row["reviewed_count"]
        ),
        "retrieval_hit_rate": rounded(
            row["retrieval_hit_rate"]
        ),
        "average_retrieval_recall": (
            rounded(
                row[
                    "average_retrieval_recall"
                ]
            )
        ),
        "mean_reciprocal_rank": rounded(
            row[
                "mean_reciprocal_rank"
            ]
        ),
        "citation_validity_rate": (
            rounded(
                row[
                    "citation_validity_rate"
                ]
            )
        ),
        "average_citation_precision": (
            rounded(
                row[
                    "average_citation_precision"
                ]
            )
        ),
        "average_citation_recall": (
            rounded(
                row[
                    "average_citation_recall"
                ]
            )
        ),
        "average_keyword_coverage": (
            rounded(
                row[
                    "average_keyword_coverage"
                ]
            )
        ),
        "average_faithfulness": (
            rounded(
                row[
                    "average_faithfulness"
                ]
            )
        ),
        "average_completeness": (
            rounded(
                row[
                    "average_completeness"
                ]
            )
        ),
        "average_latency_ms": rounded(
            row["average_latency_ms"],
            digits=2,
        ),
    }