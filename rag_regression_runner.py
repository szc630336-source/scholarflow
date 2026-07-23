from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any


RATE_METRICS = [
    "success_rate",
    "retrieval_hit_rate",
    "avg_retrieval_recall",
    "mrr",
    "citation_validity_rate",
    "avg_citation_precision",
    "avg_citation_recall",
    "avg_keyword_coverage",
]


def table_columns(
    connection: sqlite3.Connection,
    table_name: str,
) -> set[str]:
    return {
        str(row[1])
        for row in connection.execute(
            f'PRAGMA table_info("{table_name}");'
        ).fetchall()
    }


def max_result_id(
    connection: sqlite3.Connection,
) -> int:
    row = connection.execute(
        """
        SELECT COALESCE(MAX(id), 0)
        FROM rag_eval_results;
        """
    ).fetchone()
    return int(row[0] or 0)


def read_metrics(
    connection: sqlite3.Connection,
    *,
    minimum_result_id: int | None,
) -> dict[str, Any]:
    eval_columns = table_columns(
        connection,
        "rag_eval_results",
    )
    run_columns = table_columns(
        connection,
        "rag_runs",
    )

    where_sql = ""
    parameters: tuple[Any, ...] = ()

    if minimum_result_id is not None:
        where_sql = "WHERE er.id > ?"
        parameters = (
            minimum_result_id,
        )

    metric_map = {
        "retrieval_hit_rate": "retrieval_hit",
        "avg_retrieval_recall": "retrieval_recall",
        "mrr": "reciprocal_rank",
        "citation_validity_rate": "citation_validity",
        "avg_citation_precision": "citation_precision",
        "avg_citation_recall": "citation_recall",
        "avg_keyword_coverage": "keyword_coverage",
        "avg_human_faithfulness": "human_faithfulness",
        "avg_human_completeness": "human_completeness",
    }

    select_parts = [
        "COUNT(*) AS result_count",
    ]

    if "success" in run_columns:
        select_parts.append(
            """
            SUM(
                CASE
                    WHEN rr.success = 1
                    THEN 1
                    ELSE 0
                END
            ) AS success_count
            """
        )
    else:
        select_parts.append(
            "NULL AS success_count"
        )

    for output_name, column_name in metric_map.items():
        if column_name in eval_columns:
            select_parts.append(
                f'AVG(er."{column_name}") '
                f'AS "{output_name}"'
            )
        else:
            select_parts.append(
                f'NULL AS "{output_name}"'
            )

    if "latency_ms" in run_columns:
        select_parts.append(
            "AVG(rr.latency_ms) "
            "AS avg_latency_ms"
        )
    else:
        select_parts.append(
            "NULL AS avg_latency_ms"
        )

    sql = f"""
        SELECT
            {", ".join(select_parts)}
        FROM rag_eval_results AS er
        LEFT JOIN rag_runs AS rr
            ON rr.id = er.run_id
        {where_sql};
    """

    connection.row_factory = sqlite3.Row
    row = connection.execute(
        sql,
        parameters,
    ).fetchone()

    result = {
        key: row[key]
        for key in row.keys()
    }

    result_count = int(
        result.get(
            "result_count"
        )
        or 0
    )
    success_count = int(
        result.get(
            "success_count"
        )
        or 0
    )

    result["result_count"] = (
        result_count
    )
    result["success_count"] = (
        success_count
    )
    result["success_rate"] = (
        success_count / result_count
        if result_count
        else None
    )

    return result


def compare_to_baseline(
    *,
    current: dict[str, Any],
    baseline_document: dict[str, Any],
) -> list[dict[str, Any]]:
    baseline_metrics = baseline_document[
        "metrics"
    ]
    tolerances = baseline_document.get(
        "tolerances",
        {},
    )

    maximum_drop = float(
        tolerances.get(
            "maximum_absolute_drop",
            0.05,
        )
    )
    minimum_success = float(
        tolerances.get(
            "minimum_success_rate",
            0.95,
        )
    )
    maximum_latency_ratio = float(
        tolerances.get(
            "maximum_latency_ratio",
            1.30,
        )
    )

    comparisons: list[
        dict[str, Any]
    ] = []

    for metric_name in RATE_METRICS:
        baseline_value = baseline_metrics.get(
            metric_name
        )
        current_value = current.get(
            metric_name
        )

        if (
            baseline_value is None
            or current_value is None
        ):
            comparisons.append(
                {
                    "metric": metric_name,
                    "status": "not_compared",
                    "baseline": baseline_value,
                    "current": current_value,
                    "detail": "当前或基线指标为空。",
                }
            )
            continue

        allowed_minimum = float(
            baseline_value
        ) - maximum_drop

        if metric_name == "success_rate":
            allowed_minimum = max(
                allowed_minimum,
                minimum_success,
            )

        passed = float(
            current_value
        ) >= allowed_minimum

        comparisons.append(
            {
                "metric": metric_name,
                "status": (
                    "passed"
                    if passed
                    else "regression"
                ),
                "baseline": baseline_value,
                "current": current_value,
                "allowed_minimum": allowed_minimum,
                "difference": (
                    float(current_value)
                    - float(baseline_value)
                ),
            }
        )

    baseline_latency = baseline_metrics.get(
        "avg_latency_ms"
    )
    current_latency = current.get(
        "avg_latency_ms"
    )

    if (
        baseline_latency is None
        or current_latency is None
    ):
        comparisons.append(
            {
                "metric": "avg_latency_ms",
                "status": "not_compared",
                "baseline": baseline_latency,
                "current": current_latency,
                "detail": "当前或基线延迟为空。",
            }
        )
    else:
        allowed_maximum = (
            float(baseline_latency)
            * maximum_latency_ratio
        )
        passed = float(
            current_latency
        ) <= allowed_maximum

        comparisons.append(
            {
                "metric": "avg_latency_ms",
                "status": (
                    "passed"
                    if passed
                    else "regression"
                ),
                "baseline": baseline_latency,
                "current": current_latency,
                "allowed_maximum": allowed_maximum,
                "difference": (
                    float(current_latency)
                    - float(baseline_latency)
                ),
            }
        )

    return comparisons


def format_percentage(
    value: Any,
) -> str:
    if value is None:
        return "None"
    return f"{float(value) * 100:.2f}%"


def build_markdown(
    *,
    mode: str,
    current: dict[str, Any],
    comparisons: list[dict[str, Any]],
    elapsed_seconds: float | None,
) -> str:
    lines = [
        "# ScholarFlow RAG回归测试报告",
        "",
        f"- 模式：{mode}",
        f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- 新增评估结果数：{current.get('result_count')}",
        f"- 成功运行数：{current.get('success_count')}",
    ]

    if elapsed_seconds is not None:
        lines.append(
            f"- 本轮耗时：{elapsed_seconds:.1f}秒"
        )

    lines.extend(
        [
            "",
            "## 当前指标",
            "",
            "| 指标 | 当前值 |",
            "|---|---:|",
            f"| 运行成功率 | {format_percentage(current.get('success_rate'))} |",
            f"| 检索命中率 | {format_percentage(current.get('retrieval_hit_rate'))} |",
            f"| 平均检索召回率 | {format_percentage(current.get('avg_retrieval_recall'))} |",
            f"| MRR | {current.get('mrr')} |",
            f"| 引用格式有效率 | {format_percentage(current.get('citation_validity_rate'))} |",
            f"| 平均引用准确率 | {format_percentage(current.get('avg_citation_precision'))} |",
            f"| 平均引用召回率 | {format_percentage(current.get('avg_citation_recall'))} |",
            f"| 平均关键词覆盖率 | {format_percentage(current.get('avg_keyword_coverage'))} |",
            f"| 平均人工忠实度 | {current.get('avg_human_faithfulness')} |",
            f"| 平均人工完整度 | {current.get('avg_human_completeness')} |",
            f"| 平均端到端延迟 | {current.get('avg_latency_ms')} ms |",
            "",
            "## 与基线比较",
            "",
            "| 指标 | 基线 | 当前 | 允许边界 | 结果 |",
            "|---|---:|---:|---:|---|",
        ]
    )

    for item in comparisons:
        boundary = item.get(
            "allowed_minimum",
            item.get(
                "allowed_maximum",
                "",
            ),
        )
        lines.append(
            f"| {item['metric']} | "
            f"{item.get('baseline')} | "
            f"{item.get('current')} | "
            f"{boundary} | "
            f"{item['status']} |"
        )

    regressions = [
        item
        for item in comparisons
        if item["status"] == "regression"
    ]

    lines.extend(
        [
            "",
            "## 结论",
            "",
            (
                "未检测到超过容忍范围的回归。"
                if not regressions
                else (
                    "检测到回归指标："
                    + "、".join(
                        item["metric"]
                        for item in regressions
                    )
                )
            ),
        ]
    )

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "运行ScholarFlow活动评估集并与阶段8.1基线比较。"
        )
    )
    parser.add_argument(
        "--database",
        default="scholarflow.db",
    )
    parser.add_argument(
        "--baseline",
        default="RAG_BASELINE_V1.json",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="最多运行多少道活动评估题；不填表示全部。",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="不调用大模型，只汇总已有全部评估结果。",
    )
    args = parser.parse_args()

    database_path = Path(
        args.database
    ).resolve()
    baseline_path = Path(
        args.baseline
    ).resolve()

    if not database_path.exists():
        print(
            f"未找到数据库：{database_path}"
        )
        return 1

    if not baseline_path.exists():
        print(
            f"未找到基线文件：{baseline_path}"
        )
        return 1

    baseline_document = json.loads(
        baseline_path.read_text(
            encoding="utf-8"
        )
    )

    before_result_id: int | None = None
    elapsed_seconds: float | None = None
    mode = "summary_only"

    if not args.summary_only:
        mode = "new_regression_run"

        with sqlite3.connect(
            database_path
        ) as connection:
            before_result_id = max_result_id(
                connection
            )

        print(
            "即将运行活动评估集。"
        )
        print(
            "这会调用Embedding和大模型API，"
            "并在数据库中新增评估结果。"
        )

        started_at = time.perf_counter()

        try:
            from rag_evaluation_service import (
                run_active_eval_suite,
            )

            run_active_eval_suite(
                maximum_cases=args.max_cases
            )

        except Exception as error:
            print(
                "评估集运行失败："
            )
            print(
                f"{type(error).__name__}: {error}"
            )
            print(
                traceback.format_exc()
            )
            return 1

        elapsed_seconds = (
            time.perf_counter()
            - started_at
        )

    with sqlite3.connect(
        database_path
    ) as connection:
        current = read_metrics(
            connection,
            minimum_result_id=(
                before_result_id
                if not args.summary_only
                else None
            ),
        )

    if current["result_count"] == 0:
        print(
            "没有找到可以汇总的评估结果。"
        )
        return 1

    comparisons = compare_to_baseline(
        current=current,
        baseline_document=(
            baseline_document
        ),
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )
    report_directory = (
        Path("data")
        / "reports"
        / "stage_8_1"
        / f"rag_regression_{timestamp}"
    )
    report_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_document = {
        "mode": mode,
        "generated_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "elapsed_seconds": elapsed_seconds,
        "current_metrics": current,
        "baseline": baseline_document,
        "comparisons": comparisons,
    }

    json_path = (
        report_directory
        / "rag_regression_report.json"
    )
    markdown_path = (
        report_directory
        / "rag_regression_report.md"
    )

    json_path.write_text(
        json.dumps(
            report_document,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    markdown_path.write_text(
        build_markdown(
            mode=mode,
            current=current,
            comparisons=comparisons,
            elapsed_seconds=elapsed_seconds,
        ),
        encoding="utf-8",
    )

    print("=" * 72)
    print("ScholarFlow RAG回归测试")
    print("=" * 72)
    print(
        f"结果数量：{current['result_count']}"
    )
    print(
        "运行成功率："
        + format_percentage(
            current.get(
                "success_rate"
            )
        )
    )
    print(
        "检索命中率："
        + format_percentage(
            current.get(
                "retrieval_hit_rate"
            )
        )
    )
    print(
        "平均检索召回率："
        + format_percentage(
            current.get(
                "avg_retrieval_recall"
            )
        )
    )
    print(
        f"MRR：{current.get('mrr')}"
    )
    print(
        "引用格式有效率："
        + format_percentage(
            current.get(
                "citation_validity_rate"
            )
        )
    )
    print(
        "平均引用准确率："
        + format_percentage(
            current.get(
                "avg_citation_precision"
            )
        )
    )
    print(
        "平均引用召回率："
        + format_percentage(
            current.get(
                "avg_citation_recall"
            )
        )
    )
    print(
        f"平均延迟："
        f"{current.get('avg_latency_ms')} ms"
    )
    print(
        f"JSON报告：{json_path}"
    )
    print(
        f"Markdown报告：{markdown_path}"
    )

    regressions = [
        item
        for item in comparisons
        if item["status"] == "regression"
    ]

    if regressions:
        print(
            "结论：检测到超过容忍范围的回归："
            + "、".join(
                item["metric"]
                for item in regressions
            )
        )
        return 2

    print(
        "结论：未检测到超过容忍范围的回归。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
