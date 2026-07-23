from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any


REQUIRED_MODULES = [
    "streamlit",
    "pandas",
    "dotenv",
    "pydantic",
    "httpx",
    "openai",
    "fitz",
    "sentence_transformers",
]

REQUIRED_PROJECT_FILES = [
    "streamlit_app.py",
    "streamlit_agent_service.py",
    "llm_client.py",
    "llm_tools.py",
    "rag_service.py",
    "rag_evaluation_service.py",
    "database/connection.py",
]


def _result(name: str, passed: bool, detail: str, severity: str = "error") -> dict[str, Any]:
    return {
        "check": name,
        "passed": bool(passed),
        "severity": severity,
        "detail": detail,
    }


def run_deployment_checks(project_root: str | Path) -> list[dict[str, Any]]:
    root = Path(project_root).resolve()
    results: list[dict[str, Any]] = []

    results.append(
        _result(
            "Python版本",
            sys.version_info >= (3, 10),
            f"当前版本：{platform.python_version()}。部署环境应与本地开发版本保持一致。",
        )
    )

    missing_files = [
        relative
        for relative in REQUIRED_PROJECT_FILES
        if not (root / relative).exists()
    ]
    results.append(
        _result(
            "项目文件",
            not missing_files,
            "全部核心文件存在。" if not missing_files else "缺少：" + ", ".join(missing_files),
        )
    )

    missing_modules = [
        module_name
        for module_name in REQUIRED_MODULES
        if importlib.util.find_spec(module_name) is None
    ]
    results.append(
        _result(
            "Python依赖",
            not missing_modules,
            "核心依赖均可导入。" if not missing_modules else "缺少：" + ", ".join(missing_modules),
        )
    )

    llm_model = str(os.getenv("LLM_MODEL", "")).strip()
    llm_base_url = str(os.getenv("LLM_BASE_URL", "")).strip()
    api_key_present = any(
        str(os.getenv(name, "")).strip()
        for name in (
            "LLM_API_KEY",
            "OPENAI_API_KEY",
            "OPENAI_API_TOKEN",
        )
    )

    results.append(
        _result(
            "大模型配置",
            bool(llm_model and llm_base_url and api_key_present),
            (
                "LLM_MODEL、LLM_BASE_URL和API密钥均已配置。"
                if llm_model and llm_base_url and api_key_present
                else "请在.env或Streamlit Secrets中配置LLM_MODEL、LLM_BASE_URL和API密钥。"
            ),
        )
    )

    database_path = root / "scholarflow.db"
    database_parent_writable = os.access(database_path.parent, os.W_OK)
    results.append(
        _result(
            "数据库目录可写",
            database_parent_writable,
            f"数据库目录：{database_path.parent}",
        )
    )

    try:
        connection = sqlite3.connect(database_path)
        connection.execute("SELECT 1;").fetchone()
        connection.close()
        database_ok = True
        database_detail = f"SQLite可连接：{database_path.name}"
    except sqlite3.Error as error:
        database_ok = False
        database_detail = f"SQLite连接失败：{error}"

    results.append(_result("SQLite连接", database_ok, database_detail))

    data_directories = [
        root / "data",
        root / "data" / "pdfs",
        root / "data" / "streamlit_uploads",
    ]
    failed_directories: list[str] = []

    for directory in data_directories:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            probe = directory / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
        except OSError:
            failed_directories.append(str(directory))

    results.append(
        _result(
            "数据目录可写",
            not failed_directories,
            "PDF和上传目录可写。" if not failed_directories else "不可写：" + ", ".join(failed_directories),
        )
    )

    disk_usage = shutil.disk_usage(root)
    free_gb = disk_usage.free / (1024 ** 3)
    results.append(
        _result(
            "可用磁盘空间",
            free_gb >= 1.0,
            f"当前可用空间约{free_gb:.2f}GB。",
            severity="warning",
        )
    )

    config_exists = (root / ".streamlit" / "config.toml").exists()
    requirements_exists = (root / "requirements.txt").exists()
    secrets_example_exists = (root / ".streamlit" / "secrets.toml.example").exists()

    results.append(
        _result(
            "Streamlit部署文件",
            config_exists and requirements_exists and secrets_example_exists,
            (
                "config.toml、requirements.txt和secrets示例均存在。"
                if config_exists and requirements_exists and secrets_example_exists
                else "部署文件不完整。"
            ),
            severity="warning",
        )
    )

    return results


def summarize_deployment_checks(results: list[dict[str, Any]]) -> dict[str, int | bool]:
    error_failures = sum(
        1
        for item in results
        if not item["passed"] and item["severity"] == "error"
    )
    warning_failures = sum(
        1
        for item in results
        if not item["passed"] and item["severity"] == "warning"
    )
    return {
        "passed": sum(1 for item in results if item["passed"]),
        "failed": len(results) - sum(1 for item in results if item["passed"]),
        "error_failures": error_failures,
        "warning_failures": warning_failures,
        "ready": error_failures == 0,
    }
