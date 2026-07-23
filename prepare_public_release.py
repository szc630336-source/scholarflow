from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

SKIP_DIRS = {
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", ".idea", ".vscode",
    "models", "model_cache", "logs", "build", "dist",
    "scholarflow_public_release",
}
SKIP_PREFIXES = {
    "data/pdfs", "data/streamlit_uploads", "data/reports", "data/exports",
}
SKIP_NAMES = {".env", "secrets.toml", "Thumbs.db", "desktop.ini"}
SKIP_SUFFIXES = {
    ".db", ".db-shm", ".db-wal", ".sqlite", ".sqlite3",
    ".pyc", ".pyo", ".log", ".bak", ".zip", ".pem", ".key",
}
COPY_SUFFIXES = {
    ".py", ".md", ".txt", ".toml", ".json", ".yaml", ".yml",
    ".ini", ".cfg", ".css", ".html", ".csv",
}
ALWAYS_COPY = {"Dockerfile", ".dockerignore", "requirements.txt", "packages.txt"}

SECRET_PATTERNS = [
    ("private-key marker", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", re.I)),
    ("likely credential assignment", re.compile(r"(?i)\b(?:api[_-]?key|secret|token|password)\b\s*[:=]\s*[\"'][^\"']{12,}[\"']")),
    ("OpenAI-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
]


def normalized(path: Path) -> str:
    return path.as_posix().lstrip("./")


def should_skip(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    if any(part in SKIP_DIRS for part in rel.parts[:-1]):
        return True
    rel_text = normalized(rel)
    if any(rel_text == prefix or rel_text.startswith(prefix + "/") for prefix in SKIP_PREFIXES):
        return True
    if path.name in SKIP_NAMES:
        return True
    lower_name = path.name.lower()
    if "backup" in lower_name or lower_name.endswith("~"):
        return True
    if any(lower_name.endswith(suffix) for suffix in SKIP_SUFFIXES):
        return True
    if path.name in ALWAYS_COPY:
        return False
    return path.suffix.lower() not in COPY_SUFFIXES


def scan(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []
    return [label for label, pattern in SECRET_PATTERNS if pattern.search(text)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a sanitized ScholarFlow public-release directory.")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output", default="scholarflow_public_release")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    output = Path(args.output)
    if not output.is_absolute():
        output = (root / output).resolve()

    if output.exists():
        if not args.force:
            raise FileExistsError(f"Output exists: {output}. Use --force to rebuild it.")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    copied: list[str] = []
    findings: list[tuple[str, list[str]]] = []

    for source in root.rglob("*"):
        if not source.is_file() or output in source.parents:
            continue
        if should_skip(source, root):
            continue
        rel = source.relative_to(root)
        destination = output / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        rel_text = normalized(rel)
        copied.append(rel_text)
        labels = scan(destination)
        if labels:
            findings.append((rel_text, labels))

    mappings = [
        (root / "PUBLIC_README.md", output / "README.md"),
        (root / "PUBLIC_GITIGNORE.txt", output / ".gitignore"),
        (root / "STREAMLIT_SECRETS_EXAMPLE.toml", output / ".streamlit" / "secrets.toml.example"),
    ]
    for source, destination in mappings:
        if source.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)

    report = [
        "# ScholarFlow public-release scan",
        "",
        f"- Source: `{root}`",
        f"- Output: `{output}`",
        f"- Copied files: {len(copied)}",
        f"- Suspected secret findings: {len(findings)}",
        "",
    ]
    if findings:
        report += ["**BLOCKED: review suspected secrets before publishing.**", ""]
        for file_name, labels in findings:
            report.append(f"- `{file_name}`: {', '.join(labels)}")
    else:
        report += [
            "No suspected secrets were found by the basic scan.",
            "",
            "This is not a guarantee. Review `git status` manually before pushing.",
        ]
    (output / "PUBLIC_RELEASE_SCAN.md").write_text("\n".join(report), encoding="utf-8")

    print(f"Public release directory: {output}")
    print(f"Copied files: {len(copied)}")
    print(f"Suspected secret findings: {len(findings)}")
    print(f"Report: {output / 'PUBLIC_RELEASE_SCAN.md'}")
    if findings:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
