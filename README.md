# ScholarFlow

ScholarFlow is an AI-assisted academic research workflow that integrates scholarly paper discovery, metadata verification, PDF ingestion, hybrid retrieval, citation-grounded RAG, tool-using agents, evaluation, audit logs, and a Streamlit interface.

> Online demo: add the Streamlit URL after deploymentSource code: add the GitHub repository URL after publishing

## Core capabilities

* Search papers through OpenAlex and verify metadata through Crossref.
* Store and manage paper metadata in SQLite.
* Upload, parse, section, and chunk academic PDFs.
* Combine SQLite FTS5 keyword retrieval with multilingual semantic retrieval through RRF.
* Answer PDF questions with `[S1]`, `[S2]` citations mapped by Python to real titles, sections, pages, and chunk IDs.
* Route natural-language tasks through a tool-using research agent.
* Persist Agent sessions, messages, tool calls, and user feedback.
* Evaluate RAG with Hit@K, Recall@K, MRR, citation metrics, latency, and human review.
* Configure runtime parameters, clear caches, export logs, and perform deployment checks.

## Architecture

    User
      ↓
    Streamlit UI
      ↓
    Service layer
      ├── OpenAlex + Crossref
      ├── PDF parsing and chunking
      ├── Embedding and hybrid retrieval
      ├── Citation-grounded RAG
      ├── Agent tool loop
      └── Evaluation and export
      ↓
    SQLite repositories

## Initial evaluation baseline

The first baseline used one tutorial PDF and 23 evaluation runs.

| Metric | Result |
| --- | --- |
| Run success rate | 100.00% |
| Retrieval Hit@6 | 90.91% |
| Average Recall@6 | 84.85% |
| MRR | 0.7386 |
| Citation-format validity | 100.00% |
| Average citation precision | 56.82% |
| Average citation recall | 82.58% |
| Average keyword coverage | 46.18% |
| Average end-to-end latency | 12.36 s |

These values are an initial project baseline, not a claim of broad benchmark performance.

## Local setup

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    python .\deployment_check.py
    python -m streamlit run .\streamlit_app.py

Open `http://localhost:8501`.

## Security

Never commit `.env`, `.streamlit/secrets.toml`, API keys, SQLite databases, uploaded PDFs, private conversation logs, model caches, or exported audit reports.

## Current limitations

* The initial evaluation set is small and mainly based on one PDF.
* Local sentence-transformer models can increase cloud startup time and memory use.
* SQLite and uploaded files are not production-grade permanent multi-user storage.
* The public deployment is a portfolio demo, not a production research platform.