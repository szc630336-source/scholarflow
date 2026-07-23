# ScholarFlow Stage 8.2 — GitHub + Streamlit Community Cloud

## 1. Prepare a clean public copy

Stop Streamlit, back up the database, then place these files in `D:\agent项目`:

    prepare_public_release.py
    PUBLIC_README.md
    PUBLIC_GITIGNORE.txt
    STREAMLIT_SECRETS_EXAMPLE.toml

Run:

    python .\prepare_public_release.py

Expected output directory:

    D:\agent项目\scholarflow_public_release

Open:

    scholarflow_public_release\PUBLIC_RELEASE_SCAN.md

Do not publish when the report lists suspected secrets.

## 2. Test the clean copy locally

    cd D:\agent项目\scholarflow_public_release
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r .\requirements.txt
    python .\deployment_check.py
    python -m streamlit run .\streamlit_app.py

The app must start without relying on excluded `.env`, database, PDF, model-cache, or report files.

## 3. Create an empty GitHub repository

Recommended values:

    Repository name: scholarflow
    Visibility: Public
    Add README: No
    Add .gitignore: No
    Choose a license: No for now

## 4. Push the clean copy

Replace `YOUR_GITHUB_USERNAME`:

    cd D:\agent项目\scholarflow_public_release
    
    git init
    git branch -M main
    git add .
    git status
    git commit -m "Initial public release of ScholarFlow"
    git remote add origin https://github.com/YOUR_GITHUB_USERNAME/scholarflow.git
    git push -u origin main

Before committing, `git status` must not show:

    .env
    .streamlit/secrets.toml
    *.db
    data/pdfs
    models
    logs

## 5. Deploy on Streamlit Community Cloud

Create an app with:

    Repository: YOUR_GITHUB_USERNAME/scholarflow
    Branch: main
    Main file path: streamlit_app.py

In Advanced settings → Secrets, paste real values in TOML form. Never commit those values to GitHub.

Example shape:

    LLM_API_KEY = "your-real-key"
    LLM_BASE_URL = "https://your-endpoint/v1"
    LLM_MODEL = "your-model"
    EMBEDDING_PROVIDER = "local"
    EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
    EMBEDDING_BATCH_SIZE = "8"
    EMBEDDING_DEVICE = "cpu"

## 6. Online acceptance test

1. Home page loads.
2. Tables initialize without a pre-existing database.
3. Online search returns one paper.
4. A small text PDF uploads successfully.
5. Chunking and embedding complete.
6. RAG answers one explicit question with `[S1]` citations.
7. Agent calls `list_pdf_documents` for a PDF-list question.
8. Audit and feedback pages load.
9. No secret value appears in the UI or logs.
10. Document that Community Cloud demo data may not be permanent.

## 7. Finish the portfolio release

Add the final URLs to `README.md`:

    Online demo: https://YOUR-SUBDOMAIN.streamlit.app
    Source code: https://github.com/YOUR_GITHUB_USERNAME/scholarflow

Add screenshots under:

    docs/images/home.png
    docs/images/rag-chat.png
    docs/images/agent-workspace.png
    docs/images/evaluation-dashboard.png