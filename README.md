# LLM Cost Calculator

**Live app:** [llm-cost-comparison.streamlit.app](https://llm-cost-comparison.streamlit.app/)

A Streamlit app that compares the cost of running LLMs across paid APIs (Anthropic, OpenAI, Google, ...) and self-hosted open-source deployments on cloud GPUs.

## Where the data lives

Pricing is stored in a Google Sheet with four tabs: `Paid APIs - public pricing`, `OpenSource-LLMs`, `GPU pricing comparison`, `Performance comparison`. The Sheet is shared with team members for editing and lives in a Shared Drive so it isn't tied to a single person's account.

The app reads the Sheet at runtime via "Publish to web → XLSX"; edits propagate within ~5 minutes.

## Setup

Copy `.env.example` to `.env` and fill in:

- `LLM_COSTS_SHEET_PUBLISH_URL` — the Sheet's "Publish to web → XLSX" URL.
- `LLM_COSTS_SHEET_ID` — the Sheet ID from the edit URL (only needed if you'll run the `update-llm-costs` skill).

**Streamlit Cloud:** add the same key in **Manage app → Settings → Secrets** as TOML:

```toml
LLM_COSTS_SHEET_PUBLISH_URL = "https://docs.google.com/spreadsheets/d/e/<PUBLISH_ID>/pub?output=xlsx"
```

## Updating prices

**Stakeholders (non-engineers):** open the Sheet and edit the cell directly. The app picks up the change within ~5 minutes — no PR, no deploy.

**Maintainers refreshing in bulk:** use the `update-llm-costs` skill in this repo (`.claude/skills/update-llm-costs/`). It web-researches current prices from official provider pages, presents a per-row diff, and writes approved edits back to the Sheet via `gspread`. One-time auth:

```bash
gcloud auth application-default login --scopes=https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/spreadsheets,https://www.googleapis.com/auth/drive.file
```

## Running locally

```bash
poetry install
poetry run streamlit run llm_cost_calculator/main.py
```

## Sheet conventions

- **Hyperlinks on model names** in `Performance comparison` are preserved through the publish-to-web XLSX export (use Sheets' Insert → Link).
- An optional **`Model URL`** column can sit alongside the `Model` column — the app falls back to it when no cell-level hyperlink is present.
