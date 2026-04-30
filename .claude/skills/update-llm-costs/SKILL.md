---
name: update-llm-costs
description: Use when refreshing the LLM Costs Google Sheet — paid-API token prices, GPU/instance hourly or monthly prices, or open-source model VRAM/parameter data — by researching current values on official provider pages.
---

# Update LLM Costs

## Overview

Refresh stale rows in the LLM Costs Google Sheet by web-researching current pricing from official sources, presenting a per-cell diff, then writing approved edits back via `gspread`. **Every proposed change must cite an official source URL.** Pricing trackers, blog posts, and guesses are rejected.

The Streamlit app reads the same Sheet via "Publish to web → XLSX" with a 5-minute cache, so approved edits go live within ~5 min.

The Sheet ID lives in the `LLM_COSTS_SHEET_ID` environment variable (see the project's `.env.example`). If unset, stop and instruct the user to set it before continuing — never hardcode.

## When to Use

- User says "the LLM costs are stale" / "refresh the LLM cost sheet" / "update model X's pricing"
- A scheduled freshness check (monthly/quarterly)
- A new model or GPU instance was released and needs adding

**Do NOT use for:** schema changes, adding/removing tabs, reformatting. Those are manual edits in the browser.

## Tabs and Sources

| Tab | Columns to refresh | Authoritative source |
|-----|--------------------|----------------------|
| `Paid APIs - public pricing` | `Input Cost ($/1M tokens)`, `Output Cost ($/1M tokens)` | Provider pricing pages: `anthropic.com/pricing`, `openai.com/api/pricing`, `ai.google.dev/pricing`, `deepseek.com/api-docs/pricing`, `mistral.ai/pricing`, etc. |
| `OpenSource-LLMs` | `Model VRAM in FP8`, `Model VRAM in FP16`, `Number layers`, `Hidden dimension` | HuggingFace model card → `config.json` (`num_hidden_layers`, `hidden_size`, `num_parameters`). VRAM ≈ params × 1 byte (FP8) or 2 bytes (FP16) plus ~10% overhead. |
| `GPU pricing comparison` | `On-Demand Price/hr ($)`, `Spot Price/hr ($)`, subscription columns | Cloud pricing pages: `aws.amazon.com/ec2/pricing/on-demand`, `cloud.google.com/compute/all-pricing`, `azure.microsoft.com/en-us/pricing/details/virtual-machines`, `runpod.io/pricing`, `lambdalabs.com/service/gpu-cloud` |
| `Performance comparison` | `LMArena Score`, `Category` | `lmarena.ai` (Chatbot Arena leaderboard) |

## Workflow

### 1. Verify auth

The caller must have run:

```bash
gcloud auth application-default login --scopes=https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/spreadsheets,https://www.googleapis.com/auth/drive.file
```

If `gspread.authorize(...)` raises a credentials error, stop and instruct the user to run that command.

### 2. Read the Sheet

```python
import os
import gspread
from google.auth import default

sheet_id = os.environ["LLM_COSTS_SHEET_ID"]  # raises KeyError if unset

credentials, _ = default(scopes=[
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive.file",
])
gc = gspread.authorize(credentials)
spreadsheet = gc.open_by_key(sheet_id)
worksheet = spreadsheet.worksheet("Paid APIs - public pricing")
rows = worksheet.get_all_records()
```

### 3. Scope

**Default scope: full refresh of every tab** (`Paid APIs - public pricing`, `OpenSource-LLMs`, `GPU pricing comparison`, `Performance comparison`) plus any new rows the user explicitly asked to add.

Narrow only when the user says so ("just refresh paid APIs", "only the Anthropic rows", "skip GPU"). When narrowing, name what's being skipped so the omission is explicit.

### 4. Research per row

For each row in scope:

1. Build the source URL using the table above (model name → vendor pricing page).
2. **Use Playwright MCP, not WebFetch, for pricing pages.** Almost every vendor pricing page (OpenAI, xAI, Cohere, Mistral, AWS, GCP, Azure) is JS-rendered — `WebFetch` returns an empty shell. `mcp__plugin_playwright_playwright__browser_navigate` + `browser_evaluate` to scrape the rendered DOM is the right tool. WebFetch is fine for static pages (HuggingFace `raw/main/config.json`, `arena.ai/leaderboard/text` if it renders).
3. Extract the price/value as displayed *today*.
4. If the page hides the value behind "Contact sales" / login / dashboard, record `TBD-CONTACT-SALES` and continue — never invent.
5. **Cross-reference once.** If the vendor's own page is unreachable (e.g. login-walled), accept a third-party source ONLY when ≥2 independent third-parties agree, and flag the row with `(unverified-via-vendor)` in the diff so the human knows to double-check.

### 5. Present diff per tab, await human approval

Group changes by tab. For each tab, show every row that changed (skip unchanged ones), each with its source URL. Then ask the user which rows — if any — to **exclude** before applying.

```
=== Paid APIs - public pricing ===
row 14: GPT-5
  Input  Cost ($/1M tokens):  10  → 8.75   (https://openai.com/api/pricing)
  Output Cost ($/1M tokens):  30  → 26     (same)
row 17: + Grok 4 (NEW)
  Input  Cost ($/1M tokens):  —   → 3.00   (https://docs.x.ai/developers/models/grok-4)
  Output Cost ($/1M tokens):  —   → 15.00  (same)

Apply all of the above except: [comma-separated row numbers, or "none" to apply all, or "abort"]
```

One prompt per tab is enough. The user names the rows to skip; everything else gets applied in a single `batch_update`.

### 6. Apply approved edits

```python
worksheet.update_cell(row_index_one_based, col_index_one_based, new_value)
```

For multiple cells in one row, use `worksheet.batch_update([...])` to keep the row atomic.

### 7. Stamp the per-row `Verified` column

Every tab must have a `Verified` column (last column). For each row whose value you read or wrote in this session, set `Verified` to today's date:

```python
from datetime import date
today = date.today().strftime("%d-%m-%Y")
worksheet.update_cell(row, verified_col, today)
```

A blank `Verified` cell tells the next maintainer "this row was not checked in the last refresh" — which is exactly what we want for partial refreshes (e.g., paid APIs touched but GPU pricing skipped). **Do not** stamp `Verified` on rows you didn't actually look at.

The spreadsheet title stays plain (`LLM Costs`) — per-row dates are the authoritative freshness signal, since different tabs get refreshed on different cycles.

## Hard Rules

- **No citation, no edit.** Every diff line must include the official URL it came from, and that URL must be **written to the row's `Link`/`Source` column** in the Sheet (not just shown in the diff). If a tab has no source column, add one (header in row 1).
- **Official sources only.** Anthropic/OpenAI/Google/etc.'s own pricing pages, HuggingFace model cards, cloud-provider pricing pages, lmarena.ai. Reject artificialanalysis.ai, third-party benchmarks, blog posts, Twitter.
- **One tab, one approval.** Show all diffs for a tab, accept an exclude-list, apply the rest atomically. Don't apply silently — but don't ask per row either.
- **Preserve hyperlinks.** When updating a model name in `Performance comparison`, the cell may have a `Cell.hyperlink` pointing to a HuggingFace page — preserve it. If you can't via gspread, use the optional `Model URL` column (the app falls back to it).
- **Don't widen scope.** Stay inside the tab/rows the user asked for.

## Common Mistakes

| Mistake | Fix |
|---------|-----|
| Citing artificialanalysis.ai or a benchmark site | Reject. Only the vendor's own pricing page counts. |
| Using the published CSV/XLSX URL to write | That's read-only. Use `gspread` with auth for writes. |
| Applying writes without showing the per-tab diff first | Always show diff + accept exclude-list before any write. |
| Inventing a price when the page says "Contact sales" | Write `TBD-CONTACT-SALES` and move on. |
| Refreshing a row the user didn't ask for | Stay in scope. |
| Forgetting to invalidate the Streamlit cache | Not needed — the app's cache TTL is 5 min, edits go live automatically. |
