"""Data loading utilities shared across pages.

The workbook is fetched at runtime from a team-maintained Google Sheet exposed
via "Publish to web → Entire Document → XLSX". Published changes propagate to
readers within ~5 minutes (Google's publish-cache TTL), which the Streamlit
``@st.cache_data`` TTL matches so the app never holds older data than Google
itself serves.

The publish URL is read from the ``LLM_COSTS_SHEET_PUBLISH_URL`` environment
variable (set via ``.env`` locally or Streamlit Cloud secrets in production).
"""

import io
import os
from urllib.request import urlopen

import openpyxl
import pandas as pd
import streamlit as st

SHEET_PUBLISH_URL_ENV_VAR = "LLM_COSTS_SHEET_PUBLISH_URL"

# Tab whose cell hyperlinks should be exposed to the UI as clickable model links.
HYPERLINK_SHEET_NAME = "Performance comparison"

# Optional column convention: if a sheet has this column, its value is used as
# the model's URL when no cell-level hyperlink is present (CSV-style edits).
MODEL_URL_COLUMN = "Model URL"
MODEL_NAME_COLUMN = "Model"

_CACHE_TTL_SECONDS = 300


def _publish_url() -> str:
    # Streamlit Cloud injects deployment secrets via st.secrets (TOML format);
    # local dev populates os.environ via python-dotenv from .env. Check both.
    try:
        secret = st.secrets.get(SHEET_PUBLISH_URL_ENV_VAR)
    except (FileNotFoundError, AttributeError):
        secret = None
    url = secret or os.environ.get(SHEET_PUBLISH_URL_ENV_VAR)
    if not url:
        raise RuntimeError(
            f"{SHEET_PUBLISH_URL_ENV_VAR} is not set. Point it at the Google "
            "Sheet's 'Publish to web → XLSX' URL — locally via .env, "
            "on Streamlit Cloud via 'Manage app → Settings → Secrets'."
        )
    return url


@st.cache_data(ttl=_CACHE_TTL_SECONDS)
def _fetch_workbook_bytes() -> bytes:
    with urlopen(_publish_url()) as response:
        return response.read()


@st.cache_data(ttl=_CACHE_TTL_SECONDS)
def load_spreadsheet() -> dict[str, pd.DataFrame]:
    """Load every tab of the published Google Sheet as DataFrames."""
    return pd.read_excel(
        io.BytesIO(_fetch_workbook_bytes()),
        sheet_name=None,
        engine="openpyxl",
    )


@st.cache_data(ttl=_CACHE_TTL_SECONDS)
def extract_hyperlinks(
    sheet_name: str = HYPERLINK_SHEET_NAME,
) -> dict[str, dict[str, str]]:
    """Return ``{"headers": {text: url}, "data": {text: url}}`` for one tab.

    Two sources feed ``data`` (cell-level hyperlinks win on collision):
    1. XLSX cell hyperlinks (preserved by Google's publish-to-web XLSX export).
    2. Optional ``Model URL`` column paired with the ``Model`` column — useful
       when an editor pastes a plain URL instead of using Sheets' Insert Link.
    """
    workbook = openpyxl.load_workbook(
        io.BytesIO(_fetch_workbook_bytes()),
        data_only=True,
    )
    if sheet_name not in workbook.sheetnames:
        return {"headers": {}, "data": {}}

    sheet = workbook[sheet_name]
    rows = list(sheet.iter_rows())
    if not rows:
        return {"headers": {}, "data": {}}

    header_links: dict[str, str] = {}
    headers: list[str] = []
    for cell in rows[0]:
        header_text = "" if cell.value is None else str(cell.value)
        headers.append(header_text)
        if cell.hyperlink and cell.hyperlink.target and header_text:
            header_links[header_text] = cell.hyperlink.target

    model_col = headers.index(MODEL_NAME_COLUMN) if MODEL_NAME_COLUMN in headers else None
    url_col = headers.index(MODEL_URL_COLUMN) if MODEL_URL_COLUMN in headers else None

    data_links: dict[str, str] = {}
    for row in rows[1:]:
        for cell in row:
            if cell.value is None or not cell.hyperlink or not cell.hyperlink.target:
                continue
            data_links[str(cell.value)] = cell.hyperlink.target

        if model_col is None or url_col is None:
            continue
        model_value = row[model_col].value
        url_value = row[url_col].value
        if model_value is None or url_value is None:
            continue
        data_links.setdefault(str(model_value), str(url_value))

    return {"headers": header_links, "data": data_links}


def prepare_pricing_dataframe(
    df: pd.DataFrame,
    numeric_columns: list[str],
) -> pd.DataFrame:
    """Convert pricing columns to numeric, coercing invalid values to NaN."""
    df = df.copy()
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df
