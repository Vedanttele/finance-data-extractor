"""Streamlit UI for the Finance Data Extractor.  Run:  streamlit run main.py"""

import json
import re
import sys

import pandas as pd
import requests
import streamlit as st
import trafilatura
from streamlit import runtime

# Started with plain `python main.py` (e.g. VS Code's Run button)? Relaunch via Streamlit.
if __name__ == "__main__" and not runtime.exists():
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", __file__]
    sys.exit(stcli.main())

from extractor import MODEL, extract  # extractor loads .env itself (GROQ_API_KEY)

MAX_CHARS = 100_000
URL_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
SAMPLE = (
    "Apple reported fiscal third-quarter revenue of $94.93 billion, ahead of the $94.36 billion "
    "analysts had expected. Earnings per share were $1.64 versus an estimate of $1.60. iPhone "
    "revenue came in at $46.22 billion against expectations of $45.96 billion, while services "
    "revenue reached $24.97 billion, slightly below the $25.01 billion forecast. Gross margin was "
    "46.3%. The company guided for revenue growth in the low to mid single digits for Q4."
)

st.set_page_config(page_title="Finance Data Extractor", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1200px;}
      .hero {padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;
             background: linear-gradient(135deg, #064E3B 0%, #0F766E 50%, #1E3A8A 100%);}
      .hero h1 {color: #fff; margin: 0; font-size: 2.2rem;}
      .hero p {color: #D1FAE5; margin: .4rem 0 0; font-size: 1.05rem;}
      .section {font-size: 1.15rem; font-weight: 700; margin: 1.2rem 0 .5rem;}
      div[data-testid="stMetric"] {background: #131C2E; border-radius: 12px;}
    </style>
    <div class="hero">
      <h1>📊 Finance Data Extractor</h1>
      <p>Turn earnings articles, reports and news into a clean table of key figures and a summary in seconds.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. Paste an **article / paragraph** or a **web page link**\n"
        "2. Click **Extract**\n"
        "3. Get a **summary**, a **data table** and a **CSV** download"
    )
    st.divider()
    st.markdown("**Status legend**")
    st.markdown("✅ Beat: actual above estimate  \n❌ Miss: actual below estimate  \n➖ In line")
    st.divider()
    st.caption(
        "💡 Some sites (e.g. oecd.org) block automated downloads with *403 Forbidden*. "
        "In that case, copy the article text and paste it instead."
    )
    st.caption(f"Model: `{MODEL}` via Groq")


# ---------- Input handling ----------
def is_url(text: str) -> bool:
    return bool(URL_RE.match(text.strip()))


def fetch_url_text(url: str) -> str:
    """Download a web page and return only its main readable text (no menus/ads)."""
    html = trafilatura.fetch_url(url)
    if not html:  # some sites block trafilatura's fetcher; retry with a browser UA
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        resp.raise_for_status()
        html = resp.text
    text = trafilatura.extract(html, include_tables=True, favor_recall=True)
    if not text:
        raise ValueError("Could not extract readable text from that page.")
    return text


@st.cache_data(show_spinner=False, ttl=3600)
def run_pipeline(user_input: str) -> tuple[str, dict]:
    """Cached: the same input won't call the LLM (or cost tokens) twice within an hour."""
    user_input = user_input.strip()
    if not user_input:
        raise ValueError("Please enter some text or a URL.")
    text = fetch_url_text(user_input) if is_url(user_input) else user_input
    if len(text) > MAX_CHARS:
        raise ValueError(f"Content is too long ({len(text):,} chars). Max is {MAX_CHARS:,}.")

    result = extract(text)
    if isinstance(result, str):  # extract() may return the raw LLM JSON string
        result = json.loads(result.strip().removeprefix("```json").strip("`"))
    if not isinstance(result, dict):
        raise ValueError("extract() must return a dict (or a JSON object string).")
    return text, result


# ---------- Turn extract()'s dict into a table ----------
def to_number(value) -> float | None:
    match = NUM_RE.search(str(value).replace(",", ""))
    return float(match.group()) if match else None


def status(actual, estimate) -> str:
    a, e = to_number(actual), to_number(estimate)
    if a is None or e is None:
        return "—"
    return "✅ Beat" if a > e else "❌ Miss" if a < e else "➖ In line"


def pretty(name: str) -> str:
    acronyms = {"eps": "EPS", "ebitda": "EBITDA", "gdp": "GDP", "yoy": "YoY", "qoq": "QoQ",
                "cpi": "CPI", "roe": "ROE", "roi": "ROI", "fcf": "FCF", "iphone": "iPhone"}
    return " ".join(acronyms.get(w.lower(), w.capitalize()) for w in name.split("_"))


def build_table(data: dict) -> pd.DataFrame:
    """Flatten nested keys; pair `<name>_actual` with `<name>_estimate` into one row."""
    flat = pd.json_normalize(data, sep="_").iloc[0].to_dict() if data else {}
    rows: dict[str, dict] = {}
    for key, value in flat.items():
        name, _, kind = key.rpartition("_")
        if name and kind.lower() in ("actual", "estimate", "estimated", "expected"):
            col = "Actual" if kind.lower() == "actual" else "Estimate"
        else:
            name, col = key, "Value"
        rows.setdefault(pretty(name), {})[col] = value

    df = pd.DataFrame.from_dict(rows, orient="index").rename_axis("Metric").reset_index()
    if {"Actual", "Estimate"} <= set(df.columns):
        df["Status"] = [status(a, e) for a, e in zip(df["Actual"], df["Estimate"])]
    return df.fillna("—").astype(str)


def color_status(value: str) -> str:
    colors = {"Beat": "#10B981", "Miss": "#EF4444", "In line": "#F59E0B"}
    return next((f"color: {c}; font-weight: 600" for k, c in colors.items() if k in value), "")


# ---------- Input UI ----------
st.text_area(
    "Paste text, a paragraph, or a URL",
    key="user_input",
    height=180,
    placeholder="e.g. https://www.example.com/apple-q3-earnings  — or paste the article text",
)
text_in = st.session_state.user_input
if text_in.strip():
    kind = "🔗 Link detected: the page will be downloaded" if is_url(text_in) else (
        f"📝 {len(text_in):,} / {MAX_CHARS:,} characters")
    st.caption(kind)

c1, c2, c3 = st.columns([3, 1, 1])
extract_clicked = c1.button("🔍 Extract", type="primary", width="stretch")
c2.button("✨ Try a sample", width="stretch",
          on_click=lambda: st.session_state.update(user_input=SAMPLE))
c3.button("🧹 Clear", width="stretch",
          on_click=lambda: [st.session_state.update(user_input=""), st.session_state.pop("result", None)])

if extract_clicked:
    label = "Fetching page and extracting…" if is_url(text_in) else "Extracting financial data…"
    try:
        with st.spinner(label):
            st.session_state.result = run_pipeline(text_in)
    except json.JSONDecodeError:
        st.session_state.pop("result", None)
        st.error("The model's reply was not valid JSON. Please try again.")
    except Exception as e:  # input errors, URL fetch errors, Groq API errors
        st.session_state.pop("result", None)
        st.error(f"{type(e).__name__}: {e}")

# ---------- Results (kept in session_state so they survive reruns, e.g. CSV download) ----------
if "result" in st.session_state:
    source_text, result = st.session_state.result
    data = dict(result)
    summary = data.pop("summary", None)
    df = build_table(data) if data else pd.DataFrame()
    statuses = df["Status"].tolist() if "Status" in df else []

    st.divider()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("📌 Data points", len(df), border=True)
    k2.metric("✅ Beats", sum("Beat" in s for s in statuses), border=True)
    k3.metric("❌ Misses", sum("Miss" in s for s in statuses), border=True)
    k4.metric("➖ In line", sum("In line" in s for s in statuses), border=True)

    st.markdown('<div class="section">📝 Summary</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.write(summary or "No summary was returned for this content.")

    st.markdown('<div class="section">📋 Extracted Financial Data</div>', unsafe_allow_html=True)
    if not df.empty:
        styled = df.style.map(color_status, subset=["Status"]) if "Status" in df else df
        st.dataframe(styled, width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Download CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="financial_data.csv",
            mime="text/csv",
            on_click="ignore",
        )
    else:
        st.info("No financial figures found in this content.")

    with st.expander("📄 View source text"):
        st.text(source_text[:20_000])
