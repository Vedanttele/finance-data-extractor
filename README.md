# 📊 Finance Data Extractor

An AI-powered Streamlit app that turns financial articles, earnings reports and news into a
**clean table of key figures** and a **short investor summary** in seconds.

Paste text or a web page link, click **Extract**, and get:

- 📝 **Summary** of the article, written for an investor
- 📋 **Data table** of every key figure (revenue, EPS, margins, guidance, ...)
- ✅ / ❌ **Beat / Miss status** comparing actual results with analyst estimates
- ⬇️ **CSV download** of the extracted data

## How it works

```
Text or URL ──► trafilatura (keeps only the article text from web pages)
            ──► LangChain prompt ──► LLM on Groq (openai/gpt-oss-120b)
            ──► JSON output parser ──► pandas table + summary in Streamlit
```

| File | Purpose |
|---|---|
| `extractor.py` | LangChain chain (prompt → Groq LLM → JSON parser) that returns the figures and a summary |
| `main.py` | Streamlit UI: input, URL fetching, table building, beat/miss status, CSV export |
| `.streamlit/config.toml` | App theme |

## Run it locally

```bash
git clone https://github.com/Vedanttele/finance-data-extractor.git
cd finance-data-extractor
pip install -r requirements.txt
```

Create a `.env` file (see `.env.example`) with your free Groq key from https://console.groq.com/keys:

```
GROQ_API_KEY=gsk_your_key_here
```

Start the app:

```bash
streamlit run main.py
```

Then open http://localhost:8501.

## Notes

- Some websites block automated downloads (*403 Forbidden*). For those, copy the article text and paste it instead of the link.
- Results for the same input are cached for one hour, so repeated clicks don't spend extra tokens.

## Tech stack

Python · Streamlit · LangChain · Groq · trafilatura · pandas
