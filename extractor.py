"""Extract key financial data + a summary from an article using an LLM on Groq."""

from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv()  # loads GROQ_API_KEY from .env

MODEL = "openai/gpt-oss-120b"

# Doubled braces {{ }} are literal braces in a PromptTemplate; {article} is the only variable.
PROMPT = PromptTemplate.from_template(
    """You are an expert financial analyst. Extract the important financial data from the
article below and return ONLY a JSON object (no extra text) in this format:

{{
  "summary": "3-5 sentence summary of the article for an investor",
  "<metric>_actual": "reported value",
  "<metric>_estimate": "analyst estimate / expected value",
  "<metric>": "value, for figures that have no estimate"
}}

Rules:
- Use snake_case metric names, e.g. "revenue_actual", "revenue_estimate", "eps_actual",
  "net_income", "gross_margin", "q4_revenue_guidance".
- When the article gives both an actual and an estimate for a metric, include both keys.
- Keep values exactly as written, with currency and units, e.g. "$94.93 billion", "12.5%".
- Use only figures stated in the article. Never invent or estimate numbers.
- If the article has no financial data, return only the "summary" key.

Article
-------
{article}
-------"""
)


@lru_cache(maxsize=1)
def get_chain():
    """Build the chain on first use, so a missing GROQ_API_KEY shows as an error, not a crash."""
    llm = ChatGroq(model=MODEL, temperature=0, max_tokens=3000)
    return PROMPT | llm | JsonOutputParser()


def extract(text: str) -> dict:
    """Return a dict of financial figures plus a 'summary' key."""
    result = get_chain().invoke({"article": text})
    if not isinstance(result, dict):
        raise ValueError("The model did not return a JSON object.")
    return result


if __name__ == "__main__":  # quick test:  py extractor.py
    sample = (
        "Apple reported Q3 revenue of $94.93 billion versus analyst estimates of $94.36 billion. "
        "EPS came in at $1.64 against an expected $1.60. iPhone revenue was $46.22 billion."
    )
    print(extract(sample))
