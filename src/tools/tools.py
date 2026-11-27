"""
tools.py — the "hands" of the Multi-Agent Research System.

Two tools are exposed to the agents:
    web_search  -> used by the Search Agent  (Tavily API, live web results)
    scrape_url  -> used by the Reader Agent  (requests + trafilatura + BeautifulSoup)

Everything else in this file is a private helper (name starts with "_"),
so the LLM never sees it — only the two @tool functions are given to agents.
"""

import os
import re

import requests
import trafilatura
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_tavily import TavilySearch

load_dotenv()

# ─────────────────────────────────────────────────────────────
# Config — one place to tune limits
# ─────────────────────────────────────────────────────────────
MAX_SEARCH_RESULTS = 5      # how many links the Search Agent gets
SNIPPET_CHARS = 300         # length of each search snippet
MAX_PAGE_CHARS = 5000       # cap on scraped text sent back to the LLM
MIN_USEFUL_CHARS = 200      # below this, an extraction counts as "failed"
REQUEST_TIMEOUT = 15        # seconds

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

NOISE_TAGS = ["script", "style", "noscript", "nav", "footer",
              "header", "aside", "form", "iframe", "svg"]

if not os.getenv("TAVILY_API_KEY"):
    raise EnvironmentError("TAVILY_API_KEY is missing — add it to your .env file.")

# Created once at import time and reused for every search (not per call).
_tavily = TavilySearch(max_results=MAX_SEARCH_RESULTS, topic="general")


# ─────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────
def _clean_text(text: str) -> str:
    """Collapse all whitespace (newlines, tabs, repeated spaces) into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def _fetch_html(url: str) -> str:
    """Download a page and return its HTML. Raises on network/HTTP problems."""
    response = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "")
    if "html" not in content_type:
        raise ValueError(f"Not an HTML page (Content-Type: {content_type or 'unknown'})")

    # Some sites send the wrong charset; let requests guess from the bytes.
    if response.encoding is None or response.encoding.lower() == "iso-8859-1":
        response.encoding = response.apparent_encoding

    return response.text


def _extract_with_trafilatura(html: str) -> str | None:
    """Strategy 1: trafilatura finds the main article body and drops boilerplate."""
    text = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,      # tables often hold the facts a report needs
        favor_precision=True,     # prefer less-but-cleaner text
    )
    return text if text and len(text.strip()) >= MIN_USEFUL_CHARS else None


def _extract_with_bs4(html: str) -> str | None:
    """Strategy 2: BeautifulSoup — strip noise tags, prefer <article>/<main>, else <body>."""
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(NOISE_TAGS):
        tag.decompose()

    container = soup.find("article") or soup.find("main") or soup.body or soup
    text = container.get_text(separator=" ", strip=True)
    return text if len(text) >= MIN_USEFUL_CHARS else None


# ─────────────────────────────────────────────────────────────
# Tool 1 — Search Agent
# ─────────────────────────────────────────────────────────────
@tool
def web_search(query: str) -> str:
    """Search the live web for recent, reliable information on a topic.

    Use this first to discover sources. Returns up to 5 results, each with a
    title, URL and short snippet. Pass a focused search query, not a full question.
    """
    try:
        response = _tavily.invoke({"query": query})
    except Exception as e:
        return f"Search failed: {e}"

    results = response.get("results", []) if isinstance(response, dict) else []
    if not results:
        return f"No results found for '{query}'. Try a different or broader query."

    blocks = []
    for i, r in enumerate(results, start=1):
        snippet = _clean_text(r.get("content", ""))[:SNIPPET_CHARS]
        blocks.append(
            f"[{i}] Title: {r.get('title', 'Untitled')}\n"
            f"URL: {r.get('url', '')}\n"
            f"Snippet: {snippet}"
        )
    return "\n----\n".join(blocks)


# ─────────────────────────────────────────────────────────────
# Tool 2 — Reader Agent
# ─────────────────────────────────────────────────────────────
@tool
def scrape_url(url: str) -> str:
    """Read a web page and return its main readable text (up to 5000 characters).

    Use this on URLs returned by web_search to get the full content.
    Pass one complete URL starting with http:// or https://.
    """
    if not url.startswith(("http://", "https://")):
        return "Invalid URL — it must start with http:// or https://"

    try:
        html = _fetch_html(url)
    except requests.exceptions.Timeout:
        return f"Timed out after {REQUEST_TIMEOUT}s while loading {url}"
    except requests.exceptions.HTTPError as e:
        return f"HTTP error for {url}: {e.response.status_code}"
    except Exception as e:
        return f"Could not load {url}: {e}"

    # Try the strategies from best to most basic; first one that works wins.
    for strategy in (_extract_with_trafilatura, _extract_with_bs4):
        try:
            text = strategy(html)
        except Exception:
            text = None
        if text:
            return _clean_text(text)[:MAX_PAGE_CHARS]

    return f"Could not extract meaningful content from {url}"

