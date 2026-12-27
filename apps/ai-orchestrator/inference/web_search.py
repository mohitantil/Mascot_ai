# apps/ai-orchestrator/inference/web_search.py
# Zero-extra-dependency async Tavily web search helper (uses httpx, already installed via openai).
import os
import re
from typing import Any

import httpx

TAVILY_SEARCH_URL = "https://api.tavily.com/search"

PLACEHOLDER_PREFIXES = ("your_", "replace_", "example_", "<")
PLACEHOLDER_EXACT = {"", "missing-key", "dummy-key", "none", "null", "changeme"}

MAX_SEARCH_QUERY_LEN = 120

# Strict explicit web-search intent prefixes only — prevents forwarding private
# prompts or pasted documents solely because they mention a year or word like "news".
_EXPLICIT_SEARCH_PREFIX = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:search(?:\s+the\s+web|\s+online)?(?:\s+for)?|google|look\s+up|find\s+online)"
    r"\s+([^\r\n]+)",
    re.IGNORECASE,
)

# Stop query extraction if user appends notes, pasted content, or a labeled document block.
_PRIVATE_CONTEXT_CUT = re.compile(r"(?:\s+[—-]\s+|\s+(?:context|document|note|code|error|log)\s*:|:\s{1,})", re.IGNORECASE)


def is_real_key(value: str | None) -> bool:
    if not value:
        return False
    cleaned = value.strip()
    low = cleaned.lower()
    if low in PLACEHOLDER_EXACT:
        return False
    return not low.startswith(PLACEHOLDER_PREFIXES)


def get_tavily_api_key() -> str | None:
    key = os.environ.get("TAVILY_API_KEY") or os.environ.get("tavily_api_key")
    return key.strip() if is_real_key(key) else None


def is_tavily_configured() -> bool:
    return get_tavily_api_key() is not None


def extract_heuristic_search_query(prompt: str) -> tuple[bool, str]:
    """
    Conservative fallback used only when Groq routing is unavailable.
    Matches only explicit leading search commands and extracts a minimal single-line
    query without forwarding trailing paragraphs or unrelated private content.
    """
    if not prompt or not prompt.strip():
        return False, ""

    match = _EXPLICIT_SEARCH_PREFIX.match(prompt)
    if not match:
        return False, ""

    raw_query = match.group(1)
    cut = _PRIVATE_CONTEXT_CUT.search(raw_query)
    if cut:
        raw_query = raw_query[:cut.start()]

    query = " ".join(raw_query.split()).strip(" \t\r\n?.!,;:")
    if not query:
        return False, ""

    if len(query) > MAX_SEARCH_QUERY_LEN:
        query = query[:MAX_SEARCH_QUERY_LEN].rsplit(" ", 1)[0].strip()

    return bool(query), query


def needs_web_search_heuristic(prompt: str) -> bool:
    do_search, _ = extract_heuristic_search_query(prompt)
    return do_search


async def search_tavily_with_status(
    query: str,
    max_results: int = 5,
    timeout: float = 10.0,
) -> tuple[dict[str, Any] | None, str]:
    """
    Query Tavily Search REST API and return (data, status).
    Status is one of: 'ok', 'no_results', 'unconfigured', 'invalid_query',
    'timeout', 'http_error:<code>', 'request_error', 'invalid_response', 'error'.
    Never logs raw search queries or credentials.
    """
    api_key = get_tavily_api_key()
    if not api_key:
        return None, "unconfigured"
    if not query or not query.strip():
        return None, "invalid_query"

    payload = {
        "api_key": api_key,
        "query": query.strip(),
        "search_depth": "basic",
        "include_answer": True,
        "max_results": max_results,
    }

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(TAVILY_SEARCH_URL, json=payload)
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException:
        print("[Tavily] Web search failed: timeout")
        return None, "timeout"
    except httpx.HTTPStatusError as e:
        code = e.response.status_code
        print(f"[Tavily] Web search failed: HTTP {code}")
        return None, f"http_error:{code}"
    except httpx.RequestError as e:
        print(f"[Tavily] Web search failed: {type(e).__name__}")
        return None, "request_error"
    except ValueError:
        print("[Tavily] Web search failed: invalid JSON response")
        return None, "invalid_response"
    except Exception as e:
        print(f"[Tavily] Web search failed: {type(e).__name__}")
        return None, "error"

    if not isinstance(data, dict):
        print("[Tavily] Web search failed: unexpected response schema")
        return None, "invalid_response"

    answer = (data.get("answer") or "").strip() if isinstance(data.get("answer"), str) else ""
    results = data.get("results") if isinstance(data.get("results"), list) else []
    if not answer and not results:
        return data, "no_results"

    return data, "ok"


async def search_tavily(query: str, max_results: int = 5, timeout: float = 10.0) -> dict[str, Any] | None:
    """Query Tavily Search REST API and return parsed JSON on success with results, or None."""
    data, status = await search_tavily_with_status(query, max_results=max_results, timeout=timeout)
    return data if status == "ok" else None


def format_search_context(data: dict[str, Any] | None) -> str:
    """Format Tavily response JSON into a compact grounded context block for the LLM."""
    if not data:
        return ""

    lines: list[str] = ["[LIVE WEB SEARCH RESULTS — use these when answering up-to-date questions and cite URLs briefly]"]
    answer = (data.get("answer") or "").strip() if isinstance(data.get("answer"), str) else ""
    if answer:
        lines.append(f"Summary: {answer}")

    results = data.get("results") if isinstance(data.get("results"), list) else []
    for idx, item in enumerate(results[:5], start=1):
        if not isinstance(item, dict):
            continue
        title = (item.get("title") or "Untitled").strip()
        url = (item.get("url") or "").strip()
        content = (item.get("content") or "").strip().replace("\n", " ")
        if len(content) > 360:
            content = content[:357] + "..."
        lines.append(f"{idx}. {title} ({url})\n   {content}")

    return "\n".join(lines) if len(lines) > 1 else ""
