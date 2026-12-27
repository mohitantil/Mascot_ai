# inference/engine.py
# Multi-provider AI engine:
#   - Vision streaming : optional local (LM Studio -> Ollama) -> Mistral -> Groq -> OpenRouter -> OpenAI
#   - Text / routing   : optional local (LM Studio -> Ollama) -> Groq -> Mistral -> OpenRouter -> OpenAI
#   - Live web search  : Tavily (see inference/web_search.py)
import asyncio
import base64
import json
import os
from typing import AsyncIterator

from openai import AsyncOpenAI
from inference.web_search import extract_heuristic_search_query, is_real_key

MAX_ROUTER_QUERY_LEN = 200
_IMAGE_REJECTION_HINTS = ("image", "vision", "multimodal", "content must be a string", "unsupported")


# Simple zero-dependency .env file loader so environment variables are loaded automatically.
def _load_env_files():
    for env_path in [
        os.path.join(os.path.dirname(__file__), "..", ".env"),
        os.path.join(os.path.dirname(__file__), "..", "..", "..", ".env"),
        ".env",
    ]:
        if os.path.exists(env_path):
            try:
                with open(env_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            k = k.strip()
                            v = v.strip().strip('"').strip("'")
                            if k and k not in os.environ:
                                os.environ[k] = v
            except Exception as e:
                print(f"[Engine] Note: Could not parse {env_path}: {e}")


_load_env_files()


def _get_env(*names: str, default: str | None = None) -> str | None:
    for name in names:
        val = os.environ.get(name)
        if val is not None and val.strip() != "":
            return val.strip()
    return default


def _build_providers() -> list[dict]:
    """Build ordered provider list using only configured keys (plus commented offline local providers)."""
    mistral_key = _get_env("MISTRAL_API_KEY", "mistral_api_key")
    groq_key = _get_env("GROQ_API_KEY", "groq_api_key")
    openrouter_key = _get_env("OPENROUTER_API_KEY", "openrouter_api_key")
    openai_key = _get_env("OPENAI_API_KEY", "openai_api_key")

    candidates = [
        # ---------------------------------------------------------------------
        # Offline / Local LLM support (uncomment inside this list to enable):
        # {
        #     "id": "lmstudio",
        #     "name": "LM Studio (localhost Qwen2.5-VL)",
        #     "base_url": _get_env("LMSTUDIO_BASE_URL", default="http://localhost:1234/v1"),
        #     "api_key": "local",
        #     "model": _get_env("LMSTUDIO_MODEL", default="qwen2.5-vl-3b-instruct"),
        #     "configured": True,
        # },
        # {
        #     "id": "ollama",
        #     "name": "Ollama (local CPU/GPU fallback)",
        #     "base_url": _get_env("OLLAMA_BASE_URL", default="http://localhost:11434/v1"),
        #     "api_key": "local",
        #     "model": _get_env("OLLAMA_MODEL", default="llava"),
        #     "configured": True,
        # },
        # ---------------------------------------------------------------------
        {
            "id": "mistral",
            "name": "Mistral Vision (Cloud API)",
            "base_url": _get_env("MISTRAL_BASE_URL", default="https://api.mistral.ai/v1"),
            "api_key": mistral_key or "",
            "model": _get_env("MISTRAL_MODEL", "mistral_model", default="pixtral-12b-2409"),
            "configured": is_real_key(mistral_key),
        },
        {
            "id": "groq",
            "name": "Groq (Cloud API)",
            "base_url": _get_env("GROQ_BASE_URL", default="https://api.groq.com/openai/v1"),
            "api_key": groq_key or "",
            "model": _get_env("GROQ_MODEL", "groq_model", default="meta-llama/llama-4-scout-17b-16e-instruct"),
            "configured": is_real_key(groq_key),
        },
        {
            "id": "openrouter",
            "name": "OpenRouter Vision API",
            "base_url": _get_env("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1"),
            "api_key": openrouter_key or "",
            "model": _get_env("OPENROUTER_MODEL", default="openai/gpt-4o-mini"),
            "configured": is_real_key(openrouter_key),
        },
        {
            "id": "openai",
            "name": "OpenAI GPT-4o (Cloud API)",
            "base_url": _get_env("OPENAI_BASE_URL"),
            "api_key": openai_key or "",
            "model": _get_env("OPENAI_MODEL", default="gpt-4o"),
            "configured": is_real_key(openai_key),
        },
    ]
    return candidates


PROVIDERS = _build_providers()


def get_provider_status() -> dict[str, bool]:
    """Return boolean availability flags only (never exposes API keys or secret values)."""
    by_id = {p["id"]: bool(p.get("configured")) for p in PROVIDERS}
    status: dict[str, bool] = {}
    for local_id in ("lmstudio", "ollama"):
        if local_id in by_id:
            status[local_id] = by_id[local_id]
    status.update({
        "mistral": by_id.get("mistral", False),
        "groq": by_id.get("groq", False),
        "openrouter": by_id.get("openrouter", False),
        "openai": by_id.get("openai", False),
        "tavily": is_real_key(_get_env("TAVILY_API_KEY", "tavily_api_key")),
    })
    return status


def _parse_router_decision(raw: str) -> tuple[bool, str] | None:
    """
    Strictly validate search-router JSON output.
    Requires {"search": <bool>, "query": <str>}; returns None if malformed.
    """
    parsed: object = None
    try:
        parsed = json.loads(raw)
    except ValueError:
        idx = raw.find("{")
        if idx == -1:
            return None
        try:
            parsed, _ = json.JSONDecoder().raw_decode(raw[idx:])
        except ValueError:
            return None

    if not isinstance(parsed, dict) or "search" not in parsed:
        return None

    do_search = parsed["search"]
    if not isinstance(do_search, bool):
        return None

    if not do_search:
        return False, ""

    raw_query = parsed.get("query")
    if not isinstance(raw_query, str):
        return None

    query = " ".join(raw_query.split()).strip()
    if not query or len(query) > MAX_ROUTER_QUERY_LEN:
        return None

    return True, query


def _convert_history_to_messages(
    prompt: str,
    image_bytes: bytes | None,
    system_prompt: str,
    session_history: list[dict] | None,
    extra_user_context: str = "",
) -> list[dict]:
    """
    Convert session dictionary format ('system', 'model_response', 'User_query')
    into OpenAI chat completion format. Attaches the image (and optional live web search
    context) strictly to the most recent User_query turn so history stays lightweight.
    """
    if session_history is None:
        session_history = []
        if system_prompt:
            session_history.append({"role": "system", "content": system_prompt})
        session_history.append({"role": "User_query", "content": prompt})

    last_user_idx = -1
    for idx in range(len(session_history) - 1, -1, -1):
        if session_history[idx].get("role") == "User_query":
            last_user_idx = idx
            break

    role_map = {
        "system": "system",
        "model_response": "assistant",
        "User_query": "user",
    }

    b64_image = base64.b64encode(image_bytes).decode("utf-8") if image_bytes else None
    messages: list[dict] = []

    for idx, entry in enumerate(session_history):
        mapped_role = role_map.get(entry.get("role"), "user")
        content = str(entry.get("content", ""))

        if idx == last_user_idx:
            if extra_user_context:
                content = f"{content}\n\n{extra_user_context}"
            if b64_image:
                messages.append({
                    "role": mapped_role,
                    "content": [
                        {"type": "text", "text": content},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}},
                    ],
                })
                continue

        messages.append({"role": mapped_role, "content": content})

    return messages


class LocalLLM:
    """Multi-provider LLM engine supporting optional local LLMs, Mistral (vision), Groq, OpenRouter, and OpenAI."""

    def __init__(self):
        self.providers = _build_providers()
        self.clients: list[AsyncOpenAI | None] = []
        self._by_id: dict[str, tuple[AsyncOpenAI | None, dict]] = {}

        for p in self.providers:
            if not p.get("configured"):
                self.clients.append(None)
                self._by_id[p["id"]] = (None, p)
                continue
            try:
                client = AsyncOpenAI(
                    base_url=p.get("base_url") or None,
                    api_key=p.get("api_key"),
                    timeout=30.0,
                )
                self.clients.append(client)
                self._by_id[p["id"]] = (client, p)
            except Exception as e:
                print(f"[Engine] Failed to initialize client for '{p.get('name')}': {e}")
                self.clients.append(None)
                self._by_id[p["id"]] = (None, p)

    @staticmethod
    def _to_base64(image_bytes: bytes) -> str:
        return base64.b64encode(image_bytes).decode("utf-8")

    async def decide_web_search(self, prompt: str) -> tuple[bool, str]:
        """
        Decide whether a prompt benefits from live Tavily web search.
        Uses Groq first with strict boolean/string JSON validation; falls back to an
        explicit-prefix-only heuristic only when Groq is unavailable.
        """
        cleaned = (prompt or "").strip()
        if not cleaned:
            return False, ""

        groq_client, groq_cfg = self._by_id.get("groq", (None, {}))
        if groq_client is None:
            return extract_heuristic_search_query(cleaned)

        router_prompt = (
            "Decide if answering the user's message requires live/recent web search "
            "(current events, news, latest software versions, prices, weather, official docs, "
            "or explicit requests to search online). Screen-only questions like 'explain this code' "
            "or 'fix this UI bug' should return search=false.\n"
            'Respond with strict JSON only: {"search": true|false, "query": "concise search query"}'
        )

        try:
            resp = await asyncio.wait_for(
                groq_client.chat.completions.create(
                    model=groq_cfg["model"],
                    messages=[
                        {"role": "system", "content": router_prompt},
                        {"role": "user", "content": cleaned},
                    ],
                    max_tokens=96,
                    temperature=0.0,
                ),
                timeout=5.0,
            )
            raw = (resp.choices[0].message.content or "").strip()
            decision = _parse_router_decision(raw)
            if decision is None:
                print("[Engine] Groq search-router returned invalid JSON schema; skipping web search.")
                return False, ""
            return decision
        except Exception as e:
            print(f"[Engine] Groq search-router unavailable ({type(e).__name__}); using strict heuristic.")
            return extract_heuristic_search_query(cleaned)

    async def _stream_with_order(
        self,
        order: list[str],
        prompt: str,
        image_bytes: bytes | None,
        system_prompt: str,
        session_history: list[dict] | None,
        extra_user_context: str = "",
    ) -> AsyncIterator[str]:
        active_chain = []
        for pid in order:
            entry = self._by_id.get(pid)
            if entry and entry[0] is not None:
                active_chain.append(entry)

        if not active_chain:
            yield (
                "\n\n[System Note] No AI providers are configured. "
                "Enable LM Studio/Ollama or set MISTRAL_API_KEY and/or GROQ_API_KEY in apps/ai-orchestrator/.env."
            )
            return

        messages = _convert_history_to_messages(
            prompt=prompt,
            image_bytes=image_bytes,
            system_prompt=system_prompt,
            session_history=session_history,
            extra_user_context=extra_user_context,
        )

        # First pass: try ALL configured providers with image input before discarding screenshots.
        text_fallback_candidates: list[tuple[AsyncOpenAI, dict]] = []
        last_err: Exception | None = None

        for i, (client, provider) in enumerate(active_chain):
            try:
                print(
                    f"[Engine] Attempting inference via {provider['name']} "
                    f"(model: {provider['model']}, vision={bool(image_bytes)})"
                )
                response = await client.chat.completions.create(
                    model=provider["model"],
                    messages=messages,
                    stream=True,
                    max_tokens=2048,
                    temperature=0.7,
                )
                async for chunk in response:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield delta
                return
            except Exception as e:
                last_err = e
                err_str = str(e).lower()
                if image_bytes and any(hint in err_str for hint in _IMAGE_REJECTION_HINTS):
                    text_fallback_candidates.append((client, provider))
                    print(
                        f"[Engine] '{provider['name']}' rejected image input; "
                        "deferring text-only retry until remaining vision providers fail."
                    )
                else:
                    print(f"[Engine] Provider '{provider['name']}' failed: {e}")

                if i < len(active_chain) - 1:
                    print("[Engine] Automatic fallback to next provider...")
                    await asyncio.sleep(0.1)

        # Second pass: all vision providers failed; retry deferred providers in text-only mode.
        if image_bytes and text_fallback_candidates:
            text_only_messages = _convert_history_to_messages(
                prompt=prompt,
                image_bytes=None,
                system_prompt=system_prompt,
                session_history=session_history,
                extra_user_context=extra_user_context,
            )
            for client, provider in text_fallback_candidates:
                try:
                    print(
                        f"[Engine] All vision providers failed; retrying text-only fallback "
                        f"via {provider['name']} (model: {provider['model']})."
                    )
                    response = await client.chat.completions.create(
                        model=provider["model"],
                        messages=text_only_messages,
                        stream=True,
                        max_tokens=2048,
                        temperature=0.7,
                    )
                    yield (
                        "*Note: All vision providers were unavailable; answering with "
                        f"{provider['model']} in text-only mode.*\n\n"
                    )
                    async for chunk in response:
                        if not chunk.choices:
                            continue
                        delta = chunk.choices[0].delta.content
                        if delta:
                            yield delta
                    return
                except Exception as e2:
                    last_err = e2
                    print(f"[Engine] Text-only fallback '{provider['name']}' failed: {e2}")

        yield f"\n\n[System Note] All configured providers failed. (Last error: {last_err})"

    async def stream_vision(
        self,
        prompt: str,
        image_bytes: bytes,
        system_prompt: str = "",
        session_history: list[dict] | None = None,
        extra_user_context: str = "",
    ) -> AsyncIterator[str]:
        """Stream vision response: local (LM Studio -> Ollama) -> Mistral -> Groq -> OpenRouter -> OpenAI."""
        async for token in self._stream_with_order(
            order=["lmstudio", "ollama", "mistral", "groq", "openrouter", "openai"],
            prompt=prompt,
            image_bytes=image_bytes,
            system_prompt=system_prompt,
            session_history=session_history,
            extra_user_context=extra_user_context,
        ):
            yield token

    async def stream_text(
        self,
        prompt: str,
        system_prompt: str = "",
        session_history: list[dict] | None = None,
        extra_user_context: str = "",
    ) -> AsyncIterator[str]:
        """Stream text-only response: local (LM Studio -> Ollama) -> Groq -> Mistral -> OpenRouter -> OpenAI."""
        async for token in self._stream_with_order(
            order=["lmstudio", "ollama", "groq", "mistral", "openrouter", "openai"],
            prompt=prompt,
            image_bytes=None,
            system_prompt=system_prompt,
            session_history=session_history,
            extra_user_context=extra_user_context,
        ):
            yield token
