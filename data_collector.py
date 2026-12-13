import ast
import html as html_lib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
)

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


class LLMAPIError(RuntimeError):
    """Raised when LLM API communication or authentication fails."""


# Backwards-compatible alias
LMStudioError = LLMAPIError


def _extract_domain(url):
    if not url:
        return "web"
    try:
        netloc = urlparse(str(url)).netloc.lower()
        return netloc.removeprefix("www.") or "web"
    except Exception:
        return "web"


class GenerationJob:
    """Thread-safe background job state that persists across Streamlit reruns and tab switches."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running: bool = False
        self.stop_event = threading.Event()
        self.stage: str = "idle"
        self.progress_pct: int = 0
        self.progress_text: str = "Ready — click Start processing to extract data."
        self.current_agent_action: str = ""
        self.live_card: dict | None = None
        self.agent_sites: list[dict] = []
        self.source_urls: dict[str, str] = {}
        self.activity_log: list[dict[str, str]] = []
        self.table_data: dict[str, list[str]] = {}
        self.completed_schema: dict = {}
        self.fetched_textual_value: tuple[dict, dict] | None = None
        self.fetched_search_query: str = ""
        self.error: str | None = None
        self.thread: threading.Thread | None = None

    def add_log(self, text: str, icon: str = ":material/radio_button_checked:") -> None:
        timestamp = time.strftime("%H:%M:%S")
        with self.lock:
            self.activity_log.append({"time": timestamp, "icon": icon, "text": text})
            if len(self.activity_log) > 100:
                self.activity_log = self.activity_log[-100:]

    def set_agent_action(self, action: str) -> None:
        with self.lock:
            self.current_agent_action = action

    def upsert_agent_site(
        self,
        url: str,
        title: str,
        status: str,
        chars: int = 0,
        rows: int = 0,
        domain: str | None = None,
    ) -> None:
        dom = domain or _extract_domain(url)
        clean_title = (title or url or dom or "Web source").strip()
        with self.lock:
            for item in self.agent_sites:
                same_url = bool(url) and item.get("url") == url
                same_title = item.get("title") == clean_title
                if same_url or same_title:
                    item["status"] = status
                    if url:
                        item["url"] = url
                    if dom and dom != "web":
                        item["domain"] = dom
                    if chars:
                        item["chars"] = chars
                    if rows:
                        item["rows"] = rows
                    return
            self.agent_sites.append(
                {
                    "url": url or "",
                    "domain": dom,
                    "title": clean_title,
                    "status": status,
                    "chars": chars,
                    "rows": rows,
                }
            )
            if len(self.agent_sites) > 60:
                self.agent_sites = self.agent_sites[-60:]

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "running": self.running,
                "stage": self.stage,
                "progress_pct": self.progress_pct,
                "progress_text": self.progress_text,
                "current_agent_action": self.current_agent_action,
                "live_card": dict(self.live_card) if self.live_card else None,
                "agent_sites": [dict(site) for site in self.agent_sites],
                "source_urls": dict(self.source_urls),
                "activity_log": [dict(entry) for entry in self.activity_log],
                "table_data": {k: list(v) for k, v in self.table_data.items()},
                "completed_schema": {k: list(v) for k, v in self.completed_schema.items()},
                "fetched_textual_value": self.fetched_textual_value,
                "fetched_search_query": self.fetched_search_query,
                "error": self.error,
            }


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
NON_CONTENT_TAGS = ["script", "style", "noscript", "header", "footer", "nav", "aside"]

_LLM_CONFIG = {
    "base_url": os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
    "model": os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
    "api_key": (
        os.getenv("NVIDIA_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    ),
    "temperature": float(os.getenv("NVIDIA_TEMPERATURE", "1.0")),
    "top_p": float(os.getenv("NVIDIA_TOP_P", "0.95")),
    "context_limit_tokens": int(os.getenv("NVIDIA_CONTEXT_LIMIT", "65536")),
    "max_tokens": int(os.getenv("NVIDIA_MAX_TOKENS", "16384")),
    "timeout": int(os.getenv("NVIDIA_TIMEOUT", "120")),
    "max_context_chars": int(os.getenv("NVIDIA_MAX_CONTEXT_CHARS", "24000")),
    "seed": int(os.getenv("NVIDIA_SEED", "42")),
    "enable_thinking": os.getenv("NVIDIA_ENABLE_THINKING", "true").lower() in ("1", "true", "yes"),
}


def configure_llm(
    base_url=None,
    model=None,
    api_key=None,
    temperature=None,
    top_p=None,
    max_tokens=None,
    timeout=None,
    max_context_chars=None,
    context_limit_tokens=None,
    seed=None,
    enable_thinking=None,
):
    """Update runtime LLM API configuration."""
    if base_url is not None:
        _LLM_CONFIG["base_url"] = base_url.strip()
    if model is not None:
        _LLM_CONFIG["model"] = model.strip()
    if api_key is not None:
        _LLM_CONFIG["api_key"] = api_key.strip()
    if temperature is not None:
        _LLM_CONFIG["temperature"] = float(temperature)
    if top_p is not None:
        _LLM_CONFIG["top_p"] = float(top_p)
    if max_tokens is not None:
        _LLM_CONFIG["max_tokens"] = int(max_tokens)
    if timeout is not None:
        _LLM_CONFIG["timeout"] = int(timeout)
    if max_context_chars is not None:
        _LLM_CONFIG["max_context_chars"] = int(max_context_chars)
    if context_limit_tokens is not None:
        _LLM_CONFIG["context_limit_tokens"] = int(context_limit_tokens)
    if seed is not None:
        _LLM_CONFIG["seed"] = int(seed)
    if enable_thinking is not None:
        _LLM_CONFIG["enable_thinking"] = bool(enable_thinking)


def get_llm_config():
    """Return a copy of the active LLM API configuration."""
    return dict(_LLM_CONFIG)


def _normalize_v1_base(base_url):
    url = (base_url or "https://integrate.api.nvidia.com/v1").strip().rstrip("/")
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")]
    if url.endswith("/models"):
        url = url[: -len("/models")]
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def _resolve_api_key(api_key=None):
    if api_key is not None and str(api_key).strip():
        return str(api_key).strip()
    configured = str(_LLM_CONFIG.get("api_key") or "").strip()
    if configured:
        return configured
    try:
        import streamlit as st

        for key_name in ("NVIDIA_API_KEY", "OPENAI_API_KEY"):
            val = st.secrets.get(key_name, "")
            if val and str(val).strip():
                return str(val).strip()
        nvidia_section = st.secrets.get("nvidia", None)
        if nvidia_section and hasattr(nvidia_section, "get"):
            val = nvidia_section.get("api_key", "")
            if val and str(val).strip():
                return str(val).strip()
    except Exception:
        pass
    return (
        os.getenv("NVIDIA_API_KEY", "")
        or os.getenv("OPENAI_API_KEY", "")
    ).strip()


def test_llm_connection(base_url=None, model=None, api_key=None):
    """Verify OpenAI-compatible / NVIDIA NIM endpoint reachability, authentication, and model availability."""
    v1_base = _normalize_v1_base(base_url or _LLM_CONFIG["base_url"])
    target_model = (model or _LLM_CONFIG["model"]).strip()
    token = _resolve_api_key(api_key)

    if not token:
        return (
            False,
            "No API key configured. Enter your NVIDIA API key in the sidebar or set NVIDIA_API_KEY in .streamlit/secrets.toml.",
            [],
        )

    client = OpenAI(base_url=v1_base, api_key=token, timeout=15.0)
    try:
        resp = client.models.list()
        models = [m.id for m in getattr(resp, "data", []) if getattr(m, "id", "")]
    except AuthenticationError:
        return (
            False,
            "Authentication failed (401 Unauthorized). Check your NVIDIA API key in the sidebar or .streamlit/secrets.toml.",
            [],
        )
    except APIConnectionError as exc:
        return False, f"Cannot reach API at {v1_base}: {exc}", []
    except APITimeoutError:
        return False, f"Connection timed out reaching {v1_base}.", []
    except APIStatusError as exc:
        return False, f"API returned HTTP {exc.status_code}: {exc.message}", []
    except Exception as exc:
        return False, f"Connection check failed: {exc}", []

    if models and target_model not in models:
        return (
            True,
            f"Connected to {v1_base}, though '{target_model}' was not listed in /v1/models (available: {len(models)} models).",
            models,
        )

    return True, f"Connected to {v1_base} with model '{target_model}'.", models


# Backwards-compatible alias
test_lmstudio_connection = test_llm_connection


def _strip_thinking(text):
    """Remove <think>...</think> reasoning blocks if present."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _extract_dict_from_text(text):
    """Extract and parse the first JSON/Python dictionary object from model output."""
    if not text:
        return None

    cleaned = _strip_thinking(text)
    cleaned = re.sub(r"```(?:json|python)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("```", "").strip()

    # Try parsing the whole cleaned string first
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    # Scan for balanced {...} blocks while respecting string literals
    candidates = []
    depth = 0
    start_idx = None
    in_string = None
    escaped = False

    for idx, ch in enumerate(cleaned):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_string is not None:
            escaped = True
            continue
        if ch in ('"', "'"):
            if in_string is None:
                in_string = ch
            elif in_string == ch:
                in_string = None
            continue
        if in_string is not None:
            continue

        if ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start_idx is not None:
                candidates.append(cleaned[start_idx : idx + 1])
                start_idx = None

    for candidate in candidates:
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass

    return None


def _estimate_tokens(text):
    """Conservative token estimate (~2.8 chars/token) so prompts stay under context limits."""
    if not text:
        return 0
    return max(1, int(len(text) / 2.8) + 8)


def _available_context_chars(overhead_text="", max_tokens=None, context_limit_tokens=None):
    """Compute the safe character budget for page text within the model's token context limit."""
    ctx_limit = (
        _LLM_CONFIG["context_limit_tokens"]
        if context_limit_tokens is None
        else int(context_limit_tokens)
    )
    out_tokens = _LLM_CONFIG["max_tokens"] if max_tokens is None else int(max_tokens)
    safety_margin = 300
    overhead_tokens = _estimate_tokens(overhead_text)
    available_input_tokens = max(512, ctx_limit - out_tokens - safety_margin - overhead_tokens)
    budget_chars = int(available_input_tokens * 2.8)
    return min(_LLM_CONFIG["max_context_chars"], max(1000, budget_chars))


def _trim_preserving_ends(text, max_chars):
    """Trim long text while keeping both opening content and trailing instructions/schema."""
    if len(text) <= max_chars:
        return text
    marker = "\n...[trimmed to fit context limit]...\n"
    usable = max(200, max_chars - len(marker))
    head = int(usable * 0.65)
    tail = usable - head
    return f"{text[:head]}{marker}{text[-tail:]}" if tail > 0 else text[:usable]


def consume_llm_api(
    prompt,
    memory=None,
    base_url=None,
    model=None,
    api_key=None,
    temperature=None,
    top_p=None,
    max_tokens=None,
    timeout=None,
    seed=None,
    enable_thinking=None,
):
    """
    Sends a prompt to the NVIDIA NIM / OpenAI-compatible chat completions endpoint
    using streaming and returns the assistant response text.
    """
    v1_base = _normalize_v1_base(base_url or _LLM_CONFIG["base_url"])
    active_model = (model or _LLM_CONFIG["model"]).strip()
    token = _resolve_api_key(api_key)

    if not token:
        raise LLMAPIError(
            "No API key configured. Enter your NVIDIA API key in the sidebar or set NVIDIA_API_KEY in .streamlit/secrets.toml."
        )

    active_max_tokens = _LLM_CONFIG["max_tokens"] if max_tokens is None else int(max_tokens)
    active_temperature = _LLM_CONFIG["temperature"] if temperature is None else float(temperature)
    active_top_p = _LLM_CONFIG["top_p"] if top_p is None else float(top_p)
    active_seed = _LLM_CONFIG["seed"] if seed is None else int(seed)
    active_thinking = (
        _LLM_CONFIG["enable_thinking"] if enable_thinking is None else bool(enable_thinking)
    )
    req_timeout = _LLM_CONFIG["timeout"] if timeout is None else float(timeout)

    ctx_limit = _LLM_CONFIG["context_limit_tokens"]
    memory_tokens = (
        sum(_estimate_tokens(str(m.get("content", ""))) for m in memory)
        if isinstance(memory, list)
        else _estimate_tokens(str(memory or ""))
    )
    max_input_tokens = max(512, ctx_limit - active_max_tokens - 150 - memory_tokens)
    max_prompt_chars = int(max_input_tokens * 2.8)
    safe_prompt = _trim_preserving_ends(str(prompt), max_prompt_chars)

    client = OpenAI(base_url=v1_base, api_key=token, timeout=req_timeout)

    def _stream_chat(user_text, out_tokens):
        messages = []
        if memory:
            if isinstance(memory, list):
                messages.extend(memory)
            else:
                messages.append({"role": "system", "content": str(memory)})
        messages.append({"role": "user", "content": user_text})

        completion = client.chat.completions.create(
            model=active_model,
            messages=messages,
            temperature=active_temperature,
            top_p=active_top_p,
            max_tokens=out_tokens,
            seed=active_seed,
            extra_body={"chat_template_kwargs": {"enable_thinking": active_thinking}},
            stream=True,
        )

        content_parts = []
        for chunk in completion:
            if not chunk.choices:
                continue
            delta_content = getattr(chunk.choices[0].delta, "content", None)
            if delta_content is not None:
                content_parts.append(delta_content)
        return "".join(content_parts)

    try:
        content = _stream_chat(safe_prompt, active_max_tokens)
    except AuthenticationError as exc:
        raise LLMAPIError(
            "API rejected the request (401 Unauthorized). Check your NVIDIA API key in the sidebar or .streamlit/secrets.toml."
        ) from exc
    except APIConnectionError as exc:
        raise LLMAPIError(
            f"Could not connect to LLM API at {v1_base}. Check your internet connection and Base URL."
        ) from exc
    except APITimeoutError as exc:
        raise LLMAPIError(
            f"LLM API request timed out after {req_timeout}s for model '{active_model}'."
        ) from exc
    except APIStatusError as exc:
        err_text = str(exc.message or exc)
        if exc.status_code == 400 and any(
            kw in err_text.lower() for kw in ("context", "n_ctx", "token", "exceed", "length")
        ):
            try:
                retry_chars = max(1500, int(len(safe_prompt) * 0.6))
                retry_tokens = min(active_max_tokens, 8192)
                content = _stream_chat(
                    _trim_preserving_ends(safe_prompt, retry_chars), retry_tokens
                )
            except APIStatusError as retry_exc:
                raise LLMAPIError(
                    f"LLM API error ({retry_exc.status_code}): {retry_exc.message}"
                ) from retry_exc
        else:
            raise LLMAPIError(f"LLM API error ({exc.status_code}): {err_text}") from exc
    except Exception as exc:
        raise LLMAPIError(f"LLM API request failed: {exc}") from exc

    return _strip_thinking(content)


def fetch_page(url, timeout=6):
    """Return (plain_text, cleaned_html) for a URL. Empty strings on failure."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as e:
        print(f"[Error fetching {url}: {e}]")
        return "", ""

    # Skip PDFs, images, etc. (but don't skip if the server omits the header)
    ctype = resp.headers.get("Content-Type", "").lower()
    if ctype and "html" not in ctype:
        return "", ""

    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove non-content elements
    for tag in soup(NON_CONTENT_TAGS):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    html = str(soup.body or soup)
    return text, html


def _search_ddgs(query, count):
    """Run DDGS text search with backend fallbacks and brief retries."""
    backends = ("auto", "duckduckgo", "bing", "wikipedia")
    for attempt, backend in enumerate(backends):
        try:
            hits = DDGS().text(query, max_results=count, backend=backend)
            if hits:
                return hits
        except Exception as exc:
            print(f"[Search attempt {attempt + 1} ({backend}) failed for '{query}': {exc}]")
        time.sleep(0.5)
    return []


def _fallback_wikipedia_pages(query, count=5):
    """Fallback to Wikipedia API if web search is rate-limited or unavailable."""
    values = {}
    html_values = {}
    try:
        import wikipedia

        titles = wikipedia.search(query, results=min(count, 10))
        for title in titles:
            try:
                page = wikipedia.page(title, auto_suggest=False)
                if page.content.strip():
                    values[page.title] = page.content
                    safe_title = html_lib.escape(page.title)
                    safe_summary = html_lib.escape(page.summary[:1000])
                    html_values[page.title] = f"<h3>{safe_title}</h3><p>{safe_summary}</p>"
            except Exception:
                continue
    except Exception as exc:
        print(f"[Wikipedia fallback failed for '{query}': {exc}]")
    return values, html_values


def relevent_value(long_query, count=15, on_event=None, stop_event=None):
    def _emit(event: dict):
        if on_event is not None:
            try:
                on_event(event)
            except Exception:
                pass

    lines = [
        ln.strip().strip('"\'`')
        for ln in _strip_thinking(str(long_query)).splitlines()
        if ln.strip()
    ]
    clean_query = lines[0] if lines else ""
    clean_query = re.sub(r"^(?:search\s*query|query)\s*:\s*", "", clean_query, flags=re.IGNORECASE).strip()
    if not clean_query:
        return {}, {}

    _emit({"type": "searching", "query": clean_query})
    hits = _search_ddgs(clean_query, count=count)
    print("Searching for:", [h.get("title", "") for h in hits])

    hit_meta = []
    for idx, hit in enumerate(hits):
        url = hit.get("href") or ""
        title = hit.get("title") or url or f"Result {idx + 1}"
        hit_meta.append(
            {
                "index": idx,
                "title": title,
                "url": url,
                "domain": _extract_domain(url),
            }
        )

    if hit_meta:
        _emit({"type": "hits_found", "query": clean_query, "hits": hit_meta})

    values = {}
    html_values = {}
    ordered_results = [None] * len(hits)

    fetch_indices = [idx for idx, hit in enumerate(hits) if hit.get("href")]
    visiting_queue = list(fetch_indices)
    initial_batch = visiting_queue[:6]
    remaining_queue = visiting_queue[6:]

    for idx in initial_batch:
        meta = hit_meta[idx]
        _emit(
            {
                "type": "visiting",
                "index": idx,
                "total": len(hits),
                "title": meta["title"],
                "url": meta["url"],
                "domain": meta["domain"],
            }
        )

    with ThreadPoolExecutor(max_workers=6) as executor:
        future_to_idx = {
            executor.submit(fetch_page, hits[idx]["href"]): idx
            for idx in fetch_indices
        }
        for future in as_completed(future_to_idx):
            if stop_event is not None and stop_event.is_set():
                break
            idx = future_to_idx[future]
            try:
                res = future.result()
            except Exception:
                res = ("", "")
            ordered_results[idx] = res

            text, _ = res if res else ("", "")
            hit = hits[idx]
            meta = hit_meta[idx]
            if text.strip():
                site_status = "saved"
                char_len = len(text)
            elif (hit.get("body") or "").strip():
                site_status = "snippet"
                char_len = len((hit.get("body") or "").strip())
            else:
                site_status = "skipped"
                char_len = 0

            _emit(
                {
                    "type": "fetched",
                    "index": idx,
                    "total": len(hits),
                    "title": meta["title"],
                    "url": meta["url"],
                    "domain": meta["domain"],
                    "status": site_status,
                    "chars": char_len,
                }
            )

            if remaining_queue:
                next_idx = remaining_queue.pop(0)
                next_meta = hit_meta[next_idx]
                _emit(
                    {
                        "type": "visiting",
                        "index": next_idx,
                        "total": len(hits),
                        "title": next_meta["title"],
                        "url": next_meta["url"],
                        "domain": next_meta["domain"],
                    }
                )

    full_entries = []
    snippet_entries = []

    for idx, hit in enumerate(hits):
        res = ordered_results[idx]
        text, html = res if res else ("", "")
        is_snippet = False
        if not text.strip():
            # Fall back to DDGS snippet when a site blocks scraping (e.g., 403/timeout)
            snippet = (hit.get("body") or "").strip()
            if not snippet:
                continue
            is_snippet = True
            text = f"{hit.get('title', '')}\n{snippet}".strip()
            safe_title = html_lib.escape(hit.get("title") or "Search snippet")
            safe_body = html_lib.escape(snippet)
            html = f"<h4>{safe_title}</h4><p>{safe_body}</p>"

        title = hit.get("title") or hit.get("href") or f"Result {idx + 1}"
        entry = (title, hit.get("href", idx), text, html)
        if is_snippet:
            snippet_entries.append(entry)
        else:
            full_entries.append(entry)

    # Process full scraped pages before short search snippets
    for title, href_id, text, html in full_entries + snippet_entries:
        key = title
        if key in values:
            key = f"{title} ({href_id})"
        values[key] = text
        html_values[key] = html

    if not values:
        _emit({"type": "wikipedia_fallback", "query": clean_query})
        wiki_vals, wiki_html = _fallback_wikipedia_pages(clean_query, count=count)
        for w_idx, (w_title, w_text) in enumerate(wiki_vals.items()):
            _emit(
                {
                    "type": "fetched",
                    "index": w_idx,
                    "total": len(wiki_vals),
                    "title": w_title,
                    "url": f"https://en.wikipedia.org/wiki/{w_title.replace(' ', '_')}",
                    "domain": "en.wikipedia.org",
                    "status": "saved",
                    "chars": len(w_text),
                }
            )
        return wiki_vals, wiki_html

    return values, html_values


def construction_edit(textual_value, schema):
    instructions = (
        "\nAbove is the generated text and below is the schema that has to be filled in the data.\n"
        "Return a valid JSON object (dictionary) following this exact schema (each key maps to a list of strings):\n"
        f"{json.dumps(schema)}\n"
        "The length of each list for each key must be the same in the generated data (mandatory).\n"
        "Return ONLY the JSON object with no markdown fences, notes, or helper text.\n"
    )
    max_chars = _available_context_chars(instructions)
    return consume_llm_api(f"{str(textual_value)[:max_chars]}{instructions}")


def dictionary_check(data_dict):
    for keys in data_dict:
        if len(data_dict[keys]) == 0:
            return False
    return True


def _normalize_schema_dict(access_value, schema):
    empty_markers = {"", "na", "n/a", "null", "none", "unknown"}
    raw_lists = {}

    for schema_key in schema:
        raw_val = access_value.get(schema_key, [])
        if raw_val is None:
            items = []
        elif isinstance(raw_val, (list, tuple, set)):
            items = []
            for item in raw_val:
                if item is None:
                    items.append("")
                else:
                    s = str(item).strip()
                    items.append("" if s.lower() in empty_markers else s)
        else:
            s = str(raw_val).strip()
            items = [] if s.lower() in empty_markers else [s]
        raw_lists[schema_key] = items

    max_len = max((len(v) for v in raw_lists.values()), default=0)
    normalized = {}
    for schema_key, items in raw_lists.items():
        if max_len <= 1:
            cleaned = [x for x in items if x]
            normalized[schema_key] = list(dict.fromkeys(cleaned))
        else:
            # Keep positional "" placeholders so multi-row columns stay aligned
            normalized[schema_key] = items
    return normalized


def actual_value(textual_value, schema, on_page_start=None, on_page_result=None):
    schema_template = json.dumps(schema)
    instructions = (
        "\n\nPlease fill the following JSON schema with relevant data extracted from the text above.\n"
        f"Schema:\n{schema_template}\n"
        "Rules:\n"
        "1. Return ONLY a valid JSON object with the exact keys from the schema above.\n"
        "2. Each key must map to a JSON array (list) of values of equal length.\n"
        "3. Only fill the keys that are in the schema.\n"
        "4. If a value is unknown, use 'Na'.\n"
        "5. Do not include any explanation, notes, or helper text.\n"
    )
    max_chars = _available_context_chars(instructions)
    total_pages = len(textual_value)

    for idx, page_key in enumerate(textual_value):
        if on_page_start is not None:
            on_page_start(idx, total_pages, page_key)

        page_text = str(textual_value[page_key])[:max_chars]
        formatted_result = f"{page_text}{instructions}"
        raw_output = consume_llm_api(formatted_result)

        repaired_used = False
        access_value = _extract_dict_from_text(raw_output)
        if access_value is None:
            try:
                repaired = construction_edit(raw_output, schema)
                access_value = _extract_dict_from_text(repaired)
                repaired_used = True
            except LMStudioError:
                raise
            except Exception:
                access_value = None

        if isinstance(access_value, dict):
            normalized = _normalize_schema_dict(access_value, schema)
            if on_page_result is not None:
                row_count = max((len(v) for v in normalized.values()), default=0)
                on_page_result(idx, total_pages, page_key, row_count, repaired_used)
            yield normalized
        elif on_page_result is not None:
            on_page_result(idx, total_pages, page_key, 0, repaired_used)


def context_data_relevancy(value, context):
    overhead = (
        "You are a professional data researcher.\n"
        f"Check if we can fill some of the missing values in: {value}\n"
        "The extracted values from the context below must be relevant to the existing data.\n"
        "\nBe strict when deciding.\n"
        "Just return @yahoo@ if 90% possible else @NO@."
    )
    max_chars = _available_context_chars(overhead)
    researcher = (
        "You are a professional data researcher.\n"
        f"Check if we can fill some of the missing values in: {value}\n"
        "The extracted values from the context below must be relevant to the existing data.\n"
        f"{str(context)[:max_chars]}\n"
        "Be strict when deciding.\n"
        "Just return @yahoo@ if 90% possible else @NO@."
    )
    return consume_llm_api(researcher)


def agent_work_result(query, value):
    from sentence_transformers import SentenceTransformer, util
    from transformers import pipeline

    agent_understanding = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    qa_model = pipeline(
        "question-answering",
        model="deepset/roberta-base-squad2",
        tokenizer="deepset/roberta-base-squad2",
    )
    query_embedding = agent_understanding.encode(query)
    score1 = util.cos_sim(query_embedding, agent_understanding.encode("extract data for"))
    score2 = util.cos_sim(query_embedding, agent_understanding.encode("append data in "))
    score3 = util.cos_sim(query_embedding, agent_understanding.encode("check data"))

    if score1 > score2 and score1 > score3:
        question = "search word ?"
        result = qa_model(question=question, context=query)["answer"]
        print("Extracting query:", result)
        wikisearch = relevent_value(result, 3)[0]

        for searches in wikisearch:
            if "@yahoo@" in context_data_relevancy(value, wikisearch[searches]):
                return wikisearch[searches]
        return "No data found"
    elif score2 > score1 and score2 > score3:
        try:
            print("Appending command:", query)
            result1 = qa_model(question="which value we are adding to key ?", context=query)["answer"]
            result2 = qa_model(question="In which key we are appending ?", context=query)["answer"]

            if len(value[result2]) == 0:
                value[result2].append(result1)
                return "Now you can fill the remaining columns"
            else:
                return "You are putting value in the same key column again not accepted."
        except Exception as e:
            return str(e)
    else:
        lengths = [len(value[k]) for k in value] if value else [0]
        if min(lengths) == max(lengths):
            return "You dia a great job"
        else:
            return "Please append the data correctly so that the length of each key is same and data is also relevant"


def full_alignment(value):
    if not value:
        return False
    for key in value:
        if len(value[key]) == 0:
            return False
    return True


def query_formatting(result):
    queries = []
    for line in (result or "").splitlines():
        cleaned = re.sub(r"^\s*(?:\d+[\.\)]\s*|[-*]\s*)", "", line).strip().strip('"\'')
        if not cleaned:
            continue
        lower = cleaned.lower()
        if lower.startswith(("here are", "here is", "search queries", "queries:")):
            continue
        queries.append(cleaned)
    return queries


def missing_value_completion(store, value):
    empty_markers = {"", "na", "n/a", "null", "none", "unknown"}

    for search_key in store:
        missing_keys = [k for k, v in value.items() if len(v) == 0]
        if not missing_keys:
            return value

        known_facts = {k: v[0] for k, v in value.items() if v}
        filler_prompt = (
            "Known record fields:\n"
            f"{json.dumps(known_facts)}\n\n"
            f"Missing fields to fill: {json.dumps(missing_keys)}\n"
            "Using ONLY factual information about this exact record from the context below, fill the missing fields.\n"
            "Return ONLY a valid JSON object containing the missing keys mapped to single-item lists (or 'Na' if not found in context).\n"
            "context:\n"
        )
        max_chars = _available_context_chars(filler_prompt)
        fill_text = str(store[search_key])[:max_chars]
        response = consume_llm_api(filler_prompt + fill_text)
        access_value = _extract_dict_from_text(response)
        if not isinstance(access_value, dict):
            continue

        for keys in missing_keys:
            if keys in access_value:
                candidate = access_value[keys]
                if isinstance(candidate, list) and candidate:
                    val = str(candidate[0]).strip()
                elif candidate is not None:
                    val = str(candidate).strip()
                else:
                    val = ""
                if val and val.lower() not in empty_markers:
                    value[keys].append(val)

        if full_alignment(value):
            return value

    return value


def verification(value, max_queries=3, on_status=None, on_event=None):
    if full_alignment(value):
        return value

    missing_keys = [k for k, v in value.items() if len(v) == 0]
    known_facts = {k: v[0] for k, v in value.items() if v}
    if not known_facts:
        return value

    validation_prompt = (
        "Generate up to 3 targeted web search queries to find the missing field values for this record.\n"
        f"Known fields: {json.dumps(known_facts)}\n"
        f"Missing fields: {json.dumps(missing_keys)}\n"
        "Rules:\n"
        "1. One search query per line.\n"
        "2. Include the main entity name from Known fields and the missing attribute.\n"
        "3. No numbering, headers, notes, or helper text.\n"
    )
    print("Searching for missing values:", missing_keys)
    queries = query_formatting(consume_llm_api(validation_prompt))

    # Deterministic fallback query using known anchor values + missing column names
    anchor_terms = " ".join(str(v) for v in list(known_facts.values())[:2])
    fallback_query = f"{anchor_terms} {' '.join(missing_keys[:2])}".strip()
    if fallback_query and fallback_query.lower() not in {q.lower() for q in queries}:
        queries.append(fallback_query)

    seen = set()
    for search_query in queries:
        q_norm = search_query.strip()
        if not q_norm or q_norm.lower() in seen:
            continue
        seen.add(q_norm.lower())
        if len(seen) > max_queries:
            break

        print("Auto-fill search:", q_norm)
        if on_status is not None:
            on_status(q_norm, missing_keys)
        store = relevent_value(q_norm, count=4, on_event=on_event)[0]
        if store:
            missing_value_completion(store, value)
        if full_alignment(value):
            return value

    return value


def dictionary_formatting(value):
    if not isinstance(value, dict):
        return {}
    new_dict = {}
    for data_keys in list(value.keys()):
        key_values = str(data_keys).strip()
        if not key_values:
            value.pop(data_keys, None)
            continue
        val = value.pop(data_keys)
        if isinstance(val, list):
            new_dict[key_values] = val
        elif val is None:
            new_dict[key_values] = []
        else:
            new_dict[key_values] = [val]
    return new_dict


def schema_formatter(output):
    cleaned = _strip_thinking(output or "")
    # If the model returned a single line or comma-separated list, parse cleanly
    cleaned = cleaned.replace("\n", ",")
    schema = {}
    for raw_col in cleaned.split(","):
        col = re.sub(r"^\s*(?:\d+[\.\)]\s*|[-*]\s*)", "", raw_col).strip().strip('"\'.`')
        if col and col.lower() != "none":
            schema[col] = []
    return schema


def schema_generator(query):
    formatting = (
        "The above statement is given by the user. Create a single CSV column schema by following these rules:\n"
        "1. Output ONLY comma-separated column names, with no additional text or explanation.\n"
        "2. Keep column names simple and concise.\n"
        "3. Generate 5 columns unless the user specifies otherwise.\n"
        "4. Example for 'Generate data for students getting placements from IIT Bombay':\n"
        "Student Name, Student Roll Number, Student Branch, Student Year, Student Placement Status\n"
        "5. Output ONLY the comma-separated schema for the user's request.\n"
    )
    output = consume_llm_api(f"{query}\n{formatting}")
    return schema_formatter(output)


def sorting(data_dict):
    new_dict = {repr(i): 0 for i in data_dict}

    for i in data_dict:
        key = repr(i)
        for j in i:
            if len(i[j]) != 0:
                new_dict[key] += 1
    ranked = [(count, item) for item, count in new_dict.items()]
    ranked.sort(reverse=True)
    return {item: count for count, item in ranked}


def process_data(query):
    print("Query:", query)
    schema = schema_generator(query)
    textual_value = relevent_value(str(list(schema.keys())).lower(), 10)[0]
    data_dict = [j for j in actual_value(textual_value, schema)]
    for j in sorting(data_dict):
        try:
            dummy_value = ast.literal_eval(j)
            for key in dummy_value:
                while len(dummy_value[key]) >= 2:
                    dummy_value[key].pop(0)
            formatted = dictionary_formatting(dummy_value)
            print(formatted)
            verification_result = verification(formatted) if formatted else None
            yield verification_result
        except Exception as e:
            print(f"Error processing dictionary {j}: {e}")
