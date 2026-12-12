import ast
import html as html_lib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


class LMStudioError(RuntimeError):
    """Raised when LM Studio API communication or authentication fails."""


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
    "base_url": os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"),
    "model": os.getenv("LMSTUDIO_MODEL", "qwen/qwen3-vl-4b"),
    "api_key": (
        os.getenv("LM_API_TOKEN")
        or os.getenv("LMSTUDIO_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or "lmstudio"
    ),
    "temperature": float(os.getenv("LMSTUDIO_TEMPERATURE", "0.3")),
    "context_limit_tokens": int(os.getenv("LMSTUDIO_CONTEXT_LIMIT", "10000")),
    "max_tokens": int(os.getenv("LMSTUDIO_MAX_TOKENS", "2048")),
    "timeout": int(os.getenv("LMSTUDIO_TIMEOUT", "120")),
    "max_context_chars": int(os.getenv("LMSTUDIO_MAX_CONTEXT_CHARS", "18000")),
}


def configure_llm(
    base_url=None,
    model=None,
    api_key=None,
    temperature=None,
    max_tokens=None,
    timeout=None,
    max_context_chars=None,
    context_limit_tokens=None,
):
    """Update runtime LM Studio configuration."""
    if base_url is not None:
        _LLM_CONFIG["base_url"] = base_url.strip()
    if model is not None:
        _LLM_CONFIG["model"] = model.strip()
    if api_key is not None:
        _LLM_CONFIG["api_key"] = api_key.strip()
    if temperature is not None:
        _LLM_CONFIG["temperature"] = float(temperature)
    if max_tokens is not None:
        _LLM_CONFIG["max_tokens"] = int(max_tokens)
    if timeout is not None:
        _LLM_CONFIG["timeout"] = int(timeout)
    if max_context_chars is not None:
        _LLM_CONFIG["max_context_chars"] = int(max_context_chars)
    if context_limit_tokens is not None:
        _LLM_CONFIG["context_limit_tokens"] = int(context_limit_tokens)


def get_llm_config():
    """Return a copy of the active LM Studio configuration."""
    return dict(_LLM_CONFIG)


def _normalize_v1_base(base_url):
    url = (base_url or "http://localhost:1234/v1").strip().rstrip("/")
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")]
    if url.endswith("/models"):
        url = url[: -len("/models")]
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def _build_headers(api_key=None):
    token = (api_key if api_key is not None else _LLM_CONFIG["api_key"]).strip()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def test_lmstudio_connection(base_url=None, model=None, api_key=None):
    """Verify LM Studio server reachability, authentication, and available models."""
    v1_base = _normalize_v1_base(base_url or _LLM_CONFIG["base_url"])
    target_model = (model or _LLM_CONFIG["model"]).strip()
    headers = _build_headers(api_key)

    try:
        resp = requests.get(f"{v1_base}/models", headers=headers, timeout=10)
    except requests.RequestException as exc:
        return False, f"Cannot reach LM Studio at {v1_base}: {exc}", []

    if resp.status_code == 401:
        return (
            False,
            "LM Studio requires an API token (401 Unauthorized). Enter your LM Studio API token in the sidebar or set LM_API_TOKEN.",
            [],
        )
    if not resp.ok:
        return False, f"LM Studio returned HTTP {resp.status_code}: {resp.text}", []

    try:
        data = resp.json()
        models = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
    except ValueError:
        models = []

    if models and target_model not in models:
        return (
            True,
            f"Connected to LM Studio, but '{target_model}' was not listed in /v1/models (available: {', '.join(models)}).",
            models,
        )

    return True, f"Connected to LM Studio ({v1_base}) with model '{target_model}'.", models


def _strip_thinking(text):
    """Remove Qwen3 <think>...</think> reasoning blocks if present."""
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
    max_tokens=None,
    timeout=None,
):
    """
    Sends a prompt to LM Studio's OpenAI-compatible /v1/chat/completions endpoint
    and returns the assistant response text.
    """
    v1_base = _normalize_v1_base(base_url or _LLM_CONFIG["base_url"])
    endpoint = f"{v1_base}/chat/completions"
    active_model = (model or _LLM_CONFIG["model"]).strip()
    headers = _build_headers(api_key)

    active_max_tokens = _LLM_CONFIG["max_tokens"] if max_tokens is None else int(max_tokens)
    ctx_limit = _LLM_CONFIG["context_limit_tokens"]
    memory_tokens = (
        sum(_estimate_tokens(str(m.get("content", ""))) for m in memory)
        if isinstance(memory, list)
        else _estimate_tokens(str(memory or ""))
    )
    max_input_tokens = max(512, ctx_limit - active_max_tokens - 150 - memory_tokens)
    max_prompt_chars = int(max_input_tokens * 2.8)
    safe_prompt = _trim_preserving_ends(str(prompt), max_prompt_chars)

    def _post_chat(user_text, out_tokens):
        messages = []
        if memory:
            if isinstance(memory, list):
                messages.extend(memory)
            else:
                messages.append({"role": "system", "content": str(memory)})
        messages.append({"role": "user", "content": user_text})

        payload = {
            "model": active_model,
            "messages": messages,
            "temperature": _LLM_CONFIG["temperature"] if temperature is None else temperature,
            "max_tokens": out_tokens,
            "stream": False,
        }
        req_timeout = _LLM_CONFIG["timeout"] if timeout is None else timeout

        try:
            return requests.post(endpoint, json=payload, headers=headers, timeout=req_timeout)
        except requests.ConnectionError as exc:
            raise LMStudioError(
                f"Could not connect to LM Studio at {endpoint}. Make sure LM Studio's local server is running."
            ) from exc
        except requests.Timeout as exc:
            raise LMStudioError(
                f"LM Studio request timed out after {req_timeout}s for model '{active_model}'."
            ) from exc
        except requests.RequestException as exc:
            raise LMStudioError(f"LM Studio request failed: {exc}") from exc

    response = _post_chat(safe_prompt, active_max_tokens)

    # If LM Studio still rejects for context length, retry once with tighter trimming
    if response.status_code == 400 and any(
        kw in response.text.lower() for kw in ("context", "n_ctx", "token", "exceed")
    ):
        retry_chars = max(1500, int(len(safe_prompt) * 0.6))
        retry_tokens = min(active_max_tokens, 1024)
        response = _post_chat(_trim_preserving_ends(safe_prompt, retry_chars), retry_tokens)

    if response.status_code == 401:
        raise LMStudioError(
            "LM Studio rejected the request (401 Unauthorized). Provide your LM Studio API token in the sidebar or LM_API_TOKEN."
        )

    if not response.ok:
        try:
            err_msg = response.json().get("error", {}).get("message", response.text)
        except ValueError:
            err_msg = response.text
        raise LMStudioError(f"LM Studio error ({response.status_code}): {err_msg}")

    try:
        result = response.json()
        content = result["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise LMStudioError(f"Unexpected response format from LM Studio: {response.text[:500]}") from exc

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


def relevent_value(long_query, count=15):
    lines = [
        ln.strip().strip('"\'`')
        for ln in _strip_thinking(str(long_query)).splitlines()
        if ln.strip()
    ]
    clean_query = lines[0] if lines else ""
    clean_query = re.sub(r"^(?:search\s*query|query)\s*:\s*", "", clean_query, flags=re.IGNORECASE).strip()
    if not clean_query:
        return {}, {}

    hits = _search_ddgs(clean_query, count=count)
    print("Searching for:", [h.get("title", "") for h in hits])

    values = {}
    html_values = {}
    ordered_results = [None] * len(hits)

    with ThreadPoolExecutor(max_workers=6) as executor:
        future_to_idx = {
            executor.submit(fetch_page, hit["href"]): idx
            for idx, hit in enumerate(hits)
            if hit.get("href")
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                ordered_results[idx] = future.result()
            except Exception:
                ordered_results[idx] = ("", "")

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
        return _fallback_wikipedia_pages(clean_query, count=count)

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


def actual_value(textual_value, schema):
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

    for page_key in textual_value:
        page_text = str(textual_value[page_key])[:max_chars]
        formatted_result = f"{page_text}{instructions}"
        raw_output = consume_llm_api(formatted_result)

        access_value = _extract_dict_from_text(raw_output)
        if access_value is None:
            try:
                repaired = construction_edit(raw_output, schema)
                access_value = _extract_dict_from_text(repaired)
            except LMStudioError:
                raise
            except Exception:
                access_value = None

        if isinstance(access_value, dict):
            yield _normalize_schema_dict(access_value, schema)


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


def verification(value, max_queries=3, on_status=None):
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
        store = relevent_value(q_norm, count=4)[0]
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
