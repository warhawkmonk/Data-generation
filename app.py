import inspect
import json
import os
import threading

import pandas as pd
import streamlit as st
from streamlit_lottie import st_lottie

from data_collector import (
    GenerationJob,
    LLMAPIError,
    _extract_domain,
    actual_value,
    configure_llm,
    consume_llm_api,
    dictionary_formatting,
    relevent_value,
    schema_generator,
    test_llm_connection,
    verification,
)

st.set_page_config(
    page_title="DataGen Studio",
    page_icon=":material/auto_awesome:",
    layout="wide",
)

VIEW_SCHEMA = ":material/view_column: Schema"
VIEW_DATA = ":material/table_chart: Generated data"

EXAMPLE_PROMPTS = [
    "Top 10 electric vehicles with range, price, and battery",
    "Fortune 500 tech companies with CEO, HQ, and revenue",
    "Nobel Prize winners in Physics since 2015 with discovery",
]


@st.cache_data(show_spinner=False)
def _load_lottie(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as animate:
            return json.load(animate)
    except OSError:
        return None


def _has_textual_pages(val) -> bool:
    return isinstance(val, tuple) and len(val) == 2 and bool(val[0])


def _get_secret_setting(key: str, default: str = "") -> str:
    try:
        val = st.secrets.get(key, "")
        if val and str(val).strip():
            return str(val).strip()
        nvidia_sec = st.secrets.get("nvidia", None)
        if nvidia_sec and hasattr(nvidia_sec, "get"):
            nested_key = key.lower().removeprefix("nvidia_")
            nested_val = nvidia_sec.get(nested_key, "") or nvidia_sec.get(key, "")
            if nested_val and str(nested_val).strip():
                return str(nested_val).strip()
    except Exception:
        pass
    env_val = os.getenv(key, "")
    return env_val.strip() if env_val and env_val.strip() else default


def _default_nvidia_api_key() -> str:
    return (
        _get_secret_setting("NVIDIA_API_KEY")
        or _get_secret_setting("OPENAI_API_KEY")
        or ""
    )


def _escape_markdown_text(text: str) -> str:
    return (text or "").replace("$", "\\$")


def _call_with_supported_kwargs(fn, *args, **kwargs):
    target = getattr(fn, "side_effect", None)
    sig_fn = target if callable(target) else fn
    try:
        sig = inspect.signature(sig_fn)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            filtered = kwargs
        else:
            filtered = {k: v for k, v in kwargs.items() if k in params}
    except (TypeError, ValueError):
        filtered = {}
    return fn(*args, **filtered)


def _render_source_card(
    slot,
    title: str,
    text: str,
    index_label: str = "Source",
    is_live: bool = False,
    source_url: str = "",
) -> None:
    clean_text = " ".join((text or "").split())
    preview = clean_text[:900] + ("..." if len(clean_text) > 900 else "")
    is_full = len(text or "") > 500
    word_count = len((text or "").split())
    char_kb = len(text or "") / 1024.0
    domain = _extract_domain(source_url) if source_url else ""

    with slot.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{_escape_markdown_text(title)}**")
            if is_live:
                st.badge("Extracting", icon=":material/bolt:", color="green")
            elif is_full:
                st.badge("Full article", icon=":material/article:", color="blue")
            else:
                st.badge("Web snippet", icon=":material/short_text:", color="orange")

        with st.container(height=185, border=False):
            st.markdown(_escape_markdown_text(preview) or "_No preview text available._")

        caption_parts = [index_label]
        if domain and domain != "web":
            caption_parts.append(domain)
        caption_parts.extend([f"{word_count:,} words", f"{char_kb:.1f} KB"])
        st.caption(" · ".join(caption_parts))


def _handle_web_event_on_job(job: GenerationJob, event: dict) -> None:
    etype = event.get("type", "")
    if etype == "searching":
        q = event.get("query", "")
        job.set_agent_action(f"Searching web for \"{q}\"...")
    elif etype == "hits_found":
        hits = event.get("hits", [])
        with job.lock:
            for hit in hits:
                url = hit.get("url", "")
                title = hit.get("title", "")
                if url and title:
                    job.source_urls[title] = url
        for hit in hits:
            job.upsert_agent_site(
                url=hit.get("url", ""),
                title=hit.get("title", ""),
                status="queued",
                domain=hit.get("domain"),
            )
        job.add_log(
            f"Agent discovered {len(hits)} website(s) to inspect.",
            icon=":material/language:",
        )
    elif etype == "visiting":
        domain = event.get("domain", "web")
        url = event.get("url", "")
        title = event.get("title", "")
        job.set_agent_action(f"Visiting {domain} — downloading page content...")
        job.upsert_agent_site(url=url, title=title, status="visiting", domain=domain)
    elif etype == "fetched":
        domain = event.get("domain", "web")
        url = event.get("url", "")
        title = event.get("title", "")
        status = event.get("status", "saved")
        chars = int(event.get("chars", 0))
        if url and title:
            with job.lock:
                job.source_urls[title] = url
        job.upsert_agent_site(
            url=url,
            title=title,
            status=status,
            chars=chars,
            domain=domain,
        )
        short_title = title[:55] + ("..." if len(title) > 55 else "")
        if status == "saved":
            job.set_agent_action(f"Saved {domain} ({chars / 1024:.1f} KB) for extraction...")
            job.add_log(
                f"Saved {domain} ({chars / 1024:.1f} KB): {short_title}",
                icon=":material/download_done:",
            )
        elif status == "snippet":
            job.add_log(
                f"Saved search snippet from {domain}: {short_title}",
                icon=":material/short_text:",
            )
        else:
            job.add_log(
                f"Skipped {domain} (unreachable or empty).",
                icon=":material/block:",
            )
    elif etype == "wikipedia_fallback":
        job.set_agent_action("Switching to Wikipedia fallback sources...")
        job.add_log(
            "Primary web search returned no readable pages — querying Wikipedia...",
            icon=":material/menu_book:",
        )


def _render_agent_tracker(
    sites: list[dict],
    current_action: str = "",
    height: int = 165,
) -> None:
    if current_action:
        st.markdown(f":material/smart_toy: **Agent:** {_escape_markdown_text(current_action)}")

    if not sites:
        return

    visiting_cnt = sum(1 for s in sites if s.get("status") in ("visiting", "extracting"))
    saved_cnt = sum(1 for s in sites if s.get("status") in ("saved", "extracted"))
    extracted_cnt = sum(1 for s in sites if s.get("status") == "extracted")
    snippet_cnt = sum(1 for s in sites if s.get("status") == "snippet")

    summary_parts = [f"{len(sites)} websites"]
    if visiting_cnt:
        summary_parts.append(f"{visiting_cnt} active")
    if saved_cnt:
        summary_parts.append(f"{saved_cnt} saved")
    if extracted_cnt:
        summary_parts.append(f"{extracted_cnt} extracted")
    if snippet_cnt:
        summary_parts.append(f"{snippet_cnt} snippets")
    st.caption(" · ".join(summary_parts))

    priority = {
        "visiting": 0,
        "extracting": 0,
        "extracted": 1,
        "saved": 2,
        "snippet": 3,
        "queued": 4,
        "skipped": 5,
    }
    ordered_sites = [
        site
        for _, site in sorted(
            enumerate(sites),
            key=lambda pair: (priority.get(pair[1].get("status", "queued"), 6), pair[0]),
        )
    ]

    status_meta = {
        "visiting": ("Visiting", "violet", ":material/sync:"),
        "extracting": ("Reading", "violet", ":material/psychology:"),
        "extracted": ("Saved rows", "green", ":material/save:"),
        "saved": ("Saved page", "blue", ":material/download_done:"),
        "snippet": ("Snippet", "orange", ":material/short_text:"),
        "queued": ("Queued", "gray", ":material/schedule:"),
        "skipped": ("Skipped", "gray", ":material/block:"),
    }

    with st.container(height=height, border=True):
        for site in ordered_sites:
            status = site.get("status", "queued")
            badge_label, badge_color, row_icon = status_meta.get(
                status, ("Queued", "gray", ":material/language:")
            )
            if status == "saved" and site.get("chars", 0) > 0:
                badge_label = f"Saved {site['chars'] / 1024:.1f} KB"
            elif status == "extracted" and site.get("rows", 0) > 0:
                badge_label = f"+{site['rows']} row(s) saved"

            domain = _escape_markdown_text(site.get("domain") or "web")
            raw_title = (site.get("title") or domain).strip()
            short_title = _escape_markdown_text(
                raw_title[:56] + ("..." if len(raw_title) > 56 else "")
            )
            url = (site.get("url") or "").strip()

            with st.container(
                horizontal=True,
                vertical_alignment="center",
                horizontal_alignment="distribute",
            ):
                if url.startswith(("http://", "https://")):
                    safe_url = url.replace(" ", "%20").replace(")", "%29")
                    st.markdown(f"{row_icon} [**{domain}**]({safe_url}) — {short_title}")
                else:
                    st.markdown(f"{row_icon} **{domain}** — {short_title}")
                st.badge(badge_label, color=badge_color)


def _render_activity_status(snap: dict, expanded: bool) -> None:
    has_sites = bool(snap.get("agent_sites")) or bool(snap.get("current_agent_action"))
    if not snap["activity_log"] and not snap["running"] and not has_sites:
        return

    if snap["running"]:
        state = "running"
    elif snap["error"]:
        state = "error"
    else:
        state = "complete"

    stage = snap.get("stage", "idle")
    stage_order = {"searching": 1, "extracting": 2, "autofilling": 3, "complete": 4}
    cur_idx = stage_order.get(stage, 0)

    def _stage_color(step_idx: int) -> str:
        if state == "complete" or cur_idx > step_idx:
            return "green"
        if cur_idx == step_idx and snap["running"]:
            return "violet"
        return "gray"

    def _stage_icon(step_idx: int) -> str:
        if state == "complete" or cur_idx > step_idx:
            return ":material/check_circle:"
        if cur_idx == step_idx and snap["running"]:
            return ":material/sync:"
        return ":material/schedule:"

    with st.status(snap["progress_text"], expanded=expanded, state=state):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge("1. Web grounding", icon=_stage_icon(1), color=_stage_color(1))
            st.badge("2. LLM extraction", icon=_stage_icon(2), color=_stage_color(2))
            st.badge("3. Auto-fill & verify", icon=_stage_icon(3), color=_stage_color(3))

        if has_sites:
            _render_agent_tracker(
                snap.get("agent_sites", []),
                snap.get("current_agent_action", ""),
                height=165,
            )

        if snap["activity_log"]:
            st.caption("Activity timeline")
            with st.container(height=125, border=True):
                for entry in reversed(snap["activity_log"]):
                    st.markdown(
                        f"{entry['icon']} `{entry['time']}` — {_escape_markdown_text(entry['text'])}"
                    )


def _stop_active_job() -> None:
    old_job = condition_capture.get("gen_job")
    if isinstance(old_job, GenerationJob):
        old_job.stop_event.set()
        old_job.set_agent_action("Stopped by user.")
        old_job.add_log("Processing stopped by user.", icon=":material/stop_circle:")
        with old_job.lock:
            old_job.running = False
            old_job.stage = "stopped"
            old_job.live_card = None
            if old_job.progress_pct < 100:
                old_job.progress_text = "Stopped."


def _sync_job_to_session(job: GenerationJob) -> dict:
    snap = job.snapshot()
    if snap["fetched_textual_value"] is not None:
        condition_capture["textual_value"] = snap["fetched_textual_value"]
        if snap["fetched_search_query"]:
            condition_capture["search_query"] = snap["fetched_search_query"]
    if snap.get("source_urls"):
        condition_capture["source_urls"] = snap["source_urls"]
    if snap.get("agent_sites"):
        condition_capture["agent_sites"] = snap["agent_sites"]
    if snap["table_data"]:
        condition_capture["current_append"] = snap["table_data"]
    if snap["completed_schema"]:
        condition_capture["prev_schema"] = snap["completed_schema"]
    return snap


def _worker_auto_fill(
    job: GenerationJob,
    table: dict[str, list[str]],
    base_pct: int = 70,
) -> None:
    if not table:
        return
    cols = list(table.keys())
    num_rows = len(table[cols[0]]) if cols else 0
    incomplete_indices = [
        r for r in range(num_rows) if any(not str(table[c][r]).strip() for c in cols)
    ]
    if not incomplete_indices:
        job.add_log("All extracted cells are already populated.", icon=":material/check_circle:")
        return

    with job.lock:
        job.stage = "autofilling"
    job.add_log(
        f"Found {len(incomplete_indices)} row(s) with empty cells — starting automated web verification.",
        icon=":material/auto_fix_high:",
    )

    for pos, row_idx in enumerate(incomplete_indices):
        if job.stop_event.is_set():
            break

        row_dict = {
            c: ([str(table[c][row_idx]).strip()] if str(table[c][row_idx]).strip() else [])
            for c in cols
        }
        pct = min(
            99,
            base_pct + int(((pos + 1) / max(1, len(incomplete_indices))) * (99 - base_pct)),
        )
        with job.lock:
            job.progress_pct = pct
            job.progress_text = (
                f"Auto-filling missing columns (row {pos + 1}/{len(incomplete_indices)})..."
            )

        def _on_search_status(search_q, missing_cols, r_idx=row_idx):
            known_summary = " · ".join(
                f"{k}: {table[k][r_idx]}" for k in cols if str(table[k][r_idx]).strip()
            )
            job.set_agent_action(
                f"Auto-fill Row {r_idx + 1}: searching \"{search_q}\"..."
            )
            job.add_log(
                f"Row {r_idx + 1}: searching \"{search_q}\" for {', '.join(missing_cols)}",
                icon=":material/search:",
            )
            with job.lock:
                job.live_card = {
                    "title": f"Auto-fill search (Row {r_idx + 1})",
                    "text": (
                        f"Query: {search_q}\n"
                        f"Missing columns: {', '.join(missing_cols)}\n"
                        f"Known record: {known_summary}"
                    ),
                    "index_label": "Automated web verification",
                    "is_live": True,
                }

        verification_result = _call_with_supported_kwargs(
            verification,
            row_dict,
            max_queries=3,
            on_status=_on_search_status,
            on_event=lambda ev: _handle_web_event_on_job(job, ev),
        )
        if job.stop_event.is_set():
            break

        if isinstance(verification_result, dict):
            filled_names = []
            for col_key, col_vals in verification_result.items():
                if col_key in table and col_vals and not str(table[col_key][row_idx]).strip():
                    table[col_key][row_idx] = str(col_vals[0])
                    filled_names.append(col_key)
                elif col_key in table and col_vals:
                    table[col_key][row_idx] = str(col_vals[0])
            if filled_names:
                job.add_log(
                    f"Row {row_idx + 1}: filled {', '.join(filled_names)}.",
                    icon=":material/check_circle:",
                )
            with job.lock:
                job.table_data = {k: list(v) for k, v in table.items()}


def _run_extraction_worker(
    job: GenerationJob,
    prompt: str,
    schema_copy: dict,
    target_count: int,
    textual_value_copy: dict,
    html_page_copy: dict,
    search_page_count: int,
    auto_fill_missing: bool,
) -> None:
    try:
        vals = textual_value_copy
        htmls = html_page_copy
        job.add_log(
            f"Started dataset generation (target: {target_count} rows, {len(schema_copy)} columns).",
            icon=":material/play_arrow:",
        )

        if not vals:
            if job.stop_event.is_set():
                return
            with job.lock:
                job.stage = "searching"
                job.progress_pct = 5
                job.progress_text = "Searching and fetching web insights..."
            job.add_log("Asking LLM for an optimal web search query...", icon=":material/psychology:")

            query_prompt = (
                f"User request: {prompt}\n"
                f"Schema columns: {', '.join(schema_copy.keys())}\n"
                "Provide a short web search query (4 to 8 words) to find factual data for this request. "
                "Output ONLY the search query."
            )
            search_component = consume_llm_api(query_prompt).strip() or prompt
            active_query = search_component
            job.set_agent_action(f"Searching websites for \"{active_query}\"...")
            job.add_log(
                f"Searching the web for \"{active_query}\" (up to {search_page_count} pages)...",
                icon=":material/travel_explore:",
            )
            vals, htmls = _call_with_supported_kwargs(
                relevent_value,
                search_component,
                search_page_count,
                on_event=lambda ev: _handle_web_event_on_job(job, ev),
                stop_event=job.stop_event,
            )
            if not vals and prompt.strip() and search_component != prompt:
                active_query = prompt
                job.set_agent_action(f"Retrying search for \"{active_query}\"...")
                job.add_log(
                    f"Retrying web search with original prompt: \"{active_query}\"...",
                    icon=":material/refresh:",
                )
                vals, htmls = _call_with_supported_kwargs(
                    relevent_value,
                    prompt,
                    search_page_count,
                    on_event=lambda ev: _handle_web_event_on_job(job, ev),
                    stop_event=job.stop_event,
                )

            if not vals:
                job.add_log("No web pages were returned for this query.", icon=":material/warning:")
                with job.lock:
                    job.error = (
                        "No web pages were fetched for this query. "
                        "Try rephrasing your prompt or clicking Refresh web search."
                    )
                    job.stage = "error"
                    job.progress_pct = 0
                    job.progress_text = "No web sources found."
                    job.live_card = None
                    job.running = False
                return

            full_cnt = sum(1 for v in vals.values() if len(v) > 500)
            job.add_log(
                f"Fetched {len(vals)} web sources ({full_cnt} full articles).",
                icon=":material/check_circle:",
            )
            with job.lock:
                job.fetched_textual_value = (vals, htmls)
                job.fetched_search_query = active_query
        else:
            job.add_log(
                f"Using {len(vals)} fetched web sources for structured extraction.",
                icon=":material/travel_explore:",
            )

        with job.lock:
            job.stage = "extracting"
            job.progress_pct = max(job.progress_pct, 8)
            job.progress_text = "Starting LLM extraction from web sources..."

        local_table: dict[str, list[str]] = {}
        smart_append: list[dict[str, list[str]]] = []

        def _on_page_start(idx: int, total: int, page_key: str) -> None:
            if job.stop_event.is_set():
                return
            short_title = page_key[:60] + ("..." if len(page_key) > 60 else "")
            page_url = job.source_urls.get(page_key, "")
            domain = _extract_domain(page_url) if page_url else short_title
            job.set_agent_action(f"Reading {domain} — extracting structured rows...")
            job.upsert_agent_site(
                url=page_url,
                title=page_key,
                status="extracting",
                chars=len(str(vals.get(page_key, ""))),
            )
            job.add_log(
                f"Source {idx + 1}/{total} ({domain}): extracting rows from \"{short_title}\"...",
                icon=":material/psychology:",
            )
            with job.lock:
                job.progress_text = f"Reading source {idx + 1}/{total}: {short_title}"
                job.live_card = {
                    "title": page_key,
                    "text": vals.get(page_key, ""),
                    "index_label": f"Processing source {idx + 1} of {total}",
                    "is_live": True,
                }

        def _on_page_result(idx: int, total: int, page_key: str, row_count: int, repaired: bool) -> None:
            if job.stop_event.is_set():
                return
            page_url = job.source_urls.get(page_key, "")
            domain = _extract_domain(page_url) if page_url else page_key[:40]
            page_chars = len(str(vals.get(page_key, "")))
            if repaired:
                job.add_log(
                    f"Source {idx + 1}/{total}: repaired malformed JSON from model output.",
                    icon=":material/build:",
                )
            if row_count > 0:
                job.upsert_agent_site(
                    url=page_url,
                    title=page_key,
                    status="extracted",
                    chars=page_chars,
                    rows=row_count,
                )
                job.set_agent_action(f"Saving {row_count} row(s) extracted from {domain}...")
                job.add_log(
                    f"Saved {row_count} row(s) from {domain} to dataset.",
                    icon=":material/save:",
                )
            else:
                fallback_status = "saved" if page_chars > 500 else "snippet"
                job.upsert_agent_site(
                    url=page_url,
                    title=page_key,
                    status=fallback_status,
                    chars=page_chars,
                )
                job.add_log(
                    f"Source {idx + 1}/{total} ({domain}): no matching rows found; moving to next source.",
                    icon=":material/info:",
                )

        for store in _call_with_supported_kwargs(
            actual_value,
            vals,
            schema_copy,
            on_page_start=_on_page_start,
            on_page_result=_on_page_result,
        ):
            if job.stop_event.is_set():
                break

            raw_dict = dictionary_formatting(store)
            max_items = max((len(v) for v in raw_dict.values()), default=0)

            for row_idx in range(max_items):
                row_dict = {
                    k: (
                        [raw_dict[k][row_idx]]
                        if row_idx < len(raw_dict[k]) and raw_dict[k][row_idx]
                        else []
                    )
                    for k in raw_dict
                }
                if not any(len(v) > 0 for v in row_dict.values()):
                    continue
                smart_append.append(row_dict)
                for keys in row_dict:
                    col_k = str(keys)
                    if col_k not in local_table:
                        local_table[col_k] = []
                    val_str = str(row_dict[keys][0]) if row_dict[keys] else ""
                    local_table[col_k].append(val_str)

                first_col = next(iter(local_table))
                if len(local_table[first_col]) >= target_count:
                    break

            if local_table:
                first_col = next(iter(local_table))
                current_rows = len(local_table[first_col])
                max_extract_pct = 70 if auto_fill_missing else 99
                pct = min(
                    max_extract_pct,
                    max(1, int((current_rows / max(1, target_count)) * max_extract_pct)),
                )
                with job.lock:
                    job.table_data = {k: list(v) for k, v in local_table.items()}
                    job.progress_pct = pct
                    job.progress_text = f"Saving dataset ({current_rows}/{target_count} rows)..."
                if current_rows >= target_count:
                    job.add_log(
                        f"Reached target of {target_count} saved rows.",
                        icon=":material/flag:",
                    )
                    break

        if smart_append and not job.stop_event.is_set():
            smart_append.sort(
                key=lambda r: sum(1 for v in r.values() if len(v) > 0),
                reverse=True,
            )
            sorted_table: dict[str, list[str]] = {}
            for row_dict in smart_append:
                for col_key in row_dict:
                    col_k = str(col_key)
                    if col_k not in sorted_table:
                        sorted_table[col_k] = []
                    val_str = str(row_dict[col_key][0]) if row_dict[col_key] else ""
                    sorted_table[col_k].append(val_str)

            job.add_log(
                f"Sorted {len(smart_append)} rows by column completeness.",
                icon=":material/sort:",
            )
            with job.lock:
                job.table_data = {k: list(v) for k, v in sorted_table.items()}

            if auto_fill_missing:
                _worker_auto_fill(job, sorted_table, base_pct=70)

        with job.lock:
            if not job.stop_event.is_set():
                job.completed_schema = {k: list(v) for k, v in schema_copy.items()}
                job.stage = "complete"
                job.progress_pct = 100
                final_rows = len(next(iter(job.table_data.values()))) if job.table_data else 0
                job.progress_text = f"Operation completed ({final_rows} rows saved)."
                job.current_agent_action = (
                    f"Completed — saved {final_rows} row(s) across {len(job.agent_sites)} web source(s)."
                )
            else:
                job.stage = "stopped"
                job.progress_text = "Processing stopped."
                job.current_agent_action = "Stopped by user."
            job.live_card = None
            job.running = False
        if not job.stop_event.is_set():
            job.add_log("Dataset generation complete!", icon=":material/task_alt:")
    except LLMAPIError as exc:
        job.add_log(f"LLM API error: {exc}", icon=":material/error:")
        with job.lock:
            job.error = str(exc)
            job.stage = "error"
            job.live_card = None
            job.running = False
    except Exception as exc:
        job.add_log(f"Unexpected error: {exc}", icon=":material/error:")
        with job.lock:
            job.error = f"Unexpected error during generation: {exc}"
            job.stage = "error"
            job.live_card = None
            job.running = False


def _run_autofill_worker(
    job: GenerationJob,
    table_copy: dict[str, list[str]],
    schema_copy: dict,
) -> None:
    try:
        with job.lock:
            job.stage = "autofilling"
        _worker_auto_fill(job, table_copy, base_pct=10)
        with job.lock:
            if not job.stop_event.is_set():
                job.completed_schema = {k: list(v) for k, v in schema_copy.items()}
                job.stage = "complete"
                job.progress_pct = 100
                job.progress_text = "Auto-fill completed."
            else:
                job.stage = "stopped"
                job.progress_text = "Auto-fill stopped."
            job.live_card = None
            job.running = False
        if not job.stop_event.is_set():
            job.add_log("Auto-fill completed!", icon=":material/task_alt:")
    except LLMAPIError as exc:
        job.add_log(f"LLM API error: {exc}", icon=":material/error:")
        with job.lock:
            job.error = str(exc)
            job.stage = "error"
            job.live_card = None
            job.running = False
    except Exception as exc:
        job.add_log(f"Unexpected error: {exc}", icon=":material/error:")
        with job.lock:
            job.error = f"Unexpected error during auto-fill: {exc}"
            job.stage = "error"
            job.live_card = None
            job.running = False


def _start_generation_job(
    target_count: int,
    search_page_count: int,
    auto_fill_missing: bool,
) -> None:
    _stop_active_job()

    job = GenerationJob()
    schema_copy = {k: list(v) for k, v in condition_capture["schema"].items()}
    if _has_textual_pages(condition_capture["textual_value"]):
        vals, htmls = condition_capture["textual_value"]
        vals_copy = dict(vals)
        htmls_copy = dict(htmls)
    else:
        vals_copy, htmls_copy = {}, {}

    job.running = True
    job.progress_pct = 1
    job.progress_text = "Starting extraction..."
    job.table_data = {}
    job.source_urls = dict(condition_capture.get("source_urls", {}))
    job.agent_sites = [dict(s) for s in condition_capture.get("agent_sites", [])]
    condition_capture["current_append"] = {}
    condition_capture["gen_job"] = job

    worker = threading.Thread(
        target=_run_extraction_worker,
        args=(
            job,
            condition_capture["prompt"],
            schema_copy,
            int(target_count),
            vals_copy,
            htmls_copy,
            int(search_page_count),
            bool(auto_fill_missing),
        ),
        daemon=True,
    )
    job.thread = worker
    worker.start()


def _start_autofill_job() -> None:
    _stop_active_job()

    table_copy = {k: list(v) for k, v in condition_capture["current_append"].items()}
    schema_copy = {k: list(v) for k, v in condition_capture["schema"].items()}
    job = GenerationJob()
    job.running = True
    job.progress_pct = 10
    job.progress_text = "Starting auto-fill search..."
    job.table_data = {k: list(v) for k, v in table_copy.items()}
    condition_capture["gen_job"] = job

    worker = threading.Thread(
        target=_run_autofill_worker,
        args=(job, table_copy, schema_copy),
        daemon=True,
    )
    job.thread = worker
    worker.start()


def _reset_workspace() -> None:
    _stop_active_job()
    condition_capture["gen_job"] = GenerationJob()
    condition_capture["schema"] = {}
    condition_capture["base_schema_cols"] = []
    condition_capture["prev_schema"] = {}
    condition_capture["textual_value"] = {}
    condition_capture["source_urls"] = {}
    condition_capture["agent_sites"] = []
    condition_capture["current_append"] = {}
    condition_capture["search_query"] = ""
    condition_capture["count"] = 0
    condition_capture["workspace_view"] = VIEW_SCHEMA


def _apply_prompt(new_prompt: str) -> None:
    cleaned = (new_prompt or "").strip()
    condition_capture["prompt"] = cleaned
    if not cleaned:
        _reset_workspace()
        st.rerun()
        return

    _stop_active_job()
    with st.spinner("Generating CSV schema..."):
        new_schema = schema_generator(cleaned)
    for bad_key in ("None", None):
        new_schema.pop(bad_key, None)

    condition_capture["gen_job"] = GenerationJob()
    condition_capture["schema"] = new_schema
    condition_capture["base_schema_cols"] = list(new_schema.keys())
    condition_capture["prev_schema"] = {}
    condition_capture["textual_value"] = {}
    condition_capture["source_urls"] = {}
    condition_capture["agent_sites"] = []
    condition_capture["current_append"] = {}
    condition_capture["search_query"] = ""
    condition_capture["count"] = 0
    condition_capture["workspace_view"] = VIEW_SCHEMA
    st.rerun()


condition_capture = st.session_state
condition_capture.setdefault("schema", {})
condition_capture.setdefault("base_schema_cols", list(condition_capture["schema"].keys()))
condition_capture.setdefault("prompt", "")
condition_capture.setdefault("count", 0)
condition_capture.setdefault("saved_target_rows", 10)
condition_capture.setdefault("prev_schema", {})
condition_capture.setdefault("textual_value", {})
condition_capture.setdefault("source_urls", {})
condition_capture.setdefault("agent_sites", [])
condition_capture.setdefault("current_append", {})
condition_capture.setdefault("search_query", "")
condition_capture.setdefault("workspace_view", VIEW_SCHEMA)
if not isinstance(condition_capture.get("gen_job"), GenerationJob):
    condition_capture["gen_job"] = GenerationJob()

if condition_capture.pop("switch_to_data_view", False):
    condition_capture["workspace_view"] = VIEW_DATA


with st.sidebar:
    st.markdown("### :material/tune: Studio settings")

    with st.container(border=True):
        st.caption("NVIDIA NIM endpoint")
        lm_base_url = st.text_input(
            "Base URL",
            value=_get_secret_setting("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
            key="lm_base_url",
        )
        lm_model = st.text_input(
            "Model",
            value=_get_secret_setting("NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
            key="lm_model",
        )
        configured_secret_key = _default_nvidia_api_key()
        if configured_secret_key:
            st.badge("API key loaded from secrets", icon=":material/verified_user:", color="green")
            lm_api_key_input = st.text_input(
                "Override API key (optional)",
                value="",
                type="password",
                placeholder="Using configured Streamlit secret",
                help="Leave blank to use NVIDIA_API_KEY from Streamlit Secrets / environment.",
                key="lm_api_key",
            )
        else:
            st.badge("API key required", icon=":material/key:", color="orange")
            lm_api_key_input = st.text_input(
                "NVIDIA API key",
                value="",
                type="password",
                placeholder="nvapi-...",
                help="Add NVIDIA_API_KEY in Streamlit Cloud App Settings -> Secrets or enter it here.",
                key="lm_api_key",
            )
        effective_api_key = lm_api_key_input.strip() or configured_secret_key
        if st.button("Test connection", icon=":material/cable:", width="stretch", key="test_conn_btn"):
            ok, msg, _ = test_llm_connection(lm_base_url, lm_model, effective_api_key)
            if ok:
                st.success(msg, icon=":material/check_circle:")
            else:
                st.error(msg, icon=":material/error:")

    with st.expander("Search & model parameters", icon=":material/sliders:", expanded=False):
        search_page_count = st.slider(
            "Web pages to fetch",
            min_value=3,
            max_value=50,
            value=15,
            key="search_page_count",
        )
        context_limit_tokens = st.number_input(
            "Model context limit (tokens)",
            min_value=2048,
            max_value=131072,
            value=int(os.getenv("NVIDIA_CONTEXT_LIMIT", "65536")),
            step=1024,
            key="context_limit_tokens",
        )
        max_output_tokens = st.slider(
            "Max output tokens",
            min_value=512,
            max_value=16384,
            value=int(os.getenv("NVIDIA_MAX_TOKENS", "16384")),
            step=512,
            key="max_output_tokens",
        )
        max_context_chars = st.slider(
            "Max chars per page",
            min_value=1500,
            max_value=40000,
            value=int(os.getenv("NVIDIA_MAX_CONTEXT_CHARS", "24000")),
            step=500,
            help="Automatically capped to stay within the model's token context limit.",
            key="max_context_chars",
        )
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.5,
            value=float(os.getenv("NVIDIA_TEMPERATURE", "1.0")),
            step=0.05,
            key="llm_temperature",
        )
        top_p = st.slider(
            "Top-p",
            min_value=0.1,
            max_value=1.0,
            value=float(os.getenv("NVIDIA_TOP_P", "0.95")),
            step=0.05,
            key="llm_top_p",
        )

    enable_thinking = st.toggle(
        "Enable thinking",
        value=True,
        help="Uses Nemotron reasoning mode (thinking tokens are stripped from dataset outputs).",
        key="enable_thinking",
    )

    auto_fill_missing = st.toggle(
        "Auto-fill empty columns",
        value=True,
        help="Automatically searches the web when any generated row has empty columns.",
        key="auto_fill_missing",
    )

    configure_llm(
        base_url=lm_base_url,
        model=lm_model,
        api_key=effective_api_key,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_output_tokens,
        max_context_chars=max_context_chars,
        context_limit_tokens=context_limit_tokens,
        enable_thinking=enable_thinking,
    )

    st.caption("Powered by NVIDIA NIM via OpenAI SDK.")


def _fetch_web_insights():
    live_sites: list[dict] = []
    live_source_urls: dict[str, str] = {}
    live_state = {"action": "Generating web search query..."}

    with st.status("Agent searching websites in real time...", expanded=True) as fetch_status:
        agent_slot = st.empty()

        def _redraw_agent():
            with agent_slot.container():
                _render_agent_tracker(live_sites, live_state["action"], height=190)

        def _upsert_local_site(
            url: str,
            title: str,
            status: str,
            chars: int = 0,
            domain: str | None = None,
        ):
            dom = domain or _extract_domain(url)
            clean_title = (title or url or dom or "Web source").strip()
            for item in live_sites:
                if (url and item.get("url") == url) or item.get("title") == clean_title:
                    item["status"] = status
                    if url:
                        item["url"] = url
                    if dom and dom != "web":
                        item["domain"] = dom
                    if chars:
                        item["chars"] = chars
                    return
            live_sites.append(
                {
                    "url": url or "",
                    "domain": dom,
                    "title": clean_title,
                    "status": status,
                    "chars": chars,
                    "rows": 0,
                }
            )

        def _on_web_event(event: dict):
            etype = event.get("type", "")
            if etype == "searching":
                live_state["action"] = f"Searching web for \"{event.get('query', '')}\"..."
                fetch_status.update(
                    label=f"Agent searching web for \"{event.get('query', '')}\"...",
                    state="running",
                )
            elif etype == "hits_found":
                hits = event.get("hits", [])
                for hit in hits:
                    u = hit.get("url", "")
                    t = hit.get("title", "")
                    if u and t:
                        live_source_urls[t] = u
                    _upsert_local_site(u, t, "queued", domain=hit.get("domain"))
                live_state["action"] = f"Discovered {len(hits)} website(s) — starting parallel visit..."
            elif etype == "visiting":
                dom = event.get("domain", "web")
                _upsert_local_site(
                    event.get("url", ""),
                    event.get("title", ""),
                    "visiting",
                    domain=dom,
                )
                live_state["action"] = f"Visiting {dom} — downloading page content..."
            elif etype == "fetched":
                dom = event.get("domain", "web")
                u = event.get("url", "")
                t = event.get("title", "")
                st_val = event.get("status", "saved")
                chars = int(event.get("chars", 0))
                if u and t:
                    live_source_urls[t] = u
                _upsert_local_site(u, t, st_val, chars=chars, domain=dom)
                if st_val == "saved":
                    live_state["action"] = f"Saved {dom} ({chars / 1024:.1f} KB) to grounding cache..."
                elif st_val == "snippet":
                    live_state["action"] = f"Saved search snippet from {dom}..."
            elif etype == "wikipedia_fallback":
                live_state["action"] = "Querying Wikipedia fallback sources..."
            _redraw_agent()

        _redraw_agent()
        query_prompt = (
            f"User request: {condition_capture['prompt']}\n"
            f"Schema columns: {', '.join(condition_capture['schema'].keys())}\n"
            "Provide a short web search query (4 to 8 words) to find factual data for this request. "
            "Output ONLY the search query."
        )
        search_component = consume_llm_api(query_prompt).strip()
        if not search_component:
            search_component = condition_capture["prompt"]
        active_query = search_component

        vals, htmls = _call_with_supported_kwargs(
            relevent_value,
            search_component,
            search_page_count,
            on_event=_on_web_event,
        )
        if (
            not vals
            and condition_capture["prompt"].strip()
            and search_component != condition_capture["prompt"]
        ):
            active_query = condition_capture["prompt"]
            live_state["action"] = f"Retrying web search with \"{active_query}\"..."
            _redraw_agent()
            vals, htmls = _call_with_supported_kwargs(
                relevent_value,
                condition_capture["prompt"],
                search_page_count,
                on_event=_on_web_event,
            )

        if vals:
            live_state["action"] = f"Saved {len(vals)} web source(s) ready for extraction."
            _redraw_agent()
            fetch_status.update(
                label=f"Agent saved {len(vals)} web sources for grounding",
                state="complete",
                expanded=False,
            )
        else:
            live_state["action"] = "No readable web sources found."
            _redraw_agent()
            fetch_status.update(
                label="Agent found no readable web sources",
                state="error",
                expanded=True,
            )

    condition_capture["search_query"] = active_query
    if live_source_urls:
        condition_capture["source_urls"] = live_source_urls
    if live_sites:
        condition_capture["agent_sites"] = live_sites
    if vals:
        condition_capture["textual_value"] = (vals, htmls)
    return vals, htmls


# Top header bar
header_left, header_right = st.columns([3, 1.4], vertical_alignment="center")
with header_left:
    st.title("DataGen Studio", icon=":material/auto_awesome:")
    st.caption("Web-grounded dataset generation powered by NVIDIA NIM")
with header_right:
    with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
        st.badge(lm_model or "No model set", icon=":material/smart_toy:", color="violet")
        if len(condition_capture["schema"]) > 0:
            if st.button("New dataset", icon=":material/restart_alt:", key="reset_workspace_btn"):
                condition_capture["prompt"] = ""
                _reset_workspace()
                st.rerun()


schema = condition_capture["schema"]

# Empty / welcome state
if len(schema) == 0:
    st.space("small")
    hero_left, hero_right = st.columns([1.45, 1], vertical_alignment="center", gap="large")

    with hero_left:
        st.header("Generate realistic datasets grounded in live web data")
        st.markdown(
            "Describe the dataset you want in plain English. DataGen Studio creates an editable "
            "CSV schema, gathers real web sources to reduce hallucination, and fills missing cells automatically."
        )

        with st.form("welcome_prompt_form", border=True):
            prompt_input = st.text_input(
                "Describe your dataset",
                value=condition_capture["prompt"],
                placeholder="e.g., Top 15 electric vehicles with range, price, and battery capacity",
                key="welcome_prompt_input",
            )
            with st.container(
                horizontal=True,
                vertical_alignment="center",
                horizontal_alignment="distribute",
            ):
                st.caption("Press Enter or click Generate schema to begin")
                submitted = st.form_submit_button(
                    "Generate schema",
                    type="primary",
                    icon=":material/arrow_forward:",
                )

        if submitted:
            if not prompt_input.strip():
                st.warning("Enter a dataset prompt first.", icon=":material/info:")
            else:
                try:
                    _apply_prompt(prompt_input)
                except LLMAPIError as exc:
                    st.error(str(exc), title="LLM API error", icon=":material/error:")

        st.caption("Or try an example prompt:")
        chosen_example = st.pills(
            "Example prompts",
            EXAMPLE_PROMPTS,
            label_visibility="collapsed",
            key="example_prompt_pills",
        )
        if chosen_example:
            try:
                _apply_prompt(chosen_example)
            except LLMAPIError as exc:
                st.error(str(exc), title="LLM API error", icon=":material/error:")

    with hero_right:
        rocket_lottie = _load_lottie("animation/Data_rocket.json")
        with st.container(border=True):
            if rocket_lottie:
                st_lottie(rocket_lottie, height=270, key="welcome_rocket_lottie")
            else:
                st.markdown("Ready for launch")

    st.space("small")
    step_cols = st.columns(3, gap="medium")
    steps = [
        (
            ":material/edit_note: 1. Define your schema",
            "Enter any topic to auto-generate column headers, then add, rename, or remove columns.",
        ),
        (
            ":material/travel_explore: 2. Ground with web insights",
            "Searches and extracts live web articles and snippets so outputs stay accurate.",
        ),
        (
            ":material/auto_fix_high: 3. Extract & auto-fill",
            "Streams structured rows into a table, auto-fills empty cells, and exports clean CSV.",
        ),
    ]
    for col, (step_title, step_desc) in zip(step_cols, steps):
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{step_title}**")
            st.caption(step_desc)

# Active workspace state
else:
    job: GenerationJob = condition_capture["gen_job"]
    job_snap = _sync_job_to_session(job)

    with st.container(border=True):
        with st.form("workspace_prompt_form", border=False):
            p_col1, p_col2 = st.columns([4.5, 1], vertical_alignment="bottom")
            with p_col1:
                updated_prompt = st.text_input(
                    "Active dataset prompt",
                    value=condition_capture["prompt"],
                    placeholder="Describe the dataset you want to generate...",
                    key="workspace_prompt_input",
                )
            with p_col2:
                prompt_submitted = st.form_submit_button(
                    "Update schema",
                    icon=":material/refresh:",
                    width="stretch",
                )

        if prompt_submitted:
            try:
                _apply_prompt(updated_prompt)
            except LLMAPIError as exc:
                st.error(str(exc), title="LLM API error", icon=":material/error:")

    textual_value = {}
    html_page = {}

    left_col, right_col = st.columns([1.3, 1], gap="large")

    with right_col:
        if not _has_textual_pages(condition_capture["textual_value"]) and not job_snap["running"]:
            try:
                _fetch_web_insights()
            except LLMAPIError as exc:
                st.error(str(exc), title="LLM API error", icon=":material/error:")

        if _has_textual_pages(condition_capture["textual_value"]):
            textual_value, html_page = condition_capture["textual_value"]
        else:
            textual_value, html_page = {}, {}

        with st.container(border=True):
            total_sources = len(textual_value)
            full_pages_count = sum(1 for v in textual_value.values() if len(v) > 500)
            total_kb = sum(len(v) for v in textual_value.values()) / 1024.0

            with st.container(
                horizontal=True,
                vertical_alignment="center",
                horizontal_alignment="distribute",
            ):
                st.subheader("Web insights", icon=":material/travel_explore:", width="content")
                if total_sources > 0:
                    st.badge(
                        f"{total_sources} sources ready",
                        icon=":material/check_circle:",
                        color="green",
                    )
                else:
                    st.badge("No sources", icon=":material/warning:", color="orange")

            st.caption("Live web grounding for reduced hallucination")

            if condition_capture["search_query"]:
                st.markdown(f":material/search: **Query:** `{condition_capture['search_query']}`")

            m1, m2, m3 = st.columns(3)
            m1.metric("Sources", total_sources, border=True, height="stretch")
            m2.metric("Full articles", full_pages_count, border=True, height="stretch")
            m3.metric("Context", f"{total_kb:.1f} KB", border=True, height="stretch")

            if st.button(
                "Refresh web search",
                icon=":material/refresh:",
                width="stretch",
                disabled=job_snap["running"],
                key="refresh_search_btn",
            ):
                condition_capture["textual_value"] = {}
                try:
                    _fetch_web_insights()
                    st.rerun()
                except LLMAPIError as exc:
                    st.error(str(exc), title="LLM API error", icon=":material/error:")

            if job_snap["running"]:

                @st.fragment(run_every=0.7)
                def _live_insights_status() -> None:
                    snap = _sync_job_to_session(job)
                    st.progress(snap["progress_pct"], text=snap["progress_text"])
                    if snap["live_card"]:
                        card_slot = st.empty()
                        _render_source_card(
                            card_slot,
                            snap["live_card"]["title"],
                            snap["live_card"]["text"],
                            index_label=snap["live_card"]["index_label"],
                            is_live=True,
                        )
                    if not snap["running"]:
                        st.rerun()

                _live_insights_status()
            else:
                st.progress(job_snap["progress_pct"], text=job_snap["progress_text"])
                if job_snap["error"]:
                    st.error(job_snap["error"], title="LLM API error", icon=":material/error:")

                if textual_value:
                    source_titles = list(textual_value.keys())
                    selected_idx = st.selectbox(
                        "Preview fetched source",
                        options=range(len(source_titles)),
                        format_func=lambda i: f"{i + 1}. {source_titles[i][:70]}",
                        key="source_preview_select",
                    )
                    sel_title = source_titles[selected_idx]
                    card_slot = st.empty()
                    _render_source_card(
                        card_slot,
                        sel_title,
                        textual_value[sel_title],
                        index_label=f"Source {selected_idx + 1} of {len(source_titles)}",
                        source_url=condition_capture["source_urls"].get(sel_title, ""),
                    )
                else:
                    st.info(
                        "No web sources loaded yet. Click **Refresh web search** or update your prompt.",
                        icon=":material/info:",
                    )

    with left_col:
        active_view = st.segmented_control(
            "Workspace view",
            [VIEW_SCHEMA, VIEW_DATA],
            required=True,
            label_visibility="collapsed",
            key="workspace_view",
        )

        # Keep base_schema_cols synced when schema_editor is unmounted
        if active_view != VIEW_SCHEMA:
            condition_capture["base_schema_cols"] = list(condition_capture["schema"].keys())

        if active_view == VIEW_SCHEMA:
            for bad_key in ("None", None):
                schema.pop(bad_key, None)
                condition_capture["schema"].pop(bad_key, None)

            if job_snap["running"]:

                @st.fragment(run_every=0.7)
                def _live_schema_banner() -> None:
                    snap = _sync_job_to_session(job)
                    with st.container(border=True):
                        with st.container(
                            horizontal=True,
                            vertical_alignment="center",
                            horizontal_alignment="distribute",
                        ):
                            st.markdown(
                                f":material/sync: **Background job running:** {_escape_markdown_text(snap['progress_text'])}"
                            )
                            with st.container(horizontal=True, vertical_alignment="center"):
                                if st.button(
                                    "View live activity",
                                    icon=":material/visibility:",
                                    key="view_activity_schema_btn",
                                ):
                                    condition_capture["switch_to_data_view"] = True
                                    st.rerun()
                                if st.button(
                                    "Stop",
                                    icon=":material/stop_circle:",
                                    key="stop_job_schema_btn",
                                ):
                                    _stop_active_job()
                                    st.rerun()
                    if not snap["running"]:
                        st.rerun()

                _live_schema_banner()

            with st.container(border=True):
                st.subheader("Schema configuration", icon=":material/view_column:")
                st.caption("Edit column names, add new fields, or remove columns before generating.")

                schema_col1, schema_col2 = st.columns([1.35, 1], gap="medium")
                with schema_col1:
                    base_cols = condition_capture["base_schema_cols"] or [str(col) for col in schema]
                    schema_df = pd.DataFrame({"Column name": [str(col) for col in base_cols]})
                    edited_df = st.data_editor(
                        schema_df,
                        column_config={
                            "Column name": st.column_config.TextColumn(
                                "Column name",
                                help="Edit, add, or delete columns in your CSV schema.",
                                required=True,
                            )
                        },
                        hide_index=True,
                        width="stretch",
                        num_rows="dynamic",
                        height=280,
                        alt="Editable CSV schema columns",
                        key="schema_editor",
                    )
                    updated_cols = {}
                    for col_name in edited_df["Column name"]:
                        if pd.notna(col_name) and str(col_name).strip():
                            clean_name = str(col_name).strip()
                            updated_cols[clean_name] = condition_capture["schema"].get(clean_name, [])
                    condition_capture["schema"] = updated_cols
                    schema = updated_cols

                with schema_col2:
                    target_rows = st.number_input(
                        "Target rows",
                        min_value=1,
                        max_value=1000,
                        value=int(condition_capture["saved_target_rows"]),
                        step=1,
                        key="target_rows_input",
                    )
                    condition_capture["saved_target_rows"] = int(target_rows)
                    start_clicked = st.button(
                        "Start processing",
                        type="primary",
                        icon=":material/play_arrow:",
                        width="stretch",
                        disabled=len(schema) == 0 or job_snap["running"],
                        key="start_processing_schema_btn",
                    )
                    if start_clicked:
                        condition_capture["base_schema_cols"] = list(schema.keys())
                        condition_capture["count"] = int(target_rows)
                        _start_generation_job(
                            target_count=int(target_rows),
                            search_page_count=search_page_count,
                            auto_fill_missing=auto_fill_missing,
                        )
                        condition_capture["switch_to_data_view"] = True
                        st.rerun()

                    edit_lottie = _load_lottie("animation/edit_file.json")
                    if edit_lottie:
                        st_lottie(edit_lottie, height=180, key="schema_edit_lottie")

        else:
            with st.container(border=True):
                st.subheader("Generated dataset", icon=":material/table_chart:")

                if job_snap["running"]:

                    @st.fragment(run_every=0.7)
                    def _live_dataset_panel() -> None:
                        snap = _sync_job_to_session(job)

                        with st.container(
                            horizontal=True,
                            vertical_alignment="center",
                            horizontal_alignment="distribute",
                        ):
                            st.caption(f":material/sync: {snap['progress_text']}")
                            if st.button(
                                "Stop processing",
                                icon=":material/stop_circle:",
                                key="stop_job_data_btn",
                            ):
                                _stop_active_job()
                                st.rerun()

                        _render_activity_status(snap, expanded=True)

                        if snap["table_data"]:
                            df_live = pd.DataFrame(snap["table_data"])
                            total_rows, total_cols = df_live.shape
                            s1, s2, s3 = st.columns(3)
                            s1.metric("Rows saved", total_rows, border=True, height="stretch")
                            s2.metric("Columns", total_cols, border=True, height="stretch")
                            s3.metric(
                                "Progress",
                                f"{snap['progress_pct']}%",
                                border=True,
                                height="stretch",
                            )
                            st.dataframe(
                                df_live,
                                width="stretch",
                                hide_index=True,
                                alt="Live generated dataset preview",
                            )
                        else:
                            with st.skeleton(height=200):
                                pass
                            st.caption("Waiting for the first rows from the LLM...")

                        if not snap["running"]:
                            st.rerun()

                    _live_dataset_panel()

                elif condition_capture["current_append"]:
                    table_data = condition_capture["current_append"]
                    df_result = pd.DataFrame(table_data)
                    total_rows, total_cols = df_result.shape
                    total_cells = max(1, total_rows * total_cols)
                    empty_cells = sum(
                        1
                        for col_vals in table_data.values()
                        for cell in col_vals
                        if not str(cell).strip()
                    )
                    completeness_pct = ((total_cells - empty_cells) / total_cells) * 100.0

                    _render_activity_status(
                        job_snap,
                        expanded=bool(job_snap["error"] or job_snap["stage"] == "stopped"),
                    )

                    s1, s2, s3 = st.columns(3)
                    s1.metric("Rows", total_rows, border=True, height="stretch")
                    s2.metric("Columns", total_cols, border=True, height="stretch")
                    s3.metric("Completeness", f"{completeness_pct:.0f}%", border=True, height="stretch")

                    st.dataframe(
                        df_result,
                        width="stretch",
                        hide_index=True,
                        alt="Generated dataset preview",
                    )

                    schema_changed = (
                        bool(condition_capture["prev_schema"])
                        and condition_capture["prev_schema"] != condition_capture["schema"]
                    )
                    if schema_changed:
                        st.info(
                            "Schema changed since this dataset was generated. Click **Regenerate dataset** to apply the updated columns.",
                            icon=":material/info:",
                        )

                    action_c1, action_c2 = st.columns(2)
                    with action_c1:
                        csv_bytes = df_result.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="Download CSV",
                            data=csv_bytes,
                            file_name="generated_data.csv",
                            mime="text/csv",
                            type="primary",
                            icon=":material/download:",
                            width="stretch",
                            key="download_csv_btn",
                        )
                    with action_c2:
                        if empty_cells > 0 and not schema_changed:
                            if st.button(
                                f"Fill {empty_cells} empty cell(s)",
                                icon=":material/travel_explore:",
                                width="stretch",
                                key="fill_empty_cells_btn",
                            ):
                                _start_autofill_job()
                                st.rerun()
                        else:
                            if st.button(
                                "Regenerate dataset",
                                icon=":material/refresh:",
                                width="stretch",
                                key="regenerate_data_btn",
                            ):
                                condition_capture["count"] = int(condition_capture["saved_target_rows"])
                                _start_generation_job(
                                    target_count=int(condition_capture["saved_target_rows"]),
                                    search_page_count=search_page_count,
                                    auto_fill_missing=auto_fill_missing,
                                )
                                st.rerun()
                else:
                    if job_snap["activity_log"]:
                        _render_activity_status(
                            job_snap,
                            expanded=bool(job_snap["error"] or job_snap["stage"] == "stopped"),
                        )
                    no_data_lottie = _load_lottie("animation/no data animation.json")
                    if no_data_lottie:
                        st_lottie(no_data_lottie, height=220, key="no_data_lottie")
                    st.caption(
                        "No rows generated yet. Start processing to extract data from the fetched web sources."
                    )
                    if st.button(
                        "Start processing",
                        type="primary",
                        icon=":material/play_arrow:",
                        width="stretch",
                        key="start_processing_data_btn",
                    ):
                        condition_capture["count"] = int(condition_capture["saved_target_rows"])
                        _start_generation_job(
                            target_count=int(condition_capture["saved_target_rows"]),
                            search_page_count=search_page_count,
                            auto_fill_missing=auto_fill_missing,
                        )
                        st.rerun()
