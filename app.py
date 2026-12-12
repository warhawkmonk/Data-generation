import json
import os

import pandas as pd
import streamlit as st
from streamlit_lottie import st_lottie

from data_collector import (
    LMStudioError,
    actual_value,
    configure_llm,
    consume_llm_api,
    dictionary_formatting,
    relevent_value,
    schema_generator,
    test_lmstudio_connection,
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


def _escape_markdown_text(text: str) -> str:
    return (text or "").replace("$", "\\$")


def _render_source_card(
    slot,
    title: str,
    text: str,
    index_label: str = "Source",
    is_live: bool = False,
) -> None:
    clean_text = " ".join((text or "").split())
    preview = clean_text[:900] + ("..." if len(clean_text) > 900 else "")
    is_full = len(text or "") > 500
    word_count = len((text or "").split())
    char_kb = len(text or "") / 1024.0

    with slot.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{title}**")
            if is_live:
                st.badge("Extracting", icon=":material/bolt:", color="green")
            elif is_full:
                st.badge("Full article", icon=":material/article:", color="blue")
            else:
                st.badge("Web snippet", icon=":material/short_text:", color="orange")

        with st.container(height=185, border=False):
            st.markdown(_escape_markdown_text(preview) or "_No preview text available._")

        st.caption(f"{index_label} · {word_count:,} words · {char_kb:.1f} KB")


def _reset_workspace() -> None:
    condition_capture["schema"] = {}
    condition_capture["base_schema_cols"] = []
    condition_capture["prev_schema"] = {}
    condition_capture["textual_value"] = {}
    condition_capture["current_append"] = {}
    condition_capture["search_query"] = ""
    condition_capture["count"] = 0
    condition_capture["trigger_generate"] = False
    condition_capture["workspace_view"] = VIEW_SCHEMA


def _apply_prompt(new_prompt: str) -> None:
    cleaned = (new_prompt or "").strip()
    condition_capture["prompt"] = cleaned
    if not cleaned:
        _reset_workspace()
        st.rerun()
        return

    with st.spinner("Generating CSV schema..."):
        new_schema = schema_generator(cleaned)
    for bad_key in ("None", None):
        new_schema.pop(bad_key, None)

    condition_capture["schema"] = new_schema
    condition_capture["base_schema_cols"] = list(new_schema.keys())
    condition_capture["prev_schema"] = {}
    condition_capture["textual_value"] = {}
    condition_capture["current_append"] = {}
    condition_capture["search_query"] = ""
    condition_capture["count"] = 0
    condition_capture["trigger_generate"] = False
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
condition_capture.setdefault("current_append", {})
condition_capture.setdefault("trigger_generate", False)
condition_capture.setdefault("search_query", "")
condition_capture.setdefault("workspace_view", VIEW_SCHEMA)

if condition_capture.pop("switch_to_data_view", False):
    condition_capture["workspace_view"] = VIEW_DATA


with st.sidebar:
    st.markdown("### :material/tune: Studio settings")

    with st.container(border=True):
        st.caption("LM Studio endpoint")
        lm_base_url = st.text_input(
            "Base URL",
            value=os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"),
            key="lm_base_url",
        )
        lm_model = st.text_input(
            "Model",
            value=os.getenv("LMSTUDIO_MODEL", "qwen/qwen3-vl-4b"),
            key="lm_model",
        )
        lm_api_key = st.text_input(
            "API token",
            value=os.getenv("LM_API_TOKEN", "lmstudio"),
            type="password",
            help="Required if LM Studio 'Require Authentication' is enabled.",
            key="lm_api_key",
        )
        if st.button("Test connection", icon=":material/cable:", width="stretch", key="test_conn_btn"):
            ok, msg, _ = test_lmstudio_connection(lm_base_url, lm_model, lm_api_key)
            if ok:
                st.success(msg, icon=":material/check_circle:")
            else:
                st.error(msg, icon=":material/error:")

    with st.expander("Search & context limits", icon=":material/sliders:", expanded=False):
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
            value=int(os.getenv("LMSTUDIO_CONTEXT_LIMIT", "10000")),
            step=1000,
            key="context_limit_tokens",
        )
        max_output_tokens = st.slider(
            "Max output tokens",
            min_value=256,
            max_value=4096,
            value=int(os.getenv("LMSTUDIO_MAX_TOKENS", "2048")),
            step=256,
            key="max_output_tokens",
        )
        max_context_chars = st.slider(
            "Max chars per page",
            min_value=1500,
            max_value=26000,
            value=int(os.getenv("LMSTUDIO_MAX_CONTEXT_CHARS", "18000")),
            step=500,
            help="Automatically capped to stay within the model's token context limit.",
            key="max_context_chars",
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
        api_key=lm_api_key,
        max_tokens=max_output_tokens,
        max_context_chars=max_context_chars,
        context_limit_tokens=context_limit_tokens,
    )

    st.caption("Configure your local LM Studio server above before generating schemas.")


def _fetch_web_insights():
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
    with st.spinner("Searching and fetching web insights..."):
        vals, htmls = relevent_value(search_component, search_page_count)
    if (
        not vals
        and condition_capture["prompt"].strip()
        and search_component != condition_capture["prompt"]
    ):
        active_query = condition_capture["prompt"]
        with st.spinner("Retrying web search with original prompt..."):
            vals, htmls = relevent_value(condition_capture["prompt"], search_page_count)
    condition_capture["search_query"] = active_query
    if vals:
        condition_capture["textual_value"] = (vals, htmls)
    return vals, htmls


# Top header bar
header_left, header_right = st.columns([3, 1.4], vertical_alignment="center")
with header_left:
    st.title("DataGen Studio", icon=":material/auto_awesome:")
    st.caption("Web-grounded dataset generation powered by your local LLM")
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
                except LMStudioError as exc:
                    st.error(str(exc), title="LM Studio connection error", icon=":material/error:")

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
            except LMStudioError as exc:
                st.error(str(exc), title="LM Studio connection error", icon=":material/error:")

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
            except LMStudioError as exc:
                st.error(str(exc), title="LM Studio connection error", icon=":material/error:")

    textual_value = {}
    html_page = {}
    start_page = None
    write = None

    left_col, right_col = st.columns([1.3, 1], gap="large")

    # Render right_col (Web Insights) first in Python so progress & live card placeholders exist
    # when left_col executes the streaming generation loop.
    with right_col:
        if not _has_textual_pages(condition_capture["textual_value"]):
            try:
                _fetch_web_insights()
            except LMStudioError as exc:
                st.error(str(exc), title="LM Studio connection error", icon=":material/error:")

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
                key="refresh_search_btn",
            ):
                condition_capture["textual_value"] = {}
                try:
                    _fetch_web_insights()
                    st.rerun()
                except LMStudioError as exc:
                    st.error(str(exc), title="LM Studio connection error", icon=":material/error:")

            start_page = st.progress(0, text="Ready — click Start processing to extract data.")
            write = st.empty()

            if textual_value:
                source_titles = list(textual_value.keys())
                selected_idx = st.selectbox(
                    "Preview fetched source",
                    options=range(len(source_titles)),
                    format_func=lambda i: f"{i + 1}. {source_titles[i][:70]}",
                    key="source_preview_select",
                )
                sel_title = source_titles[selected_idx]
                _render_source_card(
                    write,
                    sel_title,
                    textual_value[sel_title],
                    index_label=f"Source {selected_idx + 1} of {len(source_titles)}",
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
                        disabled=len(schema) == 0,
                        key="start_processing_schema_btn",
                    )
                    if start_clicked:
                        condition_capture["base_schema_cols"] = list(schema.keys())
                        condition_capture["count"] = int(target_rows)
                        condition_capture["trigger_generate"] = True
                        condition_capture["switch_to_data_view"] = True
                        st.rerun()

                    edit_lottie = _load_lottie("animation/edit_file.json")
                    if edit_lottie:
                        st_lottie(edit_lottie, height=180, key="schema_edit_lottie")

        else:
            with st.container(border=True):
                st.subheader("Generated dataset", icon=":material/table_chart:")
                dataframe_slot = st.empty()

                should_generate = condition_capture["trigger_generate"]

                if should_generate and not textual_value:
                    try:
                        textual_value, html_page = _fetch_web_insights()
                    except LMStudioError as exc:
                        st.error(str(exc), title="LM Studio connection error", icon=":material/error:")
                    if not textual_value:
                        condition_capture["trigger_generate"] = False
                        st.warning(
                            "No web pages were fetched for this query. Try rephrasing your prompt or clicking Refresh web search.",
                            icon=":material/warning:",
                        )

                def _auto_fill_empty_rows():
                    table = condition_capture["current_append"]
                    if not table:
                        return
                    cols = list(table.keys())
                    num_rows = len(table[cols[0]]) if cols else 0
                    incomplete_indices = [
                        r for r in range(num_rows) if any(not str(table[c][r]).strip() for c in cols)
                    ]
                    if not incomplete_indices:
                        return

                    for pos, row_idx in enumerate(incomplete_indices):
                        row_dict = {
                            c: ([str(table[c][row_idx]).strip()] if str(table[c][row_idx]).strip() else [])
                            for c in cols
                        }
                        if start_page is not None:
                            pct = min(99, 70 + int(((pos + 1) / max(1, len(incomplete_indices))) * 29))
                            start_page.progress(
                                pct,
                                text=f"Auto-filling missing columns (row {pos + 1}/{len(incomplete_indices)})...",
                            )

                        def _on_search_status(search_q, missing_cols, r_idx=row_idx):
                            if write is not None:
                                known_summary = " · ".join(
                                    f"{k}: {table[k][r_idx]}"
                                    for k in cols
                                    if str(table[k][r_idx]).strip()
                                )
                                _render_source_card(
                                    write,
                                    f"Auto-fill search (Row {r_idx + 1})",
                                    f"Query: {search_q}\nMissing columns: {', '.join(missing_cols)}\nKnown record: {known_summary}",
                                    index_label="Automated web verification",
                                    is_live=True,
                                )

                        verification_result = verification(
                            row_dict, max_queries=3, on_status=_on_search_status
                        )
                        if isinstance(verification_result, dict):
                            for col_key, col_vals in verification_result.items():
                                if col_key in table and col_vals:
                                    table[col_key][row_idx] = str(col_vals[0])
                            dataframe_slot.dataframe(
                                table,
                                width="stretch",
                                hide_index=True,
                                alt="Generated dataset preview",
                            )

                if should_generate and textual_value:
                    condition_capture["trigger_generate"] = False
                    condition_capture["prev_schema"] = {
                        k: list(v) for k, v in condition_capture["schema"].items()
                    }
                    condition_capture["current_append"] = {}
                    smart_append = []
                    page_keys = list(html_page.keys())

                    try:
                        for text_indexing, store in enumerate(actual_value(textual_value, schema)):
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
                                    if keys not in condition_capture["current_append"]:
                                        condition_capture["current_append"][str(keys)] = []
                                    val_str = str(row_dict[keys][0]) if row_dict[keys] else ""
                                    condition_capture["current_append"][str(keys)].append(val_str)

                                first_col = next(iter(condition_capture["current_append"]))
                                if len(condition_capture["current_append"][first_col]) >= condition_capture["count"]:
                                    break

                            if condition_capture["current_append"]:
                                dataframe_slot.dataframe(
                                    condition_capture["current_append"],
                                    width="stretch",
                                    hide_index=True,
                                    alt="Generated dataset preview",
                                )
                                first_col = next(iter(condition_capture["current_append"]))
                                current_rows = len(condition_capture["current_append"][first_col])
                                if start_page is not None:
                                    max_extract_pct = 70 if auto_fill_missing else 99
                                    pct = min(
                                        max_extract_pct,
                                        max(1, int((current_rows / condition_capture["count"]) * max_extract_pct)),
                                    )
                                    start_page.progress(
                                        pct,
                                        text=f"Extracted {current_rows}/{condition_capture['count']} rows...",
                                    )
                                if current_rows >= condition_capture["count"]:
                                    break

                            if write is not None and text_indexing < len(page_keys):
                                active_title = page_keys[text_indexing]
                                _render_source_card(
                                    write,
                                    active_title,
                                    textual_value.get(active_title, ""),
                                    index_label=f"Processing source {text_indexing + 1} of {len(page_keys)}",
                                    is_live=True,
                                )

                        if smart_append:
                            smart_append.sort(
                                key=lambda r: sum(1 for v in r.values() if len(v) > 0),
                                reverse=True,
                            )
                            condition_capture["current_append"] = {}
                            for row_dict in smart_append:
                                for col_key in row_dict:
                                    if col_key not in condition_capture["current_append"]:
                                        condition_capture["current_append"][str(col_key)] = []
                                    val_str = str(row_dict[col_key][0]) if row_dict[col_key] else ""
                                    condition_capture["current_append"][str(col_key)].append(val_str)
                            dataframe_slot.dataframe(
                                condition_capture["current_append"],
                                width="stretch",
                                hide_index=True,
                                alt="Generated dataset preview",
                            )

                            if auto_fill_missing:
                                _auto_fill_empty_rows()

                        if start_page is not None:
                            start_page.progress(100, text="Operation completed.")
                    except LMStudioError as exc:
                        st.error(str(exc), title="LM Studio connection error", icon=":material/error:")

                if condition_capture["current_append"]:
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

                    s1, s2, s3 = st.columns(3)
                    s1.metric("Rows", total_rows, border=True, height="stretch")
                    s2.metric("Columns", total_cols, border=True, height="stretch")
                    s3.metric("Completeness", f"{completeness_pct:.0f}%", border=True, height="stretch")

                    dataframe_slot.dataframe(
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
                                try:
                                    _auto_fill_empty_rows()
                                    if start_page is not None:
                                        start_page.progress(100, text="Auto-fill completed.")
                                    st.rerun()
                                except LMStudioError as exc:
                                    st.error(
                                        str(exc),
                                        title="LM Studio connection error",
                                        icon=":material/error:",
                                    )
                        else:
                            if st.button(
                                "Regenerate dataset",
                                icon=":material/refresh:",
                                width="stretch",
                                key="regenerate_data_btn",
                            ):
                                condition_capture["count"] = int(condition_capture["saved_target_rows"])
                                condition_capture["trigger_generate"] = True
                                st.rerun()
                else:
                    no_data_lottie = _load_lottie("animation/no data animation.json")
                    if no_data_lottie:
                        st_lottie(no_data_lottie, height=220, key="no_data_lottie")
                    st.caption("No rows generated yet. Start processing to extract data from the fetched web sources.")
                    if st.button(
                        "Start processing",
                        type="primary",
                        icon=":material/play_arrow:",
                        width="stretch",
                        key="start_processing_data_btn",
                    ):
                        condition_capture["count"] = int(condition_capture["saved_target_rows"])
                        condition_capture["trigger_generate"] = True
                        st.rerun()
