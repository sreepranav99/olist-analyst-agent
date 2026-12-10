"""Streamlit UI for the Olist Exploratory SQL + Python Data Agent."""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

import duckdb
import streamlit as st
from dotenv import load_dotenv

from agent import DEFAULT_DB_PATH, DEFAULT_OUTPUT_DIR, run_question
from tracer import load_trace_spans

load_dotenv()

st.set_page_config(
    page_title="Olist Exploratory Data Agent",
    page_icon=":material/analytics:",
    layout="wide",
)

SUGGESTIONS = {
    ":material/star_half: What drives 1-star reviews?": (
        "What actually drives 1-star reviews on Olist? Check delivery delays, "
        "freight cost, and product categories, and plot the key relationship."
    ),
    ":material/local_shipping: Which states have the worst delivery delays?": (
        "Which customer states experience the worst delivery delays compared to "
        "estimated delivery dates, and how does that affect review scores?"
    ),
    ":material/credit_card: How do payment installments affect order value?": (
        "Analyze how payment types and credit card installments relate to "
        "average order value without double-counting multi-payment orders."
    ),
    ":material/storefront: Find outlier sellers": (
        "Identify outlier sellers with unusually high late-shipment or "
        "cancellation rates among sellers with at least 50 orders."
    ),
}


@st.cache_data(ttl=300)
def get_table_summary(db_path: str) -> list[tuple[str, int]]:
    """Return table names and row counts from DuckDB."""
    conn = duckdb.connect(db_path, read_only=True)
    try:
        tables = conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main' ORDER BY table_name"
        ).fetchall()
        return [
            (name, conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0])
            for (name,) in tables
        ]
    finally:
        conn.close()


if "messages" not in st.session_state:
    st.session_state.messages = []

db_path = Path(DEFAULT_DB_PATH)
db_exists = db_path.exists()

with st.sidebar:
    st.subheader("Olist Data Agent", anchor=False)
    st.caption("LangGraph · OpenAI · DuckDB · Python")

    env_model = os.getenv("OPENAI_MODEL", "gpt-4o").strip() or "gpt-4o"
    model_name = st.text_input(
        "OpenAI model",
        value=env_model,
        help="Defaults to OPENAI_MODEL from .env.",
    ).strip() or env_model

    api_key_input = st.text_input(
        "OpenAI API key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Loaded from .env if set, or paste your key for this session.",
    )
    if api_key_input:
        os.environ["OPENAI_API_KEY"] = api_key_input

    if st.button("Clear conversation", icon=":material/delete_sweep:", width="stretch"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    if db_exists:
        st.success("DuckDB connected", icon=":material/database:")
        for tbl_name, row_count in get_table_summary(str(db_path)):
            st.caption(f"`{tbl_name}` — {row_count:,} rows")
    else:
        st.error("Database not found. Run `python setup_db.py` first.", icon=":material/error:")

st.title("Olist Exploratory Data Analyst", anchor=False)
st.caption(
    "Ask open-ended business questions. The agent inspects DuckDB schemas, writes SQL, "
    "switches to Python for statistics and charts, and cites exact numbers."
)

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and (steps := msg.get("steps")):
            secs = msg.get("seconds", 0)
            label = f"Investigated in {len(steps)} step{'s' if len(steps) != 1 else ''} ({secs}s)"
            with st.status(label, type="compact", state="complete"):
                for step in steps:
                    with st.status(step["label"], type="step", state="complete"):
                        st.code(step["detail"], language="text")
        st.markdown(msg["content"])
        for chart_path in msg.get("charts", []):
            if Path(chart_path).exists():
                st.image(
                    chart_path,
                    alt=f"Analysis chart generated for: {msg.get('question', 'Olist query')}",
                )
        if trace_path := msg.get("trace_path"):
            st.caption(f"Trace: `{msg.get('trace_id', '')[:12]}` · `{Path(trace_path).name}`")

prompt = st.chat_input("Ask a question about the Olist dataset", submit_mode="disable")

if not st.session_state.messages:
    suggestions_slot = st.empty()
    selected = suggestions_slot.pills(
        "Try an exploratory question:",
        list(SUGGESTIONS.keys()),
    )
    if selected:
        prompt = SUGGESTIONS[selected]
    if prompt:
        suggestions_slot.empty()

if prompt:
    if not db_exists:
        st.error("`olist.duckdb` not found. Run `python setup_db.py` first.")
        st.stop()
    if not os.getenv("OPENAI_API_KEY"):
        st.error("Please set `OPENAI_API_KEY` in the sidebar or `.env` file.")
        st.stop()

    st.session_state.messages.append(
        {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        start_time = time.time()
        with st.status(":shimmer[Investigating Olist database]", type="compact") as status:
            result = run_question(
                question=prompt,
                db_path=db_path,
                output_dir=DEFAULT_OUTPUT_DIR,
                model_name=model_name,
            )
            elapsed = round(time.time() - start_time, 1)
            serialized_steps = []
            for step in result.steps:
                step_label = f"`{step.name}`"
                if step.name == "run_sql" and step.args.get("save_as"):
                    step_label += f" → `dfs['{step.args['save_as']}']`"
                detail = f"Args: {step.args}\n\nOutput:\n{step.output}"
                serialized_steps.append({"label": step_label, "detail": detail})
                with st.status(step_label, type="step", state="complete"):
                    st.code(detail, language="text")

            status.update(
                label=f"Investigated in {len(result.steps)} step{'s' if len(result.steps) != 1 else ''} ({elapsed}s)",
                state="complete",
            )

        st.markdown(result.answer)
        for chart_path in result.charts:
            if Path(chart_path).exists():
                st.image(
                    chart_path,
                    alt=f"Analysis chart generated for: {prompt}",
                )
        if result.trace_path:
            spans = load_trace_spans(result.trace_path)
            st.caption(
                f"OTel Trace `{result.trace_id[:12]}` · {len(spans)} spans · `{Path(result.trace_path).name}`"
            )

    st.session_state.messages.append(
        {
            "id": uuid.uuid4().hex,
            "role": "assistant",
            "question": prompt,
            "content": result.answer,
            "steps": serialized_steps,
            "seconds": elapsed,
            "charts": result.charts,
            "trace_id": result.trace_id,
            "trace_path": result.trace_path,
        }
    )
