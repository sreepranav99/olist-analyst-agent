"""Streamlit UI for the Olist Exploratory SQL + Python Data Agent."""

from __future__ import annotations

import os
import re
import time
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from agent import DEFAULT_DB_PATH, DEFAULT_OUTPUT_DIR, run_question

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
    ":material/local_shipping: Which states have the worst delays?": (
        "Which customer states experience the worst delivery delays compared to "
        "estimated delivery dates, and how does that affect review scores?"
    ),
    ":material/credit_card: How do installments affect order value?": (
        "Analyze how payment types and credit card installments relate to "
        "average order value without double-counting multi-payment orders."
    ),
    ":material/storefront: Which sellers are outliers?": (
        "Identify outlier sellers with unusually high late-shipment or "
        "cancellation rates among sellers with at least 50 orders."
    ),
}


def _strip_markdown_images(text: str) -> str:
    """Remove raw local-path markdown image tags since charts render via st.image."""
    return re.sub(r"!\[[^\]]*\]\([^)]+\)\s*", "", text).strip()


def _render_assistant_reply(message: dict) -> None:
    st.markdown(_strip_markdown_images(message["content"]))
    for chart_path in message.get("charts", []):
        if Path(chart_path).exists():
            st.image(
                chart_path,
                alt=f"Analysis chart generated for: {message.get('question', 'Olist query')}",
            )

    steps = message.get("steps", [])
    trace_path = message.get("trace_path")
    if steps or trace_path:
        with st.expander("How this was calculated"):
            if steps:
                seconds = message.get("seconds", 0)
                step_count = len(steps)
                st.caption(f"Investigated in {step_count} step{'s' if step_count != 1 else ''} ({seconds}s)")
                for step in steps:
                    with st.status(step["label"], type="step", state="complete"):
                        st.code(step["detail"], language="text")
            if trace_path:
                trace_id = (message.get("trace_id") or "")[:12]
                st.caption(f"Trace: `{trace_id}` · `{Path(trace_path).name}`")


if "messages" not in st.session_state:
    st.session_state.messages = []

db_path = Path(DEFAULT_DB_PATH)
db_exists = db_path.exists()

with st.sidebar:
    st.subheader("Olist Data Agent", anchor=False)
    if st.button("Clear conversation", icon=":material/delete_sweep:", width="stretch"):
        st.session_state.messages = []
        st.rerun()


st.title("Olist Exploratory Data Analyst", anchor=False)
if not st.session_state.messages:
    st.caption("Ask a question about Olist orders, payments, deliveries, or reviews.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            _render_assistant_reply(msg)
        else:
            st.markdown(_strip_markdown_images(msg["content"]))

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
        st.error("Please set `OPENAI_API_KEY` in the `.env` file.")
        st.stop()

    st.session_state.messages.append(
        {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        start_time = time.time()
        progress = st.empty()
        with progress.status(":shimmer[Investigating Olist database]", type="compact"):
            result = run_question(
                question=prompt,
                db_path=db_path,
                output_dir=DEFAULT_OUTPUT_DIR,
                model_name=os.getenv("OPENAI_MODEL", "gpt-4o").strip() or "gpt-4o",
            )
        elapsed = round(time.time() - start_time, 1)
        progress.empty()

        serialized_steps = []
        for step in result.steps:
            step_label = f"`{step.name}`"
            if step.name == "run_sql" and step.args.get("save_as"):
                step_label += f" → `dfs['{step.args['save_as']}']`"
            detail = f"Args: {step.args}\n\nOutput:\n{step.output}"
            serialized_steps.append({"label": step_label, "detail": detail})

        reply = {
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
        _render_assistant_reply(reply)

    st.session_state.messages.append(reply)
