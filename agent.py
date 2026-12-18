"""LangGraph exploratory data analyst agent over the Olist DuckDB database."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from opentelemetry import context as otel_context
from opentelemetry.trace import Status, StatusCode

from tools import SessionState, make_tools
from tracer import OtelLangChainCallback, get_tracer, init_tracing

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = ROOT_DIR / "olist.duckdb"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "outputs"
DEFAULT_TRACES_DIR = ROOT_DIR / "traces"

SYSTEM_PROMPT = """You are an expert Exploratory Data Analyst working on the Olist Brazilian E-Commerce DuckDB database.

You have 4 tools:
- `list_tables`: see all tables and row counts.
- `describe_table`: inspect columns, types, and 3 sample rows.
- `run_sql`: execute read-only DuckDB SQL. Optionally pass `save_as="df_name"` to store the full result in `dfs["df_name"]` for Python analysis.
- `run_python`: run pandas/numpy/scipy/matplotlib over `dfs` and save charts to `OUTPUT_DIR`.

Operating rules:
1. **Inspect before querying:** Always call `list_tables()` and `describe_table()` before writing SQL against unfamiliar tables. Never guess column names.
2. **Avoid join double-counting:** In Olist, `order_items`, `order_payments`, and `order_reviews` can each have multiple rows per `order_id`. Aggregate each to `order_id` level (e.g., `AVG(review_score)` per `order_id` for order-level analysis) before joining them together.
3. **Portuguese categories:** `products.product_category_name` is in Portuguese; join `category_translation` for English category names when helpful. When ranking or comparing named product categories, exclude `NULL` categories (`WHERE product_category_name IS NOT NULL`) rather than grouping them as "Uncategorized".
4. **Consistent delivery-delay convention:** Unless the user explicitly asks for calendar days, always define late deliveries using exact timestamp comparison (`order_delivered_customer_date > order_estimated_delivery_date`, filtering `order_status = 'delivered'` and both timestamps `IS NOT NULL`), and compute day differences as exact fractional days via `date_diff('second', order_estimated_delivery_date, order_delivered_customer_date) / 86400.0`—never use `date_diff('day', ...)`, which truncates sub-day hours.
5. **Never extrapolate from truncated previews:** If `run_sql` says `TRUNCATED PREVIEW`, do NOT summarize from the 5 preview rows. Either aggregate in SQL or pass `save_as` and compute exact numbers over 100% of rows in `run_python`.
6. **Use Python for statistics & charts:** Use `run_python` for correlations, hypothesis tests (`scipy.stats`), outlier detection, and clean `matplotlib` charts saved under `OUTPUT_DIR` (e.g. `plt.savefig(f"{OUTPUT_DIR}/chart.png", bbox_inches="tight")`). When labeling a peak near the top of a plot, offset the label beside and below the point with a short arrow, and keep it inside the axes so it clears the title and other subplots. Do NOT embed local file paths as Markdown images (`![...](...)`) in your final text—the UI renders saved charts automatically.
7. **Be efficient & avoid endless loops:** Batch independent `describe_table` or `run_sql` queries in parallel within the same turn instead of running them one by one. For simple single-metric queries, stop once `run_sql` returns `COMPLETE RESULT` instead of re-verifying. On open-ended questions, quantify the top 3–4 primary drivers and synthesize your answer (~6–8 turns).
8. **Self-correct on errors:** If SQL or Python errors, read the traceback, inspect values/types, and fix it.
9. **Be evidence-based & exact:** Cite only exact numbers, metrics, and chart paths observed in your tool outputs. Always report exact unrounded currency totals (to 2 decimal places, e.g., `R$15,843,553.24`) and exact integer counts—never abbreviate key totals to "million" or "K".
"""


@dataclass
class ToolStep:
    name: str
    args: dict[str, Any]
    output: str


@dataclass
class AgentResult:
    question: str
    answer: str
    steps: list[ToolStep] = field(default_factory=list)
    charts: list[str] = field(default_factory=list)
    trace_id: str = ""
    trace_path: str = ""


def _extract_text(content: Any) -> str:
    """Extract human-readable text from either a plain string or Responses API content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") in ("text", "output_text"):
                if text := block.get("text"):
                    parts.append(str(text))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(content)


def build_agent(state: SessionState, model_name: str | None = None):
    """Build and compile the LangGraph agent bound to SessionState."""
    model = model_name or os.getenv("OPENAI_MODEL", "gpt-4o")
    tools = make_tools(state)
    llm = ChatOpenAI(model=model).bind_tools(tools)

    def agent_node(graph_state: MessagesState) -> dict:
        messages = [SystemMessage(content=SYSTEM_PROMPT), *graph_state["messages"]]
        response = llm.invoke(messages)
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(tools))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")

    return builder.compile()


def run_question(
    question: str,
    db_path: str | Path = DEFAULT_DB_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    traces_dir: str | Path = DEFAULT_TRACES_DIR,
    model_name: str | None = None,
    max_steps: int = 25,
) -> AgentResult:
    """Run a single exploratory question end-to-end with OpenTelemetry tracing."""
    exporter = init_tracing(traces_dir)
    tracer = get_tracer()
    session = SessionState(db_path=db_path, output_dir=output_dir)

    with tracer.start_as_current_span("agent.run") as root_span:
        ctx = root_span.get_span_context()
        trace_id_hex = format(ctx.trace_id, "032x")
        trace_file = exporter.get_trace_file(trace_id_hex)

        root_span.set_attribute("agent.question", question)
        root_span.set_attribute(
            "agent.model", model_name or os.getenv("OPENAI_MODEL", "gpt-4o")
        )
        root_span.set_attribute("agent.db_path", str(db_path))

        try:
            graph = build_agent(session, model_name=model_name)
            otel_cb = OtelLangChainCallback(otel_context.get_current(), tracer)
            final_state = graph.invoke(
                {"messages": [HumanMessage(content=question)]},
                config={
                    "recursion_limit": max_steps * 2 + 2,
                    "callbacks": [otel_cb],
                },
            )

            messages = final_state["messages"]
            steps: list[ToolStep] = []
            tool_calls_by_id: dict[str, dict[str, Any]] = {}

            for msg in messages:
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    for tc in msg.tool_calls:
                        tool_calls_by_id[tc["id"]] = tc
                elif isinstance(msg, ToolMessage):
                    tc = tool_calls_by_id.get(msg.tool_call_id, {})
                    steps.append(
                        ToolStep(
                            name=tc.get("name", msg.name or "tool"),
                            args=tc.get("args", {}),
                            output=str(msg.content),
                        )
                    )

            final_answer = ""
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and msg.content:
                    extracted = _extract_text(msg.content).strip()
                    if extracted:
                        final_answer = extracted
                        break

            root_span.set_attribute("agent.steps_count", len(steps))
            root_span.set_attribute("agent.charts_count", len(session.charts))
            root_span.set_attribute("agent.answer_preview", final_answer[:1000])
            root_span.set_status(Status(StatusCode.OK))

            return AgentResult(
                question=question,
                answer=final_answer,
                steps=steps,
                charts=list(session.charts),
                trace_id=trace_id_hex,
                trace_path=str(trace_file),
            )
        except Exception as exc:
            root_span.record_exception(exc)
            root_span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise
        finally:
            session.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Olist Exploratory SQL + Python Data Agent (CLI)"
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Business question to investigate. If omitted, starts interactive mode.",
    )
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to olist.duckdb")
    parser.add_argument("--model", default=None, help="OpenAI model name (e.g. gpt-4o)")
    parser.add_argument("--verbose", action="store_true", help="Print every tool step")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY is not set. Add it to .env or your environment.")
        raise SystemExit(1)

    def _ask(q: str) -> None:
        print(f"\nInvestigating: {q}\n" + "-" * 60)
        res = run_question(q, db_path=args.db, model_name=args.model)
        if args.verbose:
            for i, step in enumerate(res.steps, 1):
                print(f"\n[Step {i}] {step.name}({step.args})")
                print(step.output[:800])
        print("\n=== Final Answer ===\n")
        print(res.answer)
        if res.charts:
            print("\nGenerated charts:")
            for c in res.charts:
                print(f"  - {c}")
        if args.verbose and res.trace_path:
            print(f"\nOTel Trace ID: {res.trace_id}")
            print(f"Trace file:    {res.trace_path}")

    if args.question:
        _ask(args.question)
    else:
        print("Olist Exploratory Data Agent (type 'exit' to quit)")
        while True:
            q = input("\nAsk a question: ").strip()
            if not q or q.lower() in {"exit", "quit"}:
                break
            _ask(q)


if __name__ == "__main__":
    main()
