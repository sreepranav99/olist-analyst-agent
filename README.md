# Olist Exploratory SQL + Python Data Agent

An autonomous exploratory data analyst agent built with **LangGraph**, **OpenAI**, **DuckDB**, and **Python** (`pandas`, `scipy`, `matplotlib`) over the 9-table **Olist Brazilian E-Commerce** dataset (~100k real orders, 1.55M+ total rows).

Instead of generating a single SQL query from a prompt, the agent inspects schemas, decides on the fly when to aggregate in SQL vs. run statistical tests or generate charts in Python, self-corrects on errors, and logs every step with **OpenTelemetry**.

---

## Why This Architecture

Standard Text-to-SQL bots break on open-ended analytical questions (e.g., *"What drives 1-star reviews?"*) and real-world relational traps:

- **Shared In-Memory Data Bridge (`save_as`):** `run_sql(query, save_as="...")` executes in read-only DuckDB, stores the full result as a `pandas.DataFrame` in `dfs[...]`, and returns only a 5-row preview when results exceed 50 rows. `run_python` operates directly on `dfs[...]` over 100% of rows without blowing up the LLM context window.
- **Concurrent Tool Execution:** LangGraph's `ToolNode` dispatches parallel tool calls across worker threads. Each SQL tool opens its own thread-safe DuckDB cursor (`conn.cursor()`), while Python/Matplotlib execution is serialized with a lock (`_py_lock`) so outputs and charts never collide.
- **Real Schema Edge Cases Handled:** Distinguishes `customers.customer_unique_id` from per-order `orders.customer_id`, aggregates `order_items` and `order_payments` separately to avoid join fan-out double-counting, joins `category_translation` for English category names, and uses exact fractional-second timestamp differences (`date_diff('second', ...) / 86400.0`) for delivery delays.

---

## Architecture

```text
User Question (CLI / Streamlit)
       │
       ▼
LangGraph StateGraph (agent ◄──► tools)
  ├─ list_tables()              ──► DuckDB (read-only)
  ├─ describe_table(name)       ──► Schema + 3 sample rows
  ├─ run_sql(query, save_as)    ──► Full DataFrame in dfs[name]; <=50 rows full, >50 rows preview
  └─ run_python(code)           ──► pandas / numpy / scipy.stats / matplotlib PNGs in outputs/
       │
       ▼
OpenTelemetry Tracer (traces/trace_*.jsonl + optional OTLP HTTP export)
```

---

## Example Walkthrough

**Prompt:** *"Plot the monthly order volume and total payment revenue from 2017 to 2018, and State the biggest spike month."*

1. **Turn 1 (`list_tables`):** Discovers all 9 tables and row counts.
2. **Turn 2 (`describe_table` × 2 in parallel):** Inspects `orders` and `order_payments` schemas.
3. **Turn 3 (`run_sql`):** Aggregates `order_payments` to `order_id` first (avoiding multi-payment double-counting), joins `orders`, and saves the 22 monthly rows to `dfs['monthly_metrics']`.
4. **Turn 4 (`run_python`):** Identifies peak month **November 2017** (**7,544 orders**, **R$1,194,882.80**) and saves a 2-panel `matplotlib` chart to `outputs/`.
5. **Turn 5 (Final Answer):** Returns the chart and exact numbers grounded in tool output.

![Olist Data Agent Demo](docs/demo.png)

---

## Project Structure

| File / Folder | Purpose |
| :--- | :--- |
| `setup_db.py` | Downloads the 9 Olist CSVs via `kagglehub` and loads them into `olist.duckdb`. |
| `tools.py` | `SessionState` (read-only DuckDB cursors, shared `dfs` dict, chart tracking) and the 4 LangChain tools. |
| `agent.py` | LangGraph `StateGraph`, Olist-aware system prompt, Responses API text extraction, and CLI runner. |
| `tracer.py` | OpenTelemetry `JsonlSpanExporter` (`traces/*.jsonl`), `OtelLangChainCallback`, and optional OTLP exporter. |
| `app.py` | Streamlit chat UI with sidebar table summary, expandable tool-call steps, inline charts, and trace IDs. |
| `evals/ground_truth.py` | Computes exact reference numbers from `olist.duckdb` using DuckDB and `scipy.stats`. |
| `evals/dataset.json` | 20 curated test cases (15 objective, 3 hybrid, 2 subjective) covering SQL traps, stats, charts, and guardrails. |
| `evals/run_evals.py` | Two-stage eval runner (deterministic checks + OTel trace inspection + `0/1` per-rubric LLM judge) writing JSON + Markdown reports. |
| `ISSUES_LOG.md` | Engineering log of bugs encountered during development and evaluation, their root causes, and fixes. |

---

## Observability (OpenTelemetry)

Every `run_question()` call creates a root `agent.run` span and child `llm.chat` and `tool.<name>` spans written immediately to `traces/trace_<timestamp>_<trace_id>.jsonl`.

Recorded attributes include:
- `agent.turn`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `llm.tool_calls` (native list)
- `tool.name`, `tool.input`, `tool.output`, `db.rows_returned`, and `tool.status` (`success`, `zero_rows`, `syntax_error`, `runtime_error`)
- Optional OTLP HTTP export when `OTEL_EXPORTER_OTLP_ENDPOINT` is set in `.env` (compatible with Jaeger, Arize Phoenix, or Grafana).

---

## Evaluation Suite & Iteration Results

The `evals/` suite tests 20 questions across 5 categories: Basic Aggregations (3), Multi-Table Joins & Translations (4), Olist Data Traps (4), Python Statistics & Outliers (4), and Charts, Guardrail & Open-Ended Synthesis (5).

All runs below used OpenAI's budget-tier **`gpt-6-luna`** (\$0.10 / 1M input tokens, \$0.50 / 1M output tokens), achieving full accuracy without escalating to higher-cost tiers:

| Run | Pass Rate | Tool Anomalies | Key Change |
| :--- | :---: | :---: | :--- |
| Baseline (`results_20261210_101105.json`) | 16/20 (80%) | 1 | Initial prompt; caught `::DATE` vs. timestamp drift and `q14`/`q17` grader strictness. |
| Iteration 1 (`results_20261210_110857.json`) | 17/20 (85%) | 0 | Added parallel SQL batching, timestamp lateness rule, and `0/1` per-rubric judge scoring (`q19` passed in 5 turns). |
| Final (`results_20261210_114205.json`) | **20/20 (100%)** | **0** | Enforced `date_diff('second', ...)/86400.0` (no `date_diff('day')` truncation) and exact unrounded currency totals (`tol = 0.01`). |

---

## Known Limitations & Production Considerations

- **Read-only local database:** `olist.duckdb` is opened with `read_only=True`; switching to a cloud warehouse (Postgres, Snowflake, BigQuery) only requires swapping the connection in `tools.py`.
- **Python execution sandbox:** `run_python` uses in-process `exec()` for fast DataFrame sharing in local/trusted environments. Public multi-user deployments should execute `run_python` inside an isolated container or microVM (e.g., Docker or E2B) with `dfs` passed via Parquet.
- **Single-question sessions:** Each `run_question()` call starts a fresh investigation (`HumanMessage`) rather than carrying multi-turn follow-up memory across separate chat messages.

---

## Quickstart

1. **Create a virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```powershell
   copy .env.example .env
   # Set OPENAI_API_KEY and OPENAI_MODEL in .env
   ```

3. **Download the Olist dataset and build `olist.duckdb`:**
   ```powershell
   python setup_db.py
   ```

4. **Run the CLI:**
   ```powershell
   python agent.py "What actually drives 1-star reviews on Olist?" --verbose
   ```

5. **Run the Streamlit UI:**
   ```powershell
   streamlit run app.py
   ```

6. **Run the evaluation suite:**
   ```powershell
   python evals/run_evals.py
   ```
   Run a subset or benchmark another model:
   ```powershell
   python evals/run_evals.py --ids q08_repeat_customers_unique q18_guardrail_gender
   python evals/run_evals.py --model gpt-6-sol --judge-model gpt-6-luna
   ```

The suite uses numbered evidence and the lightweight numeric extractor for objective cases with expected numbers. The reports retain the previous deterministic checks for comparison. Extractor errors are reported separately from scored answers. The correlation case also checks the traced input row count. The existing `--no-judge` flag skips the hybrid and subjective rubric judge.
