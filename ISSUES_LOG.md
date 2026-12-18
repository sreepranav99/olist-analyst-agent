# Issues & Resolutions Log

A running log of technical issues encountered while building the Olist Exploratory SQL + Python Data Agent, their root causes, and how they were resolved.

---

## Issue 1: DuckDB `ResourceInUseException` during parallel LangGraph tool calls
- **Date:** 2026-12-10
- **Affected Files:** `tools.py`
- **Error:**
  ```
  _duckdb.ResourceInUseException: Resource In Use Error: connection is busy with another call; it refuses instead of waiting, so use a separate connection from cursor()
  ```
- **Root Cause:**
  1. When OpenAI returns multiple tool calls in a single turn (for example, `describe_table("orders")`, `describe_table("order_reviews")`, and `describe_table("order_items")` together), LangGraph's `ToolNode` executes them **concurrently** using `ThreadPoolExecutor`.
  2. All worker threads were calling `state.conn.execute(...)` on the **same** `duckdb.DuckDBPyConnection` object. DuckDB connections have a single execution slot and refuse concurrent calls on one connection.
- **Resolution:**
  1. Added `SessionState.cursor()` in `tools.py` returning `self.conn.cursor()`, which creates a lightweight, independent thread-safe connection sharing the same underlying read-only DuckDB instance.
  2. Updated `list_tables`, `describe_table`, and `run_sql` to use `with state.cursor() as cur:`.
  3. Added a `threading.Lock()` (`self._py_lock`) around `run_python` so parallel Python/Matplotlib calls cannot collide on process-global `sys.stdout` or `matplotlib.pyplot` state.
- **Verification:** Tested `describe_table` across 5 concurrent threads; all 5 completed with zero errors.

---

## Issue 2: Kaggle direct ZIP download URL returned HTTP 404
- **Date:** 2026-12-10
- **Affected Files:** `setup_db.py`, `requirements.txt`
- **Error:**
  ```
  urllib.error.HTTPError: HTTP Error 404: Not Found
  ```
- **Root Cause:** Direct unauthenticated `urllib.request` download from Kaggle's `/api/v1/datasets/download/...` endpoint failed with 404.
- **Resolution:** Added `kagglehub>=0.3.0` to `requirements.txt` and updated `setup_db.py` to download `olistbr/brazilian-ecommerce` via `kagglehub.dataset_download(...)`, then load all 9 CSVs into `olist.duckdb`.
- **Verification:** Ran `setup_db.py` and verified all 9 tables loaded into `olist.duckdb` (`orders`: 99,441 rows, `geolocation`: 1,000,163 rows, etc.).

---

## Issue 3: `Unsupported parameter: 'temperature' is not supported with this model`
- **Date:** 2026-12-10
- **Affected Files:** `app.py`, `agent.py`
- **Error:**
  ```
  openai.BadRequestError: Error code: 400 - Unsupported parameter: 'temperature' is not supported with this model.
  ```
- **Root Cause:**
  1. `app.py` had a hardcoded `st.selectbox` defaulting to `gpt-4o`, overriding `OPENAI_MODEL` in `.env` (`gpt-6-luna`).
  2. Once `app.py` was fixed to honor `OPENAI_MODEL`, `agent.py` still passed `temperature=0` to `ChatOpenAI(...)`, which newer/reasoning OpenAI models reject.
- **Resolution:**
  1. Updated `app.py` to read `OPENAI_MODEL` from `.env` as the default sidebar model input.
  2. Removed `temperature=0` from `ChatOpenAI(model=model)` in `agent.py`.

---

## Issue 4: Raw Responses API `reasoning` / `encrypted_content` list rendered in final answer
- **Date:** 2026-12-10
- **Affected Files:** `agent.py`, `tracer.py`
- **Symptom:** Final output displayed `[{'type': 'reasoning', 'encrypted_content': '...'}, {'type': 'text', 'text': '...'}]` instead of clean text.
- **Root Cause:** OpenAI's Responses API returns `AIMessage.content` as a list of content blocks (including encrypted `reasoning` blocks) rather than a plain string, and `str(msg.content)` stringified the whole list.
- **Resolution:** Added `_extract_text()` in `agent.py` and `tracer.py` to extract only `text` / `output_text` blocks and ignore `reasoning` blocks.

---

## Issue 5: `GraphRecursionError` (limit 32) on open-ended eval `q19` aborted the eval suite
- **Date:** 2026-12-10
- **Affected Files:** `agent.py`, `evals/run_evals.py`
- **Error:**
  ```
  langgraph.errors.GraphRecursionError: Recursion limit of 32 reached without hitting a stop condition.
  ```
- **Root Cause (confirmed via OTel trace `trace_20261210_092725_7acc174e.jsonl`):**
  1. `max_steps=15` set `recursion_limit = 32` (16 `agent` + `tools` cycles).
  2. On open-ended `q19_subjective_bottlenecks`, the agent executed 14 consecutive single `run_sql` turns (Turns 3–16, all succeeding) without batching independent queries or stopping to synthesize, hitting step 32.
  3. `evals/run_evals.py` did not catch per-case exceptions, so one `GraphRecursionError` aborted the entire 20-question run before saving results for questions 1–18.
- **Resolution:**
  1. Updated `SYSTEM_PROMPT` in `agent.py` to batch independent `run_sql` queries in parallel and synthesize once the top 3–4 drivers are quantified (~6–8 turns).
  2. Increased `max_steps` default in `agent.py` from `15` to `25` (`recursion_limit = 52`).
  3. Wrapped `run_question(...)` in `try/except Exception` inside `evals/run_evals.py` so a single-question failure is recorded as `FAIL` and the suite completes and saves the report.

---

## Issue 6: Date-comparison inconsistency (`::DATE` vs. timestamp), sequential SQL turns, and eval grader strictness (`q14`, `q17`, `q20`)
- **Date:** 2026-12-10
- **Affected Files:** `agent.py`, `evals/run_evals.py`, `evals/dataset.json`
- **Symptoms (from `evals/results_20261210_101105.json`, 16/20 passed):**
  1. `q17` and `q19` switched to calendar-day lateness (`delivered::DATE > estimated::DATE`, e.g., `6.77%` late) instead of timestamp lateness (`8.11%` late).
  2. `q19` ran 10 sequential `run_sql` calls (11 turns, 82.5s, 73k tokens) and `q03` ran 8 turns re-verifying a simple `SUM`.
  3. `q14` failed deterministic check because the agent formatted `0.2654` as `26.54%`.
  4. `q20` failed judge check because the agent deduplicated `order_reviews` per `order_id` (`3.971` vs. `3.969` in `fact_sheet`).
- **Resolution:**
  1. Updated `SYSTEM_PROMPT` in `agent.py` to enforce timestamp comparison (`order_delivered_customer_date > order_estimated_delivery_date`), parallel `run_sql` batching, and stopping after `COMPLETE RESULT` on simple single-metric queries.
  2. Updated `extract_numbers()` in `evals/run_evals.py` to also emit `val / 100.0` when a number is followed by `%`.
  3. Updated `q17` (strict timestamp `fact_sheet`) and `q20` (order-level review deduplication range) in `evals/dataset.json`.

---

## Issue 7: `date_diff('day', ...)` truncated sub-day hours and shifted delay bucket averages (`q17`)
- **Date:** 2026-12-10
- **Affected Files:** `agent.py`
- **Symptom (`evals/results_20261210_104433.json`, `q17_chart_delay_vs_review`):**
  - Agent reported `1–3 Days Late` avg `3.60` and `4–7 Days Late` avg `2.11` instead of the exact timestamp-based `3.77` and `2.32`.
- **Root Cause (confirmed via OTel trace `trace_20261210_104207_6388e765.jsonl`):**
  - The agent used `date_diff('day', order_estimated_delivery_date, order_delivered_customer_date)`, which truncates fractional hours (e.g., `3 days 15 hours` becomes `3`), pushing orders across the `<= 3` and `<= 7` day boundaries.
- **Resolution:**
  - Updated `SYSTEM_PROMPT` in `agent.py` to require exact fractional days via `date_diff('second', order_estimated_delivery_date, order_delivered_customer_date) / 86400.0` and explicitly forbid `date_diff('day', ...)`.

---

## Issue 8: Agent abbreviated currency totals (`R$15.84 million`) instead of exact database figures (`q09`)
- **Date:** 2026-12-10
- **Affected Files:** `agent.py`, `evals/dataset.json`
- **Symptom (`evals/results_20261210_110857.json`, `q09_items_vs_payments_total`):**
  - Agent rounded `R$15,843,553.24` and `R$16,008,872.12` to `R$15.84 million` and `R$16.01 million` in prose, hiding thousands in financial totals.
- **Resolution:**
  1. Updated `SYSTEM_PROMPT` in `agent.py` to require exact unrounded currency totals (to 2 decimal places) and exact integer counts—never abbreviating key totals to "million" or "K".
  2. Tightened all currency total tolerances in `evals/dataset.json` (`q03`, `q04`, `q09`, `q11`, `q16`) to `tol = 0.01` (1-cent float rounding only) and `q16` order count to `tol = 0`.

---

## Issue 9: Multi-review `order_id` double-counting (`q12`) and `NULL` category inclusion (`q20`)
- **Date:** 2026-12-16
- **Affected Files:** `agent.py`
- **Symptoms (`evals/report_20261215_052400.md`, 18/20 passed):**
  1. `q12_delay_review_corr`: `grade_correlation_input` flagged `96,353` rows passed to `pearsonr` instead of `95,824` distinct order observations because ~529 orders have >1 row in `order_reviews`.
  2. `q20_subjective_category_strategy`: Agent grouped `products.product_category_name IS NULL` as `"Uncategorized"` in the bottom-5 rated categories, pushing `computers_accessories` out.
- **Resolution:**
  - Updated `SYSTEM_PROMPT` in `agent.py` (Rules 2 & 3) to aggregate `order_reviews` to `order_id` (`AVG(review_score)`) for order-level analysis and exclude `NULL` categories when ranking named product categories.
