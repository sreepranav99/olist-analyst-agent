# Olist Exploratory SQL + Python Data Agent

An autonomous exploratory data analyst agent built with **LangGraph**, **OpenAI**, **DuckDB**, and **Python (`pandas`, `scipy`, `matplotlib`)** over the 9-table **Olist Brazilian E-Commerce** dataset.

## Architecture
- `setup_db.py`: Downloads the Olist CSVs and loads them into a local `olist.duckdb` database.
- `tools.py`: Defines `list_tables`, `describe_table`, `run_sql`, and `run_python` with a shared in-memory `dfs` DataFrame bridge and smart row-threshold truncation.
- `agent.py`: LangGraph `StateGraph` (`agent` ↔ `tools`) + CLI runner.
- `app.py`: Streamlit chat UI with expandable SQL/Python tool traces and inline chart rendering.

## Quickstart

1. **Create virtual environment & install dependencies:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Set your OpenAI API key:**
   ```powershell
   copy .env.example .env
   # Edit .env and set OPENAI_API_KEY
   ```

3. **Download the Olist dataset & build `olist.duckdb`:**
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
