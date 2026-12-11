"""DuckDB SQL and Python analysis tools with shared in-memory DataFrame state."""

from __future__ import annotations

import contextlib
import io
import os
import threading
import traceback
from pathlib import Path
from typing import Any

import duckdb
import matplotlib
import numpy as np
import pandas as pd
from langchain_core.tools import tool
from scipy import stats

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Annotation, Text

matplotlib.use("module://tools")
import matplotlib.pyplot as plt  # noqa: E402


class FigureCanvas(FigureCanvasAgg):
    """Move annotations away from titles before exporting generated charts."""

    def print_figure(self, *args, **kwargs):
        figure = self.figure
        annotations = figure.findobj(match=Annotation)
        if annotations:
            self.draw()
            renderer = self.get_renderer()
            title_artists = [figure._suptitle]
            for axes in figure.axes:
                title_artists.extend((axes.title, axes._left_title, axes._right_title))
            titles = [
                title.get_window_extent(renderer).padded(4)
                for title in title_artists
                if title is not None and title.get_visible() and title.get_text()
            ]
            for annotation in annotations:
                self._clear_title(annotation, renderer, titles)

        return super().print_figure(*args, **kwargs)

    @staticmethod
    def _clear_title(annotation, renderer, titles):
        if not annotation.get_visible() or not annotation.get_text():
            return

        bounds = Text.get_window_extent(annotation, renderer).padded(5)
        if not any(bounds.overlaps(title) for title in titles):
            return

        axes = annotation.axes
        coordinates = "axes fraction" if axes is not None else "figure fraction"
        area = axes.bbox if axes is not None else annotation.get_figure().bbox
        x = min(max((bounds.x0 - area.x0) / area.width, 0.05), 0.70)
        annotation.anncoords = coordinates
        annotation.set_horizontalalignment("left")
        annotation.set_verticalalignment("top")

        for position in ((x, 0.68), (0.05, 0.55), (0.05, 0.28)):
            annotation.set_position(position)
            annotation.update_positions(renderer)
            bounds = Text.get_window_extent(annotation, renderer).padded(5)
            if (
                area.contains(*bounds.min)
                and area.contains(*bounds.max)
                and not any(bounds.overlaps(title) for title in titles)
            ):
                return

        raise ValueError(
            "A chart annotation overlaps a title and could not fit inside the plot. "
            "Shorten it or put the details in the answer and save the chart again."
        )


MAX_FULL_ROWS = 50
MAX_OUTPUT_CHARS = 6000


class SessionState:
    """Shared state for a single exploratory analysis session."""

    def __init__(self, db_path: str | Path, output_dir: str | Path = "outputs"):
        self.db_path = Path(db_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.conn = duckdb.connect(str(self.db_path), read_only=True)
        self._py_lock = threading.Lock()
        self.dfs: dict[str, pd.DataFrame] = {}
        self.charts: list[str] = []
        self.py_globals: dict[str, Any] = {
            "pd": pd,
            "np": np,
            "plt": plt,
            "stats": stats,
            "dfs": self.dfs,
            "OUTPUT_DIR": str(self.output_dir),
        }

    def cursor(self) -> duckdb.DuckDBPyConnection:
        """Return a thread-safe cursor connection for concurrent tool calls."""
        return self.conn.cursor()

    def close(self) -> None:
        self.conn.close()


def _truncate_text(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


def make_tools(state: SessionState) -> list:    
    """Create LangChain tools bound to the given SessionState."""

    @tool
    def list_tables() -> str:
        """List all available tables in the Olist DuckDB database with their row counts."""
        with state.cursor() as cur:
            tables = cur.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'main' ORDER BY table_name"
            ).fetchall()
            lines = []
            for (name,) in tables:
                count = cur.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
                lines.append(f"- {name}: {count:,} rows")
        return "Available tables:\n" + "\n".join(lines)

    @tool
    def describe_table(table_name: str) -> str:
        """Show column names, data types, and 3 sample rows for a given table."""
        with state.cursor() as cur:
            valid = {
                row[0]
                for row in cur.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
                ).fetchall()
            }
            if table_name not in valid:
                return f"Error: Unknown table '{table_name}'. Call list_tables() first."

            schema_df = cur.execute(f'DESCRIBE "{table_name}"').df()
            sample_df = cur.execute(f'SELECT * FROM "{table_name}" LIMIT 3').df()
        return (
            f"Schema for `{table_name}`:\n"
            f"{schema_df[['column_name', 'column_type']].to_markdown(index=False)}\n\n"
            f"Sample rows:\n{sample_df.to_markdown(index=False)}"
        )

    @tool
    def run_sql(query: str, save_as: str | None = None) -> str:
        """Execute a read-only DuckDB SQL query.

        Args:
            query: Valid DuckDB SQL SELECT query.
            save_as: Optional variable name to store the full DataFrame in `dfs[save_as]`
                for follow-up analysis or plotting in `run_python`.
        """
        try:
            with state.cursor() as cur:
                df = cur.execute(query).df()
        except Exception as exc:
            return f"SQL Error: {exc}"

        if save_as:
            state.dfs[save_as] = df

        total_rows, total_cols = df.shape
        saved_note = f"\nSaved full result to dfs['{save_as}']." if save_as else ""
        dtypes_str = ", ".join(f"{col} ({dtype})" for col, dtype in df.dtypes.items())

        if total_rows == 0:
            return f"STATUS: COMPLETE RESULT (0 rows returned).{saved_note}\nColumns: {dtypes_str}"

        if total_rows <= MAX_FULL_ROWS:
            table_md = df.to_markdown(index=False)
            if len(table_md) <= MAX_OUTPUT_CHARS:
                return (
                    f"STATUS: COMPLETE RESULT ({total_rows} of {total_rows} rows shown).{saved_note}\n"
                    f"Columns: {dtypes_str}\n\n{table_md}"
                )

        preview_md = df.head(5).to_markdown(index=False)
        warning = (
            f"WARNING: Showing only 5 of {total_rows:,} rows. "
            "Do NOT draw conclusions from this preview alone."
        )
        if save_as:
            warning += f" Full dataset is in dfs['{save_as}']—use run_python or SQL aggregation."
        else:
            warning += " Pass save_as='name' to analyze all rows in run_python, or aggregate in SQL."

        return (
            f"STATUS: TRUNCATED PREVIEW (5 of {total_rows:,} rows, {total_cols} cols).{saved_note}\n"
            f"{warning}\nColumns: {dtypes_str}\n\n{_truncate_text(preview_md)}"
        )

    @tool
    def run_python(code: str) -> str:
        """Execute Python code for statistics, pandas analysis, or matplotlib charts.

        Pre-loaded variables:
            - `pd`, `np`, `plt`, `stats` (scipy.stats)
            - `dfs`: dict of DataFrames saved via `run_sql(..., save_as=...)`
            - `OUTPUT_DIR`: directory path where charts should be saved as PNGs
              (e.g., `plt.savefig(f"{OUTPUT_DIR}/my_chart.png", bbox_inches="tight")`).
        Always `print()` the exact numbers/tables you want to inspect.
        """
        with state._py_lock:
            state.py_globals["dfs"] = state.dfs
            before_pngs = {p.name: p.stat().st_mtime for p in state.output_dir.glob("*.png")}
            stdout_buf = io.StringIO() 

            try:
                with contextlib.redirect_stdout(stdout_buf):
                    exec(code, state.py_globals)
            except Exception:
                plt.close("all")
                return f"Python Error:\n{_truncate_text(traceback.format_exc())}"
            finally:
                plt.close("all")

            after_pngs = {p.name: p.stat().st_mtime for p in state.output_dir.glob("*.png")}
            new_or_updated = [
                str(state.output_dir / name)
                for name, mtime in sorted(after_pngs.items())
                if name not in before_pngs or mtime > before_pngs[name]
            ]
            for path in new_or_updated:
                if path not in state.charts:
                    state.charts.append(path)

        output = stdout_buf.getvalue().strip()
        parts = []
        if output:
            parts.append(_truncate_text(output))
        if new_or_updated:
            parts.append("Saved chart(s):\n" + "\n".join(f"- {p}" for p in new_or_updated))
        if not parts:
            parts.append("Executed successfully (no stdout).")
        return "\n\n".join(parts)

    return [list_tables, describe_table, run_sql, run_python]
