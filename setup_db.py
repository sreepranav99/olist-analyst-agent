"""Download the Olist Brazilian E-Commerce dataset via kagglehub and load it into DuckDB."""

from __future__ import annotations

import shutil
from pathlib import Path

import duckdb
import kagglehub

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DB_PATH = ROOT_DIR / "olist.duckdb"

KAGGLE_DATASET = "olistbr/brazilian-ecommerce"

TABLE_FILES: dict[str, str] = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}


def ensure_csvs(data_dir: Path = DATA_DIR) -> None:
    """Ensure all 9 Olist CSV files exist in data_dir, downloading via kagglehub if missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    missing = [fname for fname in TABLE_FILES.values() if not (data_dir / fname).exists()]
    if not missing:
        print(f"All {len(TABLE_FILES)} CSV files already present in {data_dir}.")
        return

    print(f"Downloading '{KAGGLE_DATASET}' via kagglehub...")
    downloaded_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    for fname in TABLE_FILES.values():
        src = downloaded_dir / fname
        dst = data_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    still_missing = [
        fname for fname in TABLE_FILES.values() if not (data_dir / fname).exists()
    ]
    if still_missing:
        raise FileNotFoundError(
            f"Missing expected CSV files after download: {still_missing}"
        )


def build_duckdb(data_dir: Path = DATA_DIR, db_path: Path = DB_PATH) -> None:
    """Load all Olist CSVs into a DuckDB database file."""
    ensure_csvs(data_dir)

    if db_path.exists():
        db_path.unlink()

    conn = duckdb.connect(str(db_path))
    try:
        for table_name, filename in TABLE_FILES.items():
            csv_path = (data_dir / filename).resolve()
            conn.execute(
                f"CREATE TABLE {table_name} AS SELECT * FROM read_csv_auto(?, header=True)",
                [str(csv_path)],
            )
            count = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
            print(f"  Loaded {table_name:<22} -> {count:>9,} rows")
    finally:
        conn.close()

    print(f"\nDuckDB ready at: {db_path}")


if __name__ == "__main__":
    build_duckdb()
