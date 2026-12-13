"""Load the serving feature table (build_serving's output) into Postgres.

Run with:  DATABASE_URL=... python -m bank_recsys.pipelines.load_features_db

The table is emptied and refilled in one transaction, so the API never sees a
half-loaded table. Rows are sent with COPY, which is much faster than INSERT.
"""

import polars as pl

from bank_recsys.api.db import FEATURES, make_engine
from bank_recsys.api.settings import load_settings

CHUNK_ROWS = 100_000


def load_features(table: pl.DataFrame, database_url: str) -> int:
    """Replace customer_features with `table`. Returns the number of rows loaded."""
    columns = ["customer_id", *FEATURES]
    table = table.select(columns)
    copy_sql = (
        f"COPY customer_features ({', '.join(columns)}) FROM STDIN WITH (FORMAT csv, HEADER true)"
    )
    engine = make_engine(database_url)
    connection = engine.raw_connection()  # the psycopg connection, for COPY
    try:
        with connection.cursor() as cursor:
            cursor.execute("TRUNCATE customer_features")
            for start in range(0, table.height, CHUNK_ROWS):
                with cursor.copy(copy_sql) as copy:
                    copy.write(table.slice(start, CHUNK_ROWS).write_csv().encode())
        connection.commit()
    finally:
        connection.close()
        engine.dispose()
    return table.height


def main() -> None:
    settings = load_settings()
    rows = load_features(pl.read_parquet(settings.features_file), settings.database_url)
    print(f"{rows:,} customers loaded into customer_features from {settings.features_file}")


if __name__ == "__main__":
    main()
