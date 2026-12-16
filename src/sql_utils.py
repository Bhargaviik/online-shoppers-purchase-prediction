"""Run the SQL files in sql/ against the raw CSV with DuckDB."""
from pathlib import Path

import duckdb
import pandas as pd


def connect(csv_path: Path) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with a table `sessions` loaded unchanged from the raw CSV.

    A table, not a view: with a view DuckDB pushes casts such as
    CAST(Revenue AS INTEGER) into the CSV reader, which fails on 'FALSE'.
    """
    con = duckdb.connect()
    path = Path(csv_path).as_posix().replace("'", "''")
    con.execute(
        "CREATE TABLE sessions AS SELECT * FROM read_csv("
        f"'{path}', header = true, types = {{'Revenue': 'BOOLEAN', 'Weekend': 'BOOLEAN'}})"
    )
    return con


def run_sql_file(con: duckdb.DuckDBPyConnection, sql_path: Path) -> pd.DataFrame:
    """Execute one .sql file and return the result as a DataFrame."""
    return con.execute(Path(sql_path).read_text(encoding="utf-8")).df()
