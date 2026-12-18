"""Phase 2: Memory-efficient PostgreSQL data ingestion for CardShield.

Loads Dataset A (IEEE-CIS Fraud Detection) into the `fraud` schema and
Dataset B (UCI Default of Credit Card Clients) into the `credit` schema.
Uses PostgreSQL `COPY FROM STDIN` in chunks for fast, low-memory loading on
student laptops.

Usage:
    python -m src.data_ingestion --init-schema
    python -m src.data_ingestion --dataset credit
    python -m src.data_ingestion --dataset fraud --truncate
    python -m src.data_ingestion --dataset all --truncate --fetch-uci
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import (
    IEEE_TRAIN_IDENTITY,
    IEEE_TRAIN_TRANSACTION,
    SQL_DIR,
    UCI_CREDIT_CSV,
    UCI_CREDIT_XLS,
    DatabaseConfig,
    configure_logging,
)

logger = configure_logging("cardshield.data_ingestion")

SCHEMA_SQL_PATH = SQL_DIR / "schema.sql"

# Exact column lists matching sql/schema.sql
FRAUD_TX_RAW_COLS: list[str] = (
    [
        "TransactionID",
        "isFraud",
        "TransactionDT",
        "TransactionAmt",
        "ProductCD",
        "card1",
        "card2",
        "card3",
        "card4",
        "card5",
        "card6",
        "addr1",
        "addr2",
        "dist1",
        "dist2",
        "P_emaildomain",
        "R_emaildomain",
    ]
    + [f"C{i}" for i in range(1, 15)]
    + [f"D{i}" for i in range(1, 16)]
    + [f"M{i}" for i in range(1, 10)]
)

FRAUD_TX_DB_COLS: list[str] = (
    [
        "transaction_id",
        "is_fraud",
        "transaction_dt",
        "transaction_day",
        "transaction_hour",
        "transaction_amt",
        "product_cd",
        "card1",
        "card2",
        "card3",
        "card4",
        "card5",
        "card6",
        "addr1",
        "addr2",
        "dist1",
        "dist2",
        "p_emaildomain",
        "r_emaildomain",
    ]
    + [f"c{i}" for i in range(1, 15)]
    + [f"d{i}" for i in range(1, 16)]
    + [f"m{i}" for i in range(1, 10)]
)

FRAUD_ID_RAW_COLS: list[str] = (
    ["TransactionID"]
    + [f"id_{i:02d}" for i in range(1, 39)]
    + ["DeviceType", "DeviceInfo"]
)

FRAUD_ID_DB_COLS: list[str] = (
    ["transaction_id"]
    + [f"id_{i:02d}" for i in range(1, 39)]
    + ["device_type", "device_info"]
)

FRAUD_ID_NUMERIC_COLS: set[str] = (
    {f"id_{i:02d}" for i in range(1, 12)}
    | {"id_13", "id_14", "id_17", "id_18", "id_19", "id_20", "id_21", "id_22", "id_24", "id_25", "id_26", "id_32"}
)

CREDIT_CLIENTS_DB_COLS: list[str] = [
    "client_id",
    "limit_bal",
    "sex_raw",
    "sex_label",
    "education_raw",
    "education_label",
    "marriage_raw",
    "marriage_label",
    "age",
    "pay_0",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6",
    "bill_amt1",
    "bill_amt2",
    "bill_amt3",
    "bill_amt4",
    "bill_amt5",
    "bill_amt6",
    "pay_amt1",
    "pay_amt2",
    "pay_amt3",
    "pay_amt4",
    "pay_amt5",
    "pay_amt6",
    "default_next_month",
]

CREDIT_STATEMENTS_DB_COLS: list[str] = [
    "client_id",
    "month_index",
    "statement_month",
    "pay_status",
    "bill_amt",
    "pay_amt",
]

SEX_LABELS = {1: "Male", 2: "Female"}
EDUCATION_LABELS = {
    1: "Graduate School",
    2: "University",
    3: "High School",
    4: "Others",
}
MARRIAGE_LABELS = {1: "Married", 2: "Single", 3: "Others"}

# month_index -> (pay_col, bill_col, pay_amt_col, statement_month)
CREDIT_MONTH_MAP: list[tuple[int, str, str, str, str]] = [
    (1, "pay_0", "bill_amt1", "pay_amt1", "2005-09-01"),
    (2, "pay_2", "bill_amt2", "pay_amt2", "2005-08-01"),
    (3, "pay_3", "bill_amt3", "pay_amt3", "2005-07-01"),
    (4, "pay_4", "bill_amt4", "pay_amt4", "2005-06-01"),
    (5, "pay_5", "bill_amt5", "pay_amt5", "2005-05-01"),
    (6, "pay_6", "bill_amt6", "pay_amt6", "2005-04-01"),
]


def _clean_string_series(series: pd.Series, max_len: int | None = None) -> pd.Series:
    """Trim whitespace, remove embedded null/newline chars, and optionally truncate."""
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.str.replace(r"[\r\n\x00]+", " ", regex=True)
    if max_len is not None:
        cleaned = cleaned.str.slice(0, max_len)
    return cleaned


def transform_transaction_chunk(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean and align a chunk of IEEE-CIS train_transaction.csv to fraud.transactions."""
    missing_cols = [c for c in FRAUD_TX_RAW_COLS if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns in train_transaction.csv: {missing_cols}")

    df = raw_df[FRAUD_TX_RAW_COLS].copy()
    df.columns = [c.lower() for c in df.columns]
    df = df.rename(
        columns={
            "transactionid": "transaction_id",
            "isfraud": "is_fraud",
            "transactiondt": "transaction_dt",
            "transactionamt": "transaction_amt",
            "productcd": "product_cd",
        }
    )

    df["transaction_id"] = pd.to_numeric(df["transaction_id"], errors="raise").astype("int64")
    df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="raise").astype("int16")
    if not df["is_fraud"].isin([0, 1]).all():
        raise ValueError("Invalid isFraud values detected; expected strictly 0 or 1.")

    df["transaction_dt"] = pd.to_numeric(df["transaction_dt"], errors="raise").astype("int64")
    df["transaction_day"] = (df["transaction_dt"] // 86400).astype("int32")
    df["transaction_hour"] = ((df["transaction_dt"] % 86400) // 3600).astype("int16")
    df["transaction_amt"] = pd.to_numeric(df["transaction_amt"], errors="raise").round(2)

    df["card1"] = pd.to_numeric(df["card1"], errors="coerce").astype("Int64")

    for col in ("product_cd", "card4", "card6", "p_emaildomain", "r_emaildomain"):
        df[col] = _clean_string_series(df[col], max_len=100 if "email" in col else 30)
    for col in [f"m{i}" for i in range(1, 10)]:
        df[col] = _clean_string_series(df[col], max_len=10)

    return df[FRAUD_TX_DB_COLS]


def transform_identity_chunk(
    raw_df: pd.DataFrame, valid_transaction_ids: set[int] | None = None
) -> tuple[pd.DataFrame, int]:
    """Clean a chunk of train_identity.csv and optionally drop orphan transaction IDs.

    Returns:
        (cleaned_dataframe, dropped_orphan_count)
    """
    rename_map = {c: c.replace("-", "_").lower() for c in raw_df.columns}
    df = raw_df.rename(columns=rename_map).copy()
    df = df.rename(
        columns={
            "transactionid": "transaction_id",
            "devicetype": "device_type",
            "deviceinfo": "device_info",
        }
    )

    missing_cols = [c for c in FRAUD_ID_DB_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns in train_identity.csv: {missing_cols}")

    df = df[FRAUD_ID_DB_COLS].copy()
    df["transaction_id"] = pd.to_numeric(df["transaction_id"], errors="raise").astype("int64")

    dropped_orphans = 0
    if valid_transaction_ids is not None:
        mask = df["transaction_id"].isin(valid_transaction_ids)
        dropped_orphans = int((~mask).sum())
        df = df.loc[mask].copy()

    for col in FRAUD_ID_NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").round(4)

    for col in FRAUD_ID_DB_COLS:
        if col != "transaction_id" and col not in FRAUD_ID_NUMERIC_COLS:
            max_len = 255 if col == "device_info" else (30 if col == "device_type" else 100)
            df[col] = _clean_string_series(df[col], max_len=max_len)

    return df, dropped_orphans


def transform_uci_clients(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize UCI Default of Credit Card Clients into credit.clients schema."""
    df = raw_df.copy()
    normalized_cols: dict[str, str] = {}
    for col in df.columns:
        clean = str(col).strip().lower().replace(".", "_").replace(" ", "_")
        normalized_cols[col] = clean
    df = df.rename(columns=normalized_cols)

    if "pay_1" in df.columns and "pay_0" not in df.columns:
        df = df.rename(columns={"pay_1": "pay_0"})

    target_candidates = [c for c in df.columns if "default" in c]
    if not target_candidates:
        raise ValueError(f"Could not locate target column in UCI data. Columns: {list(df.columns)}")
    if target_candidates[0] != "default_next_month":
        df = df.rename(columns={target_candidates[0]: "default_next_month"})

    if "id" not in df.columns:
        df.insert(0, "id", range(1, len(df) + 1))

    df = df.rename(
        columns={
            "id": "client_id",
            "sex": "sex_raw",
            "education": "education_raw",
            "marriage": "marriage_raw",
        }
    )

    int_cols = [
        "client_id",
        "sex_raw",
        "education_raw",
        "marriage_raw",
        "age",
        "pay_0",
        "pay_2",
        "pay_3",
        "pay_4",
        "pay_5",
        "pay_6",
        "default_next_month",
    ]
    for col in int_cols:
        if col not in df.columns:
            raise ValueError(f"Missing expected UCI column: {col}")
        df[col] = pd.to_numeric(df[col], errors="raise").astype("int64")

    if not df["default_next_month"].isin([0, 1]).all():
        raise ValueError("Invalid target values in UCI dataset; expected strictly 0 or 1.")

    df["sex_label"] = df["sex_raw"].map(SEX_LABELS).fillna("Undocumented")
    df["education_label"] = df["education_raw"].map(EDUCATION_LABELS).fillna("Undocumented")
    df["marriage_label"] = df["marriage_raw"].map(MARRIAGE_LABELS).fillna("Undocumented")

    money_cols = (
        ["limit_bal"]
        + [f"bill_amt{i}" for i in range(1, 7)]
        + [f"pay_amt{i}" for i in range(1, 7)]
    )
    for col in money_cols:
        df[col] = pd.to_numeric(df[col], errors="raise").round(2)

    return df[CREDIT_CLIENTS_DB_COLS]


def build_credit_monthly_statements(clients_df: pd.DataFrame) -> pd.DataFrame:
    """Unpivot wide 6-month credit client columns into normalized long-format statements."""
    frames: list[pd.DataFrame] = []
    for month_idx, pay_col, bill_col, amt_col, stmt_date in CREDIT_MONTH_MAP:
        part = pd.DataFrame(
            {
                "client_id": clients_df["client_id"].astype("int64"),
                "month_index": month_idx,
                "statement_month": stmt_date,
                "pay_status": clients_df[pay_col].astype("int16"),
                "bill_amt": clients_df[bill_col],
                "pay_amt": clients_df[amt_col],
            }
        )
        frames.append(part)
    result = pd.concat(frames, ignore_index=True)
    return result[CREDIT_STATEMENTS_DB_COLS].sort_values(
        ["client_id", "month_index"]
    ).reset_index(drop=True)


def _get_pg_connection(db_config: DatabaseConfig):
    """Open a psycopg2 connection lazily so pure transform tests need no DB driver."""
    try:
        import psycopg2
    except ImportError as exc:
        raise ImportError(
            "psycopg2-binary is required for PostgreSQL ingestion. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc

    return psycopg2.connect(
        host=db_config.host,
        port=db_config.port,
        dbname=db_config.database,
        user=db_config.user,
        password=db_config.password,
    )


def _copy_dataframe(conn, table_name: str, columns: list[str], df: pd.DataFrame) -> None:
    """Bulk-load a DataFrame into PostgreSQL via COPY FROM STDIN (CSV format)."""
    if df.empty:
        return
    buffer = io.StringIO()
    df.to_csv(buffer, index=False, header=False, na_rep="")
    buffer.seek(0)
    cols_sql = ", ".join(columns)
    copy_sql = f"COPY {table_name} ({cols_sql}) FROM STDIN WITH (FORMAT CSV)"
    with conn.cursor() as cur:
        cur.copy_expert(copy_sql, buffer)


def init_schema(db_config: DatabaseConfig, schema_path: Path = SCHEMA_SQL_PATH) -> None:
    """Execute sql/schema.sql to create fresh fraud and credit schemas/tables."""
    sql_text = schema_path.read_text(encoding="utf-8")
    with _get_pg_connection(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(sql_text)
        conn.commit()
    logger.info("Initialized PostgreSQL schemas and tables from %s", schema_path)


def _load_uci_dataframe(fetch_uci: bool = False) -> pd.DataFrame:
    """Load UCI dataset from local CSV/XLS or optionally fetch via ucimlrepo."""
    if UCI_CREDIT_CSV.exists():
        logger.info("Reading UCI dataset from %s", UCI_CREDIT_CSV)
        return pd.read_csv(UCI_CREDIT_CSV)
    if UCI_CREDIT_XLS.exists():
        logger.info("Reading UCI dataset from %s (header=1)", UCI_CREDIT_XLS)
        return pd.read_excel(UCI_CREDIT_XLS, header=1)
    if fetch_uci:
        logger.info("Downloading UCI Dataset 350 via ucimlrepo...")
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=350)
        # Rename X1..X23 to canonical credit variable names using metadata table
        raw = dataset.data.original.copy()
        if "X1" in raw.columns and dataset.variables is not None:
            meta_map = dict(
                zip(dataset.variables["name"], dataset.variables["description"])
            )
            # Fall back to standard ordered column names for UCI 350
            expected = [
                "ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
                "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
                "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
                "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
                "default payment next month",
            ]
            if len(raw.columns) == len(expected):
                raw.columns = expected
            else:
                logger.warning("Unexpected ucimlrepo schema; metadata keys: %s", list(meta_map)[:5])
        return raw

    raise FileNotFoundError(
        f"UCI dataset not found at {UCI_CREDIT_CSV} or {UCI_CREDIT_XLS}. "
        "Download it (see data/README.md) or re-run with --fetch-uci."
    )


def ingest_fraud(
    db_config: DatabaseConfig,
    chunk_size: int = 50_000,
    truncate: bool = False,
    tx_path: Path = IEEE_TRAIN_TRANSACTION,
    id_path: Path = IEEE_TRAIN_IDENTITY,
) -> None:
    """Chunk-stream IEEE-CIS labeled training data into PostgreSQL fraud schema."""
    if not tx_path.exists():
        raise FileNotFoundError(f"Missing {tx_path}. See data/README.md for download instructions.")
    if not id_path.exists():
        raise FileNotFoundError(f"Missing {id_path}. See data/README.md for download instructions.")

    loaded_tx_ids: set[int] = set()
    total_tx = 0
    total_id = 0
    total_orphans = 0

    with _get_pg_connection(db_config) as conn:
        if truncate:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE fraud.identities, fraud.transactions CASCADE;")
            logger.info("Truncated fraud.identities and fraud.transactions.")

        logger.info("Streaming %s in chunks of %s rows...", tx_path.name, chunk_size)
        reader: Iterable[pd.DataFrame] = pd.read_csv(
            tx_path, usecols=FRAUD_TX_RAW_COLS, chunksize=chunk_size, low_memory=False
        )
        for chunk_idx, raw_chunk in enumerate(reader, start=1):
            clean_tx = transform_transaction_chunk(raw_chunk)
            _copy_dataframe(conn, "fraud.transactions", FRAUD_TX_DB_COLS, clean_tx)
            loaded_tx_ids.update(clean_tx["transaction_id"].tolist())
            total_tx += len(clean_tx)
            logger.info("Loaded fraud.transactions chunk %d (%d rows total)", chunk_idx, total_tx)

        logger.info("Streaming %s in chunks of %s rows...", id_path.name, chunk_size)
        id_reader = pd.read_csv(id_path, chunksize=chunk_size, low_memory=False)
        for chunk_idx, raw_chunk in enumerate(id_reader, start=1):
            clean_id, orphans = transform_identity_chunk(raw_chunk, valid_transaction_ids=loaded_tx_ids)
            _copy_dataframe(conn, "fraud.identities", FRAUD_ID_DB_COLS, clean_id)
            total_id += len(clean_id)
            total_orphans += orphans
            logger.info(
                "Loaded fraud.identities chunk %d (%d rows total, %d orphans skipped)",
                chunk_idx,
                total_id,
                total_orphans,
            )

        with conn.cursor() as cur:
            cur.execute("ANALYZE fraud.transactions; ANALYZE fraud.identities;")
        conn.commit()

    logger.info(
        "Fraud ingestion complete: %d transactions, %d identities (%d orphans skipped).",
        total_tx,
        total_id,
        total_orphans,
    )


def ingest_credit(
    db_config: DatabaseConfig,
    truncate: bool = False,
    fetch_uci: bool = False,
) -> None:
    """Load UCI Default of Credit Card Clients into credit.clients and credit.monthly_statements."""
    raw_df = _load_uci_dataframe(fetch_uci=fetch_uci)
    clients_df = transform_uci_clients(raw_df)
    statements_df = build_credit_monthly_statements(clients_df)

    with _get_pg_connection(db_config) as conn:
        if truncate:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE credit.monthly_statements, credit.clients CASCADE;")
            logger.info("Truncated credit.monthly_statements and credit.clients.")

        _copy_dataframe(conn, "credit.clients", CREDIT_CLIENTS_DB_COLS, clients_df)
        _copy_dataframe(conn, "credit.monthly_statements", CREDIT_STATEMENTS_DB_COLS, statements_df)

        with conn.cursor() as cur:
            cur.execute("ANALYZE credit.clients; ANALYZE credit.monthly_statements;")
        conn.commit()

    logger.info(
        "Credit ingestion complete: %d clients, %d normalized monthly statement rows.",
        len(clients_df),
        len(statements_df),
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Initialize CardShield PostgreSQL schemas and ingest raw datasets."
    )
    parser.add_argument(
        "--init-schema",
        action="store_true",
        help="Run sql/schema.sql (CAUTION: drops and recreates CardShield tables).",
    )
    parser.add_argument(
        "--dataset",
        choices=["fraud", "credit", "all", "none"],
        default="none",
        help="Which independent dataset to load into PostgreSQL.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=50_000,
        help="Chunk size for streaming IEEE-CIS CSV files.",
    )
    parser.add_argument(
        "--truncate",
        action="store_true",
        help="Truncate target tables before loading.",
    )
    parser.add_argument(
        "--fetch-uci",
        action="store_true",
        help="Download UCI Dataset 350 via ucimlrepo if no local file is present.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    db_config = DatabaseConfig()

    if args.init_schema:
        init_schema(db_config)
    if args.dataset in {"fraud", "all"}:
        ingest_fraud(db_config, chunk_size=args.chunk_size, truncate=args.truncate)
    if args.dataset in {"credit", "all"}:
        ingest_credit(db_config, truncate=args.truncate, fetch_uci=args.fetch_uci)
    if not args.init_schema and args.dataset == "none":
        logger.info("Nothing requested. Use --init-schema and/or --dataset fraud|credit|all.")


if __name__ == "__main__":
    main()
