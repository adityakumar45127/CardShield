"""Unit tests for Phase 2 PostgreSQL transforms and SQL query suites.

Uses small synthetic in-memory DataFrames strictly to verify transformation
logic without requiring a live PostgreSQL server or raw datasets.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_ingestion import (
    CREDIT_CLIENTS_DB_COLS,
    CREDIT_STATEMENTS_DB_COLS,
    FRAUD_ID_DB_COLS,
    FRAUD_TX_DB_COLS,
    FRAUD_TX_RAW_COLS,
    build_credit_monthly_statements,
    transform_identity_chunk,
    transform_transaction_chunk,
    transform_uci_clients,
)
from src.sql_runner import load_suites, validate_queries


def test_sql_suites_complete_and_valid() -> None:
    """All 28 SQL queries (16 fraud + 12 credit) must pass structural validation."""
    fraud_queries = load_suites("fraud")
    credit_queries = load_suites("credit")
    assert len(fraud_queries) == 16
    assert len(credit_queries) == 12
    assert len(fraud_queries) + len(credit_queries) >= 25

    errors = validate_queries(fraud_queries + credit_queries)
    assert errors == []


def test_transform_transaction_chunk_derives_day_and_hour() -> None:
    """Verify IEEE transaction column alignment, derived time buckets, and types."""
    row: dict[str, object] = {col: None for col in FRAUD_TX_RAW_COLS}
    row.update(
        {
            "TransactionID": 2987000,
            "isFraud": 1,
            "TransactionDT": 86400 + 3600 * 5 + 42,  # Day 1, Hour 5
            "TransactionAmt": 123.456,
            "ProductCD": " W ",
            "card1": 13926.0,
            "card4": "discover",
            "card6": "credit",
            "P_emaildomain": "gmail.com ",
            "M1": "T",
        }
    )
    out = transform_transaction_chunk(pd.DataFrame([row]))
    assert list(out.columns) == FRAUD_TX_DB_COLS
    assert int(out.loc[0, "transaction_day"]) == 1
    assert int(out.loc[0, "transaction_hour"]) == 5
    assert float(out.loc[0, "transaction_amt"]) == 123.46
    assert out.loc[0, "product_cd"] == "W"
    assert int(out.loc[0, "card1"]) == 13926


def test_transform_transaction_rejects_bad_target() -> None:
    """Non-binary isFraud values should raise a ValueError."""
    row: dict[str, object] = {col: None for col in FRAUD_TX_RAW_COLS}
    row.update(
        {
            "TransactionID": 1,
            "isFraud": 2,
            "TransactionDT": 100,
            "TransactionAmt": 10.0,
        }
    )
    with pytest.raises(ValueError, match="isFraud"):
        transform_transaction_chunk(pd.DataFrame([row]))


def test_transform_identity_filters_orphans() -> None:
    """Orphan identity records absent from fraud.transactions must be skipped."""
    raw_cols = ["TransactionID"] + [f"id-{i:02d}" for i in range(1, 39)] + ["DeviceType", "DeviceInfo"]
    rows = []
    for tx_id in (100, 999):
        item: dict[str, object] = {c: None for c in raw_cols}
        item["TransactionID"] = tx_id
        item["id-01"] = -5.0
        item["DeviceType"] = " desktop "
        item["DeviceInfo"] = "Windows\nChrome"
        rows.append(item)

    cleaned, orphans = transform_identity_chunk(pd.DataFrame(rows), valid_transaction_ids={100})
    assert list(cleaned.columns) == FRAUD_ID_DB_COLS
    assert len(cleaned) == 1
    assert orphans == 1
    assert int(cleaned.loc[0, "transaction_id"]) == 100
    assert cleaned.loc[0, "device_type"] == "desktop"
    assert "\n" not in str(cleaned.loc[0, "device_info"])


def test_transform_uci_and_monthly_statements() -> None:
    """Verify UCI normalization, undocumented code preservation, and 6-row unpivoting."""
    raw = pd.DataFrame(
        [
            {
                "ID": 1,
                "LIMIT_BAL": 20000,
                "SEX": 2,
                "EDUCATION": 0,  # undocumented code
                "MARRIAGE": 0,   # undocumented code
                "AGE": 24,
                "PAY_1": 2,      # tests PAY_1 -> pay_0 alias
                "PAY_2": 0,      # undocumented code
                "PAY_3": -1,
                "PAY_4": -2,     # undocumented code
                "PAY_5": 0,
                "PAY_6": 0,
                "BILL_AMT1": 3913,
                "BILL_AMT2": 3102,
                "BILL_AMT3": 689,
                "BILL_AMT4": 0,
                "BILL_AMT5": 0,
                "BILL_AMT6": 0,
                "PAY_AMT1": 0,
                "PAY_AMT2": 689,
                "PAY_AMT3": 0,
                "PAY_AMT4": 0,
                "PAY_AMT5": 0,
                "PAY_AMT6": 0,
                "default payment next month": 1,
            }
        ]
    )
    clients = transform_uci_clients(raw)
    assert list(clients.columns) == CREDIT_CLIENTS_DB_COLS
    assert int(clients.loc[0, "education_raw"]) == 0
    assert clients.loc[0, "education_label"] == "Undocumented"
    assert clients.loc[0, "marriage_label"] == "Undocumented"
    assert int(clients.loc[0, "pay_0"]) == 2
    assert int(clients.loc[0, "default_next_month"]) == 1

    stmts = build_credit_monthly_statements(clients)
    assert list(stmts.columns) == CREDIT_STATEMENTS_DB_COLS
    assert len(stmts) == 6
    assert list(stmts["month_index"]) == [1, 2, 3, 4, 5, 6]
    assert stmts.loc[0, "statement_month"] == "2005-09-01"
    assert stmts.loc[5, "statement_month"] == "2005-04-01"
