"""Unit tests for Phase 1 schema inspection utilities.

Uses small temporary synthetic files inside pytest's `tmp_path` strictly to
verify script logic. These fixtures are NOT real datasets or model results.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.inspect_schemas import (
    count_csv_rows,
    inspect_ieee_join_coverage,
    inspect_ieee_table,
    inspect_uci_credit,
    summarize_ieee_groups,
)


def test_missing_files_handled_gracefully(tmp_path: Path) -> None:
    """Missing datasets should return status='missing' instead of crashing."""
    missing_csv = tmp_path / "does_not_exist.csv"
    missing_xls = tmp_path / "does_not_exist.xls"

    ieee_res = inspect_ieee_table(missing_csv)
    assert ieee_res["status"] == "missing"

    uci_res = inspect_uci_credit(xls_path=missing_xls, csv_path=missing_csv)
    assert uci_res["status"] == "missing"

    join_res = inspect_ieee_join_coverage(missing_csv, missing_csv)
    assert join_res["status"] == "skipped"


def test_ieee_table_and_join_coverage(tmp_path: Path) -> None:
    """Verify row count, uniqueness, fraud rate, ordering, and join coverage."""
    tx_path = tmp_path / "train_transaction.csv"
    id_path = tmp_path / "train_identity.csv"

    tx_df = pd.DataFrame(
        {
            "TransactionID": [101, 102, 103, 104],
            "isFraud": [0, 1, 0, 0],
            "TransactionDT": [100, 200, 300, 86500],
            "TransactionAmt": [50.0, 250.0, 10.0, 75.5],
            "ProductCD": ["W", "C", "W", "H"],
            "card1": [1000, 1001, 1002, 1003],
            "C1": [1.0, 2.0, None, 1.0],
            "V1": [None, None, None, 1.0],
        }
    )
    id_df = pd.DataFrame(
        {
            "TransactionID": [102, 104, 999],
            "id_01": [-5.0, -10.0, -1.0],
            "DeviceType": ["mobile", "desktop", "mobile"],
        }
    )
    tx_df.to_csv(tx_path, index=False)
    id_df.to_csv(id_path, index=False)

    assert count_csv_rows(tx_path) == 4
    tx_res = inspect_ieee_table(tx_path, sample_rows=10)
    assert tx_res["status"] == "ok"
    assert tx_res["row_count"] == 4
    assert tx_res["transaction_id_unique"] is True
    assert tx_res["fraud_rate_pct_full"] == 25.0
    assert tx_res["transaction_dt_is_monotonic"] is True

    join_res = inspect_ieee_join_coverage(tx_path, id_path)
    assert join_res["matched_transactions"] == 2
    assert join_res["pct_transactions_with_identity"] == 50.0
    assert join_res["unmatched_identity_ids"] == 1


def test_uci_undocumented_code_detection(tmp_path: Path) -> None:
    """Verify undocumented codes in EDUCATION, MARRIAGE, and PAY_0 are flagged."""
    csv_path = tmp_path / "default_of_credit_card_clients.csv"
    df = pd.DataFrame(
        {
            "ID": [1, 2, 3],
            "LIMIT_BAL": [20000, 120000, 50000],
            "EDUCATION": [2, 0, 5],
            "MARRIAGE": [1, 2, 0],
            "PAY_0": [-1, 0, -2],
            "default payment next month": [1, 0, 0],
        }
    )
    df.to_csv(csv_path, index=False)

    res = inspect_uci_credit(xls_path=tmp_path / "missing.xls", csv_path=csv_path)
    assert res["status"] == "ok"
    assert res["row_count"] == 3
    assert res["id_unique"] is True
    assert res["undocumented_code_checks"]["EDUCATION_undocumented_codes"] == [0, 5]
    assert res["undocumented_code_checks"]["MARRIAGE_undocumented_codes"] == [0]
    assert res["undocumented_code_checks"]["PAY_0_undocumented_codes"] == [-2, 0]


def test_summarize_ieee_groups() -> None:
    """Verify IEEE column family grouping helper."""
    cols = ["TransactionID", "isFraud", "TransactionDT", "card1", "C1", "D1", "M1", "V1", "id_01", "DeviceInfo"]
    groups = summarize_ieee_groups(cols)
    assert groups["keys_and_target"] == 2
    assert groups["core_transaction"] == 1
    assert groups["card"] == 1
    assert groups["C_count_features"] == 1
    assert groups["D_timedelta_features"] == 1
    assert groups["M_match_features"] == 1
    assert groups["V_vesta_features"] == 1
    assert groups["id_features"] == 1
    assert groups["device_features"] == 1
