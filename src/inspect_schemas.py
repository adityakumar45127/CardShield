"""Phase 1: Memory-efficient schema inspection and sanity checks for CardShield.

Inspects Dataset A (IEEE-CIS Fraud Detection) and Dataset B (UCI Default of
Credit Card Clients) independently, without loading full multi-hundred-MB CSVs
into RAM all at once unless requested.

Usage:
    python -m src.inspect_schemas
    python -m src.inspect_schemas --sample-rows 50000 --output reports/phase1_schema_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    IEEE_TRAIN_IDENTITY,
    IEEE_TRAIN_TRANSACTION,
    REPORTS_DIR,
    UCI_CREDIT_CSV,
    UCI_CREDIT_XLS,
    configure_logging,
)

logger = configure_logging("cardshield.inspect_schemas")


def format_size_mb(path: Path) -> float:
    """Return file size in megabytes rounded to two decimals."""
    return round(path.stat().st_size / (1024 * 1024), 2)


def count_csv_rows(path: Path, chunk_size: int = 1024 * 1024) -> int:
    """Count data rows (excluding header) in a CSV file without loading it into pandas."""
    newlines = 0
    ends_with_newline = True
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            newlines += chunk.count(b"\n")
            ends_with_newline = chunk.endswith(b"\n")
    total_lines = newlines if ends_with_newline else newlines + 1
    return max(0, total_lines - 1)


def summarize_ieee_groups(columns: list[str]) -> dict[str, int]:
    """Group IEEE-CIS columns into documented feature families."""
    groups: dict[str, int] = {
        "keys_and_target": 0,
        "core_transaction": 0,
        "card": 0,
        "address_and_distance": 0,
        "email_domains": 0,
        "C_count_features": 0,
        "D_timedelta_features": 0,
        "M_match_features": 0,
        "V_vesta_features": 0,
        "id_features": 0,
        "device_features": 0,
        "other": 0,
    }
    for col in columns:
        if col in {"TransactionID", "isFraud"}:
            groups["keys_and_target"] += 1
        elif col in {"TransactionDT", "TransactionAmt", "ProductCD"}:
            groups["core_transaction"] += 1
        elif col.startswith("card"):
            groups["card"] += 1
        elif col.startswith(("addr", "dist")):
            groups["address_and_distance"] += 1
        elif col in {"P_emaildomain", "R_emaildomain"}:
            groups["email_domains"] += 1
        elif col.startswith("C") and col[1:].isdigit():
            groups["C_count_features"] += 1
        elif col.startswith("D") and col[1:].isdigit():
            groups["D_timedelta_features"] += 1
        elif col.startswith("M") and col[1:].isdigit():
            groups["M_match_features"] += 1
        elif col.startswith("V") and col[1:].isdigit():
            groups["V_vesta_features"] += 1
        elif col.startswith("id_"):
            groups["id_features"] += 1
        elif col in {"DeviceType", "DeviceInfo"}:
            groups["device_features"] += 1
        else:
            groups["other"] += 1
    return {k: v for k, v in groups.items() if v > 0}


def inspect_ieee_table(path: Path, sample_rows: int = 50_000) -> dict[str, Any]:
    """Inspect a single IEEE-CIS CSV file safely and memory-efficiently."""
    if not path.exists():
        return {
            "status": "missing",
            "path": str(path),
            "message": "File not found. See data/README.md for download instructions.",
        }

    row_count = count_csv_rows(path)
    sample_df = pd.read_csv(path, nrows=sample_rows, low_memory=False)
    columns = sample_df.columns.tolist()
    missing_pct_sample = (sample_df.isna().mean() * 100).round(2)

    result: dict[str, Any] = {
        "status": "ok",
        "path": str(path),
        "file_size_mb": format_size_mb(path),
        "row_count": row_count,
        "column_count": len(columns),
        "sample_rows_inspected": len(sample_df),
        "column_groups": summarize_ieee_groups(columns),
        "dtype_counts_sample": {
            str(k): int(v) for k, v in sample_df.dtypes.value_counts().items()
        },
        "columns_with_gt50pct_missing_sample": int((missing_pct_sample > 50).sum()),
        "columns_with_gt80pct_missing_sample": int((missing_pct_sample > 80).sum()),
        "columns_complete_sample": int((missing_pct_sample == 0).sum()),
    }

    if "TransactionID" in columns:
        ids = pd.read_csv(path, usecols=["TransactionID"])["TransactionID"]
        result["transaction_id_unique"] = bool(ids.is_unique)
        result["transaction_id_nulls"] = int(ids.isna().sum())

    if "isFraud" in columns:
        target = pd.read_csv(path, usecols=["isFraud"])["isFraud"]
        value_counts = {str(k): int(v) for k, v in target.value_counts(dropna=False).items()}
        fraud_rate = float(target.mean()) if len(target) > 0 else 0.0
        result["target_counts_full"] = value_counts
        result["fraud_rate_pct_full"] = round(fraud_rate * 100, 4)

    if "TransactionDT" in columns:
        dt = pd.read_csv(path, usecols=["TransactionDT"])["TransactionDT"]
        result["transaction_dt_min"] = int(dt.min())
        result["transaction_dt_max"] = int(dt.max())
        result["transaction_dt_span_days"] = round((dt.max() - dt.min()) / 86400, 2)
        result["transaction_dt_is_monotonic"] = bool(dt.is_monotonic_increasing)

    return result


def inspect_ieee_join_coverage(
    tx_path: Path, id_path: Path
) -> dict[str, Any]:
    """Verify exact TransactionID join coverage between transaction and identity tables."""
    if not tx_path.exists() or not id_path.exists():
        return {"status": "skipped", "reason": "One or both IEEE-CIS CSV files are missing."}

    tx_ids = pd.read_csv(tx_path, usecols=["TransactionID"])["TransactionID"]
    id_ids = pd.read_csv(id_path, usecols=["TransactionID"])["TransactionID"]

    tx_set = set(tx_ids.dropna().tolist())
    id_set = set(id_ids.dropna().tolist())
    overlap = len(tx_set & id_set)

    return {
        "status": "ok",
        "join_key": "TransactionID",
        "tx_unique_ids": len(tx_set),
        "id_unique_ids": len(id_set),
        "matched_transactions": overlap,
        "pct_transactions_with_identity": round(
            (overlap / len(tx_set) * 100) if tx_set else 0.0, 2
        ),
        "unmatched_identity_ids": len(id_set - tx_set),
    }


def load_uci_raw(xls_path: Path, csv_path: Path) -> tuple[pd.DataFrame | None, Path | None]:
    """Load the local UCI Default of Credit Card Clients file (CSV preferred, then XLS)."""
    if csv_path.exists():
        return pd.read_csv(csv_path), csv_path
    if xls_path.exists():
        # Official UCI .xls file stores column names on the second row (header=1).
        df = pd.read_excel(xls_path, header=1)
        return df, xls_path
    return None, None


def inspect_uci_credit(
    xls_path: Path = UCI_CREDIT_XLS, csv_path: Path = UCI_CREDIT_CSV
) -> dict[str, Any]:
    """Inspect Dataset B (UCI Default of Credit Card Clients)."""
    df, used_path = load_uci_raw(xls_path, csv_path)
    if df is None or used_path is None:
        return {
            "status": "missing",
            "expected_paths": [str(csv_path), str(xls_path)],
            "message": "File not found. See data/README.md for download instructions.",
        }

    # Normalize column whitespace for reliable inspection
    cols = [str(c).strip() for c in df.columns]
    df.columns = cols

    target_candidates = [
        c for c in cols if "default" in c.lower()
    ]
    target_col = target_candidates[0] if target_candidates else None

    result: dict[str, Any] = {
        "status": "ok",
        "path": str(used_path),
        "file_size_mb": format_size_mb(used_path),
        "row_count": int(len(df)),
        "column_count": int(len(cols)),
        "columns": cols,
        "total_missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }

    if "ID" in df.columns:
        result["id_unique"] = bool(df["ID"].is_unique)

    if target_col:
        counts = {str(k): int(v) for k, v in df[target_col].value_counts(dropna=False).items()}
        default_rate = float(df[target_col].mean()) * 100
        result["target_column"] = target_col
        result["target_counts"] = counts
        result["default_rate_pct"] = round(default_rate, 4)

    # Check for well-known undocumented category codes in UCI dataset 350
    anomalies: dict[str, list[Any]] = {}
    if "EDUCATION" in df.columns:
        unexpected = sorted(set(df["EDUCATION"].dropna().unique()) - {1, 2, 3, 4})
        if unexpected:
            anomalies["EDUCATION_undocumented_codes"] = [int(x) for x in unexpected]
    if "MARRIAGE" in df.columns:
        unexpected = sorted(set(df["MARRIAGE"].dropna().unique()) - {1, 2, 3})
        if unexpected:
            anomalies["MARRIAGE_undocumented_codes"] = [int(x) for x in unexpected]
    pay_cols = [c for c in cols if c.upper().startswith("PAY_") and not c.upper().startswith("PAY_AMT")]
    for col in pay_cols:
        unexpected = sorted(set(df[col].dropna().unique()) - {-1, 1, 2, 3, 4, 5, 6, 7, 8, 9})
        if unexpected:
            anomalies[f"{col}_undocumented_codes"] = [int(x) for x in unexpected]
    result["undocumented_code_checks"] = anomalies

    return result


def run_inspection(
    sample_rows: int = 50_000,
    tx_path: Path = IEEE_TRAIN_TRANSACTION,
    id_path: Path = IEEE_TRAIN_IDENTITY,
    uci_xls_path: Path = UCI_CREDIT_XLS,
    uci_csv_path: Path = UCI_CREDIT_CSV,
) -> dict[str, Any]:
    """Run independent schema inspection for both CardShield datasets."""
    logger.info("Inspecting Dataset A: IEEE-CIS Fraud Detection...")
    ieee_tx = inspect_ieee_table(tx_path, sample_rows=sample_rows)
    ieee_id = inspect_ieee_table(id_path, sample_rows=sample_rows)
    ieee_join = inspect_ieee_join_coverage(tx_path, id_path)

    logger.info("Inspecting Dataset B: UCI Default of Credit Card Clients...")
    uci_credit = inspect_uci_credit(xls_path=uci_xls_path, csv_path=uci_csv_path)

    return {
        "methodological_note": (
            "Dataset A (IEEE-CIS) and Dataset B (UCI Credit) are independent datasets "
            "with no shared customer identifiers and must never be joined."
        ),
        "dataset_a_ieee_cis": {
            "train_transaction": ieee_tx,
            "train_identity": ieee_id,
            "join_coverage": ieee_join,
        },
        "dataset_b_uci_credit": uci_credit,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Inspect schemas and basic integrity of CardShield raw datasets."
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=50_000,
        help="Number of rows to sample for dtype/missingness checks on IEEE-CIS CSVs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPORTS_DIR / "phase1_schema_summary.json",
        help="Path to write the JSON schema report.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    report = run_inspection(sample_rows=args.sample_rows)

    print(json.dumps(report, indent=2))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved schema inspection report to %s", args.output)


if __name__ == "__main__":
    main()
