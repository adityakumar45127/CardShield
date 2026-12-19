"""Caveat 2: Live PostgreSQL verification, safe setup, and 28-query execution audit.

Never prints or logs credentials. Checks whether `cardshield` exists (creates
only if missing) and checks for existing tables/row counts before loading.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg2
from sqlalchemy import create_engine, text

from src.config import REPORTS_DIR, DatabaseConfig, configure_logging
from src.sql_runner import load_suites, validate_queries

logger = configure_logging("cardshield.validate_postgres")


def check_or_create_database(cfg: DatabaseConfig) -> dict[str, Any]:
    """Connect to PostgreSQL maintenance DB, verify/create `cfg.database`, list tables."""
    conn = psycopg2.connect(
        host=cfg.host, port=cfg.port, dbname="postgres", user=cfg.user, password=cfg.password
    )
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT version();")
            server_version = str(cur.fetchone()[0])
            cur.execute(
                "SELECT datname FROM pg_database WHERE datistemplate = false ORDER BY datname;"
            )
            dbs = [str(r[0]) for r in cur.fetchall()]
            created = False
            if cfg.database not in dbs:
                cur.execute(f'CREATE DATABASE "{cfg.database}";')
                created = True
                logger.info("Created database '%s'.", cfg.database)
            else:
                logger.info("Database '%s' already exists.", cfg.database)
    finally:
        conn.close()

    # Inspect existing non-system tables inside cfg.database
    db_conn = psycopg2.connect(
        host=cfg.host, port=cfg.port, dbname=cfg.database, user=cfg.user, password=cfg.password
    )
    try:
        with db_conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_schema, table_name, table_type
                FROM information_schema.tables
                WHERE table_schema NOT IN ('pg_catalog', 'information_schema')
                ORDER BY table_schema, table_name;
                """
            )
            tables = [{"schema": r[0], "name": r[1], "type": r[2]} for r in cur.fetchall()]
            row_counts: dict[str, int] = {}
            for t in tables:
                if t["type"] == "BASE TABLE":
                    cur.execute(f'SELECT COUNT(*) FROM "{t["schema"]}"."{t["name"]}";')
                    row_counts[f"{t['schema']}.{t['name']}"] = int(cur.fetchone()[0])
    finally:
        db_conn.close()

    return {
        "server_version": server_version,
        "host": cfg.host,
        "port": cfg.port,
        "database": cfg.database,
        "database_created_now": created,
        "existing_tables": tables,
        "existing_row_counts": row_counts,
    }


def run_all_28_queries(cfg: DatabaseConfig, export_dir: Path = REPORTS_DIR / "sql_outputs") -> dict[str, Any]:
    """Execute all 28 SQL queries live against PostgreSQL and log exact outcomes."""
    queries = load_suites("all")
    struct_errors = validate_queries(queries)
    if struct_errors:
        raise ValueError(f"Structural SQL errors before execution: {struct_errors}")

    export_dir.mkdir(parents=True, exist_ok=True)
    engine = create_engine(cfg.build_url())

    query_logs: list[dict[str, Any]] = []
    passed = 0
    failed = 0

    with engine.connect() as conn:
        for q in queries:
            t0 = time.perf_counter()
            try:
                df = pd.read_sql_query(text(q.sql), conn)
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
                out_csv = export_dir / f"{q.query_id}_{q.suite}.csv"
                df.to_csv(out_csv, index=False)

                preview_dict = df.head(3).to_dict(orient="records")
                # Make preview JSON-safe
                safe_preview = json.loads(json.dumps(preview_dict, default=str))
                query_logs.append(
                    {
                        "query_id": q.query_id,
                        "suite": q.suite,
                        "title": q.title,
                        "status": "PASS",
                        "row_count": int(len(df)),
                        "column_count": int(len(df.columns)),
                        "columns": list(df.columns),
                        "elapsed_ms": elapsed_ms,
                        "output_csv": str(out_csv.relative_to(Path.cwd())) if out_csv.is_relative_to(Path.cwd()) else str(out_csv),
                        "sample_rows": safe_preview,
                    }
                )
                passed += 1
                logger.info("PASS [%s] %s (%d rows, %.1f ms)", q.query_id, q.title, len(df), elapsed_ms)
            except Exception as exc:
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
                failed += 1
                err_msg = f"{type(exc).__name__}: {exc}"
                query_logs.append(
                    {
                        "query_id": q.query_id,
                        "suite": q.suite,
                        "title": q.title,
                        "status": "FAIL",
                        "elapsed_ms": elapsed_ms,
                        "error": err_msg,
                    }
                )
                logger.error("FAIL [%s] %s -> %s", q.query_id, q.title, err_msg)

    # Verify table row counts directly
    row_audit: dict[str, int] = {}
    with engine.connect() as conn:
        for fq_table in ("fraud.transactions", "fraud.identities", "credit.clients", "credit.monthly_statements"):
            row_audit[fq_table] = int(conn.execute(text(f"SELECT COUNT(*) FROM {fq_table};")).scalar() or 0)

    report = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": cfg.host,
        "port": cfg.port,
        "database": cfg.database,
        "table_row_counts": row_audit,
        "total_queries": len(queries),
        "passed": passed,
        "failed": failed,
        "queries": query_logs,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "postgresql_validation_report.json"
    md_path = REPORTS_DIR / "postgresql_validation_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# CardShield — Caveat 2: Live PostgreSQL Validation Report",
        "",
        f"- **Database:** `{cfg.database}` on `{cfg.host}:{cfg.port}` (credentials omitted)",
        f"- **Queries Executed Live:** **{passed} / {len(queries)} PASSED** (`{failed}` failed)",
        f"- **Table Row Counts:** `fraud.transactions = {row_audit['fraud.transactions']:,}`, "
        f"`fraud.identities = {row_audit['fraud.identities']:,}`, "
        f"`credit.clients = {row_audit['credit.clients']:,}`, "
        f"`credit.monthly_statements = {row_audit['credit.monthly_statements']:,}`",
        "",
        "| ID | Suite | Status | Rows | Time (ms) | Title |",
        "|---|---|---|---:|---:|---|",
    ]
    for item in query_logs:
        md_lines.append(
            f"| `{item['query_id']}` | {item['suite']} | **{item['status']}** | "
            f"{item.get('row_count', '-')} | {item['elapsed_ms']} | {item['title']} |"
        )
    if failed > 0:
        md_lines.append("")
        md_lines.append("## Failures")
        for item in query_logs:
            if item["status"] == "FAIL":
                md_lines.append(f"- **`{item['query_id']}`**: `{item['error']}`")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("Saved PostgreSQL validation reports to %s and %s", json_path, md_path)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Live PostgreSQL setup check and 28-query runner.")
    parser.add_argument("--check-db", action="store_true")
    parser.add_argument("--run-queries", action="store_true")
    args = parser.parse_args()

    config = DatabaseConfig()
    if args.check_db:
        info = check_or_create_database(config)
        print(json.dumps(info, indent=2))
    if args.run_queries:
        rep = run_all_28_queries(config)
        print(f"Summary: {rep['passed']}/{rep['total_queries']} PASSED, {rep['failed']} FAILED")
        if rep["failed"] > 0:
            raise SystemExit(1)
