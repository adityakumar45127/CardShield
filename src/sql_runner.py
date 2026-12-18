"""Phase 2: Structured SQL query parser, validator, and PostgreSQL runner.

Reads annotated queries marked with `-- @query: ID | Title` from
`sql/fraud_analysis.sql` and `sql/credit_risk_analysis.sql`, optionally
validating syntax metadata without a database connection or executing them
against PostgreSQL and saving real results to CSV.

Usage:
    python -m src.sql_runner --validate-only
    python -m src.sql_runner --suite fraud --export
    python -m src.sql_runner --suite all --query-id F01 --query-id C02
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import REPORTS_DIR, SQL_DIR, DatabaseConfig, configure_logging

logger = configure_logging("cardshield.sql_runner")

QUERY_HEADER_RE = re.compile(r"^--\s*@query:\s*([A-Z]\d{2})\s*\|\s*(.+)$")
REQUIRED_METADATA_TAGS = (
    "Business Question:",
    "Techniques:",
    "Explanation:",
    "Result Interpretation:",
    "Business Implication:",
)

SQL_FILES = {
    "fraud": SQL_DIR / "fraud_analysis.sql",
    "credit": SQL_DIR / "credit_risk_analysis.sql",
}


@dataclass(frozen=True)
class NamedQuery:
    """Single documented SQL query parsed from a CardShield SQL script."""

    query_id: str
    title: str
    suite: str
    metadata_block: str
    sql: str

    def missing_metadata_tags(self) -> list[str]:
        """Return any required documentation tags absent from the query header."""
        return [tag for tag in REQUIRED_METADATA_TAGS if tag not in self.metadata_block]


def parse_sql_queries(sql_path: Path, suite: str) -> list[NamedQuery]:
    """Parse annotated `-- @query:` blocks from a `.sql` file."""
    lines = sql_path.read_text(encoding="utf-8").splitlines()
    queries: list[NamedQuery] = []

    current_id: str | None = None
    current_title = ""
    meta_lines: list[str] = []
    sql_lines: list[str] = []
    in_header_comments = False

    def _flush() -> None:
        if current_id is None:
            return
        statement = "\n".join(sql_lines).strip()
        queries.append(
            NamedQuery(
                query_id=current_id,
                title=current_title,
                suite=suite,
                metadata_block="\n".join(meta_lines),
                sql=statement,
            )
        )

    for line in lines:
        match = QUERY_HEADER_RE.match(line.strip())
        if match:
            _flush()
            current_id = match.group(1)
            current_title = match.group(2).strip()
            meta_lines = []
            sql_lines = []
            in_header_comments = True
            continue

        if current_id is None:
            continue

        stripped = line.strip()
        if in_header_comments and stripped.startswith("--"):
            meta_lines.append(stripped)
        elif in_header_comments and not stripped:
            continue
        else:
            in_header_comments = False
            sql_lines.append(line)

    _flush()
    return queries


def load_suites(suite: str) -> list[NamedQuery]:
    """Load parsed queries for 'fraud', 'credit', or 'all'."""
    selected = list(SQL_FILES.keys()) if suite == "all" else [suite]
    all_queries: list[NamedQuery] = []
    for name in selected:
        all_queries.extend(parse_sql_queries(SQL_FILES[name], suite=name))
    return all_queries


def has_balanced_parens(sql: str) -> bool:
    """Lightweight parenthesis-balance check ignoring single-quoted SQL literals."""
    depth = 0
    in_single_quote = False
    i = 0
    while i < len(sql):
        ch = sql[i]
        if ch == "'":
            if in_single_quote and i + 1 < len(sql) and sql[i + 1] == "'":
                i += 2
                continue
            in_single_quote = not in_single_quote
        elif not in_single_quote:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    return False
        i += 1
    return depth == 0 and not in_single_quote


def validate_queries(queries: list[NamedQuery]) -> list[str]:
    """Validate query ID uniqueness, documentation completeness, and basic SQL syntax."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    for q in queries:
        if q.query_id in seen_ids:
            errors.append(f"Duplicate query ID: {q.query_id}")
        seen_ids.add(q.query_id)

        missing = q.missing_metadata_tags()
        if missing:
            errors.append(f"{q.query_id} missing metadata tags: {missing}")

        if not q.sql or not q.sql.rstrip().endswith(";"):
            errors.append(f"{q.query_id} SQL statement is empty or missing trailing semicolon.")

        if not has_balanced_parens(q.sql):
            errors.append(f"{q.query_id} has unbalanced parentheses or unclosed quotes.")

    return errors


def execute_queries(
    queries: list[NamedQuery],
    db_config: DatabaseConfig,
    export_dir: Path | None = None,
    preview_rows: int = 10,
) -> None:
    """Execute selected queries against PostgreSQL and optionally export CSV outputs."""
    from sqlalchemy import create_engine, text

    engine = create_engine(db_config.build_url())
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)

    with engine.connect() as conn:
        for q in queries:
            logger.info("Running [%s] %s", q.query_id, q.title)
            df = pd.read_sql_query(text(q.sql), conn)
            print(f"\n=== [{q.query_id}] {q.title} ({len(df)} rows) ===")
            if df.empty:
                print("(0 rows returned)")
            else:
                print(df.head(preview_rows).to_string(index=False))
            if export_dir is not None:
                out_file = export_dir / f"{q.query_id}_{q.suite}.csv"
                df.to_csv(out_file, index=False)
                logger.info("Exported %s", out_file)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Validate or run CardShield SQL analytics queries.")
    parser.add_argument("--suite", choices=["fraud", "credit", "all"], default="all")
    parser.add_argument("--query-id", action="append", help="Optional specific query ID(s), e.g., F01.")
    parser.add_argument("--validate-only", action="store_true", help="Validate SQL files without DB access.")
    parser.add_argument("--export", action="store_true", help="Export query outputs to reports/sql_outputs/.")
    parser.add_argument("--preview-rows", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    queries = load_suites(args.suite)
    if args.query_id:
        wanted = {qid.upper() for qid in args.query_id}
        queries = [q for q in queries if q.query_id in wanted]

    errors = validate_queries(queries)
    if errors:
        for err in errors:
            logger.error("Validation error: %s", err)
        raise SystemExit(1)

    logger.info("Validated %d SQL queries cleanly.", len(queries))
    if args.validate_only:
        for q in queries:
            print(f"[{q.query_id}] ({q.suite}) {q.title}")
        return

    export_dir = REPORTS_DIR / "sql_outputs" if args.export else None
    execute_queries(queries, DatabaseConfig(), export_dir=export_dir, preview_rows=args.preview_rows)


if __name__ == "__main__":
    main()
