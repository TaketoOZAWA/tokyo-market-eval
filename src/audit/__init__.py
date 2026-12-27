"""Live out-of-sample forecast logging and post-hoc audit diagnostics."""

from src.audit.diagnose import evaluate_forecast_records, load_audit_tables
from src.audit.ledger_db import compact_ledger, is_duckdb_path, migrate_legacy_jsonl_if_needed
from src.audit.ma_eval import build_ma_evaluation, compute_causal_ma_lookup
from src.audit.process_audit import audit_process_runs
from src.audit.provenance import (
    RunTracker,
    append_run_log,
    collect_code_provenance,
    default_runs_path,
    load_run_logs,
)
from src.audit.store import (
    append_forecast_log,
    default_log_path,
    extract_origin_contexts,
    get_git_sha,
    load_forecast_log,
)
from src.audit.summary import build_audit_summary

__all__ = [
    "RunTracker",
    "append_forecast_log",
    "append_run_log",
    "audit_process_runs",
    "build_audit_summary",
    "build_ma_evaluation",
    "collect_code_provenance",
    "compact_ledger",
    "compute_causal_ma_lookup",
    "default_log_path",
    "default_runs_path",
    "evaluate_forecast_records",
    "extract_origin_contexts",
    "get_git_sha",
    "is_duckdb_path",
    "load_audit_tables",
    "load_forecast_log",
    "load_run_logs",
    "migrate_legacy_jsonl_if_needed",
]
