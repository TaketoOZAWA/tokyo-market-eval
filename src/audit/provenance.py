"""Process and code provenance tracking for auditable inference runs."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.audit.store import get_git_sha
from src.ingest.common import PROJECT_ROOT

_TRACKED_PACKAGES = ("duckdb", "pandas", "numpy", "lightgbm", "catboost", "scikit-learn")
_SRC_LAYERS = ("ingest", "features", "models", "audit")
_EXPECTED_WARMUP_COLS = frozenset({"price_lag_364d", "price_yoy_ratio", "price_yoy_fwd_log_ret"})


def default_runs_path(log_path: Path) -> Path:
    """Return process audit ledger path co-located with the forecast ledger."""
    return log_path.with_name("runs.jsonl")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_files(paths: Sequence[Path], root: Path = PROJECT_ROOT) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        if not p.is_file():
            continue
        try:
            rel = str(p.resolve().relative_to(root.resolve()))
        except ValueError:
            rel = str(p)
        h.update(rel.encode("utf-8") + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def compute_eval_sha256(root: Path = PROJECT_ROOT) -> str:
    """Compute a deterministic SHA-256 over all Python files in protected eval/."""
    eval_dir = root / "eval"
    files = sorted(eval_dir.rglob("*.py")) if eval_dir.exists() else []
    return _sha256_files(files, root=root)


def _git_output(args: Sequence[str]) -> str:
    try:
        out = subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=5, check=True
        )
        return out.stdout.strip()
    except Exception:
        return ""


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            versions[pkg] = "unknown"
    return versions


def _rel_path_label(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def collect_code_provenance(
    config_path: Path, config: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Capture git state, code/eval hashes, config snapshot, and runtime versions."""
    branch = _git_output(["rev-parse", "--abbrev-ref", "HEAD"]) or "unknown"
    porcelain = _git_output(["status", "--porcelain"])
    dirty_files = [ln[3:].strip() for ln in porcelain.splitlines() if ln.strip()][:20]
    src_dir = PROJECT_ROOT / "src"
    src_fp = {layer: _sha256_files(sorted((src_dir / layer).rglob("*.py"))) for layer in _SRC_LAYERS if (src_dir / layer).exists()}
    predict_files = sorted(src_dir.glob("predict*.py"))
    src_fp["predict"] = _sha256_files(predict_files) if predict_files else "missing"

    cfg_sha = _sha256_bytes(config_path.read_bytes()) if config_path.exists() else "missing"
    cfg_snap = (
        {k: config.get(k) for k in ("run_id", "horizons", "data", "features", "model") if k in config}
        if config is not None
        else None
    )
    return {
        "git_sha": get_git_sha(),
        "git_branch": branch,
        "git_dirty": bool(dirty_files),
        "dirty_files": dirty_files,
        "protected_eval_sha256": compute_eval_sha256(),
        "src_fingerprint": src_fp,
        "config_path": _rel_path_label(config_path),
        "config_sha256": cfg_sha,
        "config_snapshot": cfg_snap,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "package_versions": _package_versions(),
    }


def summarize_data_snapshot(
    panel_df: pd.DataFrame,
    weather_df: pd.DataFrame | None,
    origins_df: pd.DataFrame | None,
    *,
    db_path: Path,
    as_of: date,
) -> dict[str, Any]:
    """Summarize loaded tables, compute a deterministic fingerprint, and check causality."""
    p_dt = pd.to_datetime(panel_df["date"])
    p_min = p_dt.min().date()
    p_max = p_dt.max().date()
    w_rows = len(weather_df) if weather_df is not None else 0
    w_max = pd.to_datetime(weather_df["date"]).max().date() if (weather_df is not None and not weather_df.empty) else None
    o_rows = len(origins_df) if origins_df is not None else 0
    o_max = pd.to_datetime(origins_df["date"]).max().date() if (origins_df is not None and not origins_df.empty) else None

    price_sum = float(pd.to_numeric(panel_df["observed_mid_price"], errors="coerce").fillna(0.0).sum())
    qty_sum = float(pd.to_numeric(panel_df["observed_quantity_kg"], errors="coerce").fillna(0.0).sum())
    fp_raw = f"{len(panel_df)}|{p_min}|{p_max}|{price_sum:.2f}|{qty_sum:.2f}|{w_rows}|{w_max}"
    weather_lag = (p_max - w_max).days if w_max is not None else None
    return {
        "db_path": _rel_path_label(db_path), "panel_rows": len(panel_df),
        "panel_min_date": p_min.isoformat(), "panel_max_date": p_max.isoformat(),
        "n_items": int(panel_df["item"].nunique()) if "item" in panel_df.columns else 0,
        "origins_rows": o_rows, "weather_rows": w_rows,
        "weather_max_date": w_max.isoformat() if w_max is not None else None,
        "weather_lag_days": weather_lag,
        "data_fingerprint": _sha256_bytes(fp_raw.encode("utf-8")),
        "causality_checks": {
            "panel_max_le_as_of": p_max <= as_of,
            "weather_max_le_as_of": (w_max <= as_of) if w_max is not None else True,
            "origins_max_le_as_of": (o_max <= as_of) if o_max is not None else True,
        },
    }


def summarize_horizon_trace(
    horizon: int,
    feat_cols: Sequence[str],
    train_df: pd.DataFrame,
    latest_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    *,
    feature_sec: float,
    fit_sec: float,
    predict_sec: float,
    as_of: date,
    model_type: str,
) -> dict[str, Any]:
    """Summarize feature schema, NaN health, timings, and safety gates for one horizon."""
    cols = list(feat_cols)
    feat_sha = _sha256_bytes(",".join(cols).encode("utf-8"))
    nan_rates = train_df[cols].isna().mean() if (cols and not train_df.empty) else pd.Series(dtype=float)
    max_nan = round(float(nan_rates.max()), 4) if not nan_rates.empty else 0.0
    high_nan = sorted(k for k, v in nan_rates.items() if k not in _EXPECTED_WARMUP_COLS and float(v) > 0.20)[:15]
    latest_nan = sorted(c for c in cols if c in latest_df.columns and latest_df[c].isna().any())[:15]

    train_max_target = pd.to_datetime(train_df["target_date"]).max().date() if not train_df.empty else None
    non_cross = bool(
        ((pred_df["q10"] <= pred_df["q50"]) & (pred_df["q50"] <= pred_df["q90"])).all()
    ) if not pred_df.empty else True
    p_vals = pd.to_numeric(pred_df["pred_price"], errors="coerce").to_numpy(dtype=np.float64) if not pred_df.empty else np.array([])
    all_fin_pos = bool(np.all(np.isfinite(p_vals) & (p_vals > 0))) if p_vals.size else True
    return {
        "horizon_days": horizon, "model_type": model_type,
        "n_features": len(cols), "feature_cols_sha256": feat_sha,
        "train_rows": len(train_df),
        "train_min_origin": pd.to_datetime(train_df["origin_date"]).min().date().isoformat() if not train_df.empty else None,
        "train_max_origin": pd.to_datetime(train_df["origin_date"]).max().date().isoformat() if not train_df.empty else None,
        "train_max_target": train_max_target.isoformat() if train_max_target is not None else None,
        "n_forecast_rows": len(pred_df),
        "feature_sec": round(feature_sec, 3), "fit_sec": round(fit_sec, 3), "predict_sec": round(predict_sec, 3),
        "max_train_nan_rate": max_nan, "high_nan_features": high_nan, "latest_nan_features": latest_nan,
        "train_targets_le_as_of": (train_max_target <= as_of) if train_max_target is not None else True,
        "non_crossing_quantiles": non_cross, "all_finite_positive": all_fin_pos,
    }


class RunTracker:
    """Collect structured execution metadata for one inference run."""

    def __init__(
        self, config_path: Path, cli_args: Mapping[str, Any] | None = None, *, run_id: str | None = None
    ) -> None:
        self.config_path = config_path
        self.cli_args = dict(cli_args or {})
        self.started_dt = datetime.now().astimezone()
        self.run_id = run_id or config_path.stem
        self.forecast_id = f"{self.started_dt.strftime('%Y%m%dT%H%M%S')}_{self.run_id}_{get_git_sha()}"
        self.code: dict[str, Any] | None = None
        self.data_snapshot: dict[str, Any] | None = None
        self.stages: list[dict[str, Any]] = []
        self.horizons: dict[str, dict[str, Any]] = {}

    def set_code(self, config: Mapping[str, Any] | None = None) -> None:
        if config is not None and config.get("run_id"):
            self.run_id = str(config["run_id"])
            self.forecast_id = f"{self.started_dt.strftime('%Y%m%dT%H%M%S')}_{self.run_id}_{get_git_sha()}"
        self.code = collect_code_provenance(self.config_path, config=config)

    def add_stage(self, name: str, duration_sec: float, *, status: str = "ok", meta: dict[str, Any] | None = None) -> None:
        self.stages.append({"name": name, "duration_sec": round(duration_sec, 3), "status": status, "meta": meta or {}})

    def set_data(self, snapshot: dict[str, Any]) -> None:
        self.data_snapshot = snapshot

    def add_horizon(self, trace: dict[str, Any]) -> None:
        self.horizons[str(trace["horizon_days"])] = trace

    def finalize(
        self, status: str, *, error: BaseException | None = None, failed_stage: str | None = None,
        n_forecast_rows: int = 0, as_of: date | None = None,
    ) -> dict[str, Any]:
        if self.code is None:
            self.code = collect_code_provenance(self.config_path, config=None)
        finished_dt = datetime.now().astimezone()
        warnings: list[str] = []
        if self.code.get("git_dirty"):
            warnings.append("dirty_worktree")
        if self.data_snapshot:
            lag = self.data_snapshot.get("weather_lag_days")
            if lag is not None and int(lag) > 5:
                warnings.append("weather_lag_gt_5d")
            if not all(self.data_snapshot.get("causality_checks", {}).values()):
                warnings.append("causality_violation")
        for h_trace in self.horizons.values():
            if h_trace.get("high_nan_features"):
                warnings.append("high_nan_features")
            if h_trace.get("latest_nan_features"):
                warnings.append("latest_nan_features")
            if not h_trace.get("train_targets_le_as_of") or not h_trace.get("non_crossing_quantiles") or not h_trace.get("all_finite_positive"):
                warnings.append("causality_violation")
        err_info = {"type": type(error).__name__, "message": str(error)[:500]} if error is not None else None
        return {
            "schema_version": 1,
            "forecast_id": self.forecast_id,
            "run_id": self.run_id,
            "status": status,
            "started_at": self.started_dt.isoformat(timespec="seconds"),
            "finished_at": finished_dt.isoformat(timespec="seconds"),
            "duration_sec": round((finished_dt - self.started_dt).total_seconds(), 3),
            "as_of": as_of.isoformat() if as_of is not None else None,
            "n_forecast_rows": n_forecast_rows,
            "cli_args": self.cli_args,
            "code": self.code,
            "data_snapshot": self.data_snapshot,
            "stages": self.stages,
            "horizons": self.horizons,
            "warnings": sorted(set(warnings)),
            "failed_stage": failed_stage,
            "error": err_info,
        }


def append_run_log(runs_path: Path, record: Mapping[str, Any]) -> Path:
    """Append one process audit JSON line to runs.jsonl."""
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    with runs_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
    return runs_path


def load_run_logs(runs_path: Path, *, run_id: str | None = None) -> list[dict[str, Any]]:
    """Load process audit records from runs.jsonl (returns [] if missing)."""
    if not runs_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with runs_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            if run_id is not None and rec.get("run_id") != run_id:
                continue
            rows.append(rec)
    return rows
