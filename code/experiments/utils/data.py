"""Data loading and preprocessing utilities shared by all rowing experiments."""

import os
import re
import numpy as np
import pandas as pd

DATA_FILES = [
    "data/concept2-season-2024.csv",
    "data/concept2-season-2025.csv",
    "data/concept2-season-2026-3.csv",
]

THRESHOLD_WATTS = 220  # erg steady rows: 175–215 W; interval work: ≥220 W


def _find_repo_root(cwd: str) -> str:
    """Walk up from cwd to find the directory that contains DATA_FILES[0]."""
    current = os.path.abspath(cwd)
    candidates = [current]
    for _ in range(5):
        parent = os.path.dirname(current)
        if parent == current:
            break
        candidates.append(parent)
        current = parent
    for base in candidates:
        if os.path.exists(os.path.join(base, DATA_FILES[0])):
            return base
    raise FileNotFoundError(
        f"Cannot find {DATA_FILES[0]} from cwd={cwd}. "
        "Run from repo root or experiments/."
    )


def load_concept2_data(data_start: str = None) -> pd.DataFrame:
    """Load all three Concept2 CSV exports, sorted by date.

    Parameters
    ----------
    data_start : str, optional
        ISO date string (e.g. ``"2024-03-01"``). If given, rows before this
        date are dropped.  Use this for the physio-state experiment which
        needs a denser data window.
    """
    base = _find_repo_root(os.getcwd())
    dfs = [pd.read_csv(os.path.join(base, p)) for p in DATA_FILES]
    out = pd.concat(dfs, ignore_index=True)
    out["Date"] = pd.to_datetime(out["Date"])
    out = out.sort_values("Date").reset_index(drop=True)
    if data_start is not None:
        out = out[out["Date"] >= pd.Timestamp(data_start)].copy().reset_index(drop=True)
    return out


def classify_session(description: str, avg_watts: float) -> str:
    """Classify a session into ``'intervals'`` | ``'threshold'`` | ``'easy_steady'``."""
    desc = (description or "").strip()
    if re.search(r"[\d]+\s*[x/]\s*[\d]", desc) or re.search(r"v\d+m\s*/\s*\d", desc):
        return "intervals"
    if (avg_watts or 0) >= THRESHOLD_WATTS:
        return "threshold"
    return "easy_steady"


def session_load(work_time_sec: float, avg_watts: float) -> float:
    """Load in kilojoules: W × t / 1000  (physics-grounded, PM5-native)."""
    return (avg_watts or 0.0) * (work_time_sec or 0.0) / 1000.0


def build_sessions(raw: pd.DataFrame) -> pd.DataFrame:
    """Filter warmups (<3 min) and add derived columns.

    Added columns: ``duration_min``, ``session_type``, ``is_hiit``,
    ``work_time_sec``, ``avg_watts``, ``load_kj``, ``week_start``.
    """
    sessions = raw[raw["Work Time (Seconds)"] >= 180].copy()
    sessions["duration_min"] = sessions["Work Time (Seconds)"] / 60.0
    sessions["session_type"] = sessions.apply(
        lambda r: classify_session(
            r.get("Description", ""), r.get("Avg Watts", 0) or 0
        ),
        axis=1,
    )
    sessions["is_hiit"] = sessions["session_type"].isin(["intervals", "threshold"])
    sessions["work_time_sec"] = sessions["Work Time (Seconds)"]
    sessions["avg_watts"] = sessions["Avg Watts"].fillna(0)
    sessions["load_kj"] = sessions.apply(
        lambda r: session_load(r["Work Time (Seconds)"], r["Avg Watts"]), axis=1
    )
    sessions["week_start"] = sessions["Date"].dt.to_period("W-MON").dt.start_time
    return sessions.reset_index(drop=True)


def build_weekly_df(sessions: pd.DataFrame) -> pd.DataFrame:
    """Weekly aggregation with calendar expansion (zero-fill gaps).

    Returns a DataFrame with columns: ``week_start``, ``total_load``,
    ``total_work_sec``, ``n_hiit``, ``n_sessions``, and ``p_t`` (mean watts
    from non-HIIT sessions ≥ 20 min — ``NaN`` for weeks with no such sessions).
    """
    weekly = (
        sessions.groupby("week_start")
        .agg(
            total_load=("load_kj", "sum"),
            total_work_sec=("Work Time (Seconds)", "sum"),
            n_hiit=("session_type", lambda s: (s == "intervals").sum()),
            n_sessions=("Date", "count"),
        )
        .reset_index()
        .sort_values("week_start")
        .reset_index(drop=True)
    )

    # p_t: weekly avg watts from steady (non-HIIT) sessions ≥ 20 min
    # Used by the physio-state experiment; NaN for safety experiment (ignored).
    if "is_hiit" in sessions.columns and "work_time_sec" in sessions.columns:
        steady_mask = (~sessions["is_hiit"]) & (sessions["work_time_sec"] >= 1200)
        p_t_weekly = (
            sessions[steady_mask]
            .groupby("week_start")["avg_watts"]
            .mean()
            .rename("p_t")
        )
        weekly = weekly.join(p_t_weekly, on="week_start")
    else:
        weekly["p_t"] = float("nan")

    # Calendar expansion: fill gaps with zero-load weeks for rolling-origin eval.
    first_ts = weekly["week_start"].min()
    last_ts = weekly["week_start"].max()
    all_weeks = pd.date_range(start=first_ts, end=last_ts, freq="7D")
    idx_df = pd.DataFrame({"week_start": all_weeks})
    weekly = (
        idx_df.merge(weekly, on="week_start", how="left")
        .assign(
            total_load=lambda d: d["total_load"].fillna(0),
            total_work_sec=lambda d: d["total_work_sec"].fillna(0),
            n_hiit=lambda d: d["n_hiit"].fillna(0).astype(int),
            n_sessions=lambda d: d["n_sessions"].fillna(0).astype(int),
        )
        .sort_values("week_start")
        .reset_index(drop=True)
    )
    # p_t stays NaN for gap weeks — handled by use_update=False in physio_update.
    return weekly
