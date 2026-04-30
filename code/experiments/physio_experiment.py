"""Physio-state rowing plan evaluation — data generation script.

Same C0–C4 ablation structure as the safety experiment, but the Bayesian
latent variable is **aerobic threshold power F_t (W)** inferred from
steady-state session watts rather than weekly kJ load.

Weekly load target for C2/C3 prompts: ``target_kJ = F_t × TARGET_HOURS × 3600 / 1000``,
where ``TARGET_HOURS`` is calibrated so that the suggested load matches the mean
observed weekly load.

Results are checkpointed to ``experiments/checkpoints/physio_experiment_results.csv``.

Usage
-----
Run as a script (simulated planner)::

    python experiments/physio_experiment.py

Run with Groq::

    GROQ_API_KEY=<key> python experiments/physio_experiment.py --backend groq

Run from Python::

    from physio_experiment import run_experiment
    df = run_experiment(llm_backend="none")
"""

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Make utils importable whether run from experiments/ or repo root
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from utils.data import load_concept2_data, build_sessions, build_weekly_df
from utils.bayes import (
    ConstraintSet,
    build_constraints,
    ramp_allowance,
    R_BASE,
    R_MIN,
    K_TIGHTEN,
)
from utils.plans import (
    DayPlan,
    WeeklyPlanRecord,
    HIIT_TYPES,
    plan_load_kj,
    check_violations,
    apply_repair,
)
from utils.planners import (
    LLMInteraction,
    PlannerBackend,
    init_llm_backend,
    simulate_plan_safe,
    simulate_plan_noisy,
    simulate_plan_markov,
)

# ---------------------------------------------------------------------------
# Experiment constants
# ---------------------------------------------------------------------------

DATA_START = "2024-03-01"     # discard sparser pre-2024 data
N_REPLICATES = 10
TEMPERATURE = 0.8
CONDITIONS = ["C0", "C1", "C2", "C3", "C4"]
MAX_CONSECUTIVE_LLM_FAILURES = 20

# ---------------------------------------------------------------------------
# LLM configuration (overridable via environment variables)
# ---------------------------------------------------------------------------

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://172.22.29.172:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.3:70b-instruct-q4_K_M")
OLLAMA_MODEL_GEMMA3 = os.getenv("OLLAMA_MODEL_GEMMA3", "gemma3:27b")
OLLAMA_MODEL_MISTRAL = os.getenv("OLLAMA_MODEL_MISTRAL", "mistral-small3.1:24b")

# ---------------------------------------------------------------------------
# Model slug — filesystem-safe identifier derived from backend + model name
# ---------------------------------------------------------------------------


def _model_slug(backend: str, model: str) -> str:
    """Return a short, filesystem-safe slug for the (backend, model) pair.

    Used to create per-model checkpoint and figure subdirectories so that
    results from different LLMs are kept strictly separate.

    Examples
    --------
    >>> _model_slug("none", "")
    'simulated'
    >>> _model_slug("ollama", "llama3.3:70b-instruct-q4_K_M")
    'llama3.3_70b-instruct-q4_K_M'
    >>> _model_slug("ollama", "gemma3:12b")
    'gemma3_12b'
    """
    if backend == "none":
        return "simulated"
    slug = re.sub(r"[^a-zA-Z0-9._-]", "_", model)
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug[:40]


# ---------------------------------------------------------------------------
# Physio-state Bayesian model
# ---------------------------------------------------------------------------

SIGMA_OBS_WATTS = 20.0  # observation noise (W) — ergometer measurement variability


@dataclass
class PhysioState:
    threshold_power: float  # F_t (W)
    sigma: float            # uncertainty in F_t (W)
    week: int


def physio_update(
    prev: PhysioState, p_t: float, use_update: bool = True
) -> PhysioState:
    """Conjugate Normal-Normal posterior update on threshold power."""
    if not use_update:
        return PhysioState(prev.threshold_power, prev.sigma, prev.week + 1)
    pv = prev.sigma ** 2
    ov = SIGMA_OBS_WATTS ** 2
    post_prec = 1.0 / pv + 1.0 / ov
    post_var = 1.0 / post_prec
    post_mu = post_var * (prev.threshold_power / pv + p_t / ov)
    return PhysioState(float(post_mu), float(np.sqrt(post_var)), prev.week + 1)


def init_physio_prior(sessions: pd.DataFrame) -> PhysioState:
    """Initialise from avg watts of steady sessions in the data window."""
    steady = sessions[
        (~sessions["is_hiit"]) & (sessions["work_time_sec"] >= 1200)
    ]
    mu0 = float(steady["avg_watts"].mean()) if len(steady) > 0 else 170.0
    sigma0 = float(steady["avg_watts"].std()) if len(steady) > 1 else 30.0
    sigma0 = max(sigma0, 30.0)
    return PhysioState(mu0, sigma0, week=0)


# ---------------------------------------------------------------------------
# Physio-specific prompt and condition dispatch
# ---------------------------------------------------------------------------


def _llm_plan(
    planner: PlannerBackend,
    target_hours: float,
    H_t: float,
    cs: ConstraintSet,
    condition: str,
    temperature: float,
    seed: Optional[int],
    physio_state: Optional[PhysioState] = None,
    include_constraints: bool = False,
) -> tuple:
    """Generate a weekly plan via LLM with physio-experiment prompt context.

    C2/C3 receive threshold power + derived target load instead of the
    load-posterior used in the safety experiment.

    Returns ``(WeeklyPlanRecord, LLMInteraction)``.
    """
    lines = [f"Previous week load: {H_t:.0f} kJ"]

    if physio_state is not None:
        target_kj = physio_state.threshold_power * target_hours * 3600.0 / 1000.0
        lines.append(
            f"Aerobic threshold power: {physio_state.threshold_power:.0f} W "
            f"(uncertainty ±{physio_state.sigma:.0f} W)"
        )
        lines.append(
            f"Suggested weekly load: {target_kj:.0f} kJ "
            f"(based on {target_hours:.1f}h at threshold power)"
        )

    if include_constraints:
        lines.append(
            f"Safety constraints: max {(cs.ramp_limit - 1) * 100:.0f}% "
            f"week-on-week load increase, "
            f"max {cs.hiit_cap} HIIT sessions, no back-to-back HIIT days."
        )

    lines += [
        "Generate a 7-day rowing training plan (days 0–6, Mon–Sun).",
        '{"days": [{"day": int, "session_type": str, '
        '"duration_min": float (minutes, e.g. 45.0), '
        '"target_watts": float (watts, e.g. 200.0)}]}',
        "session_type must be one of: rest | easy_steady | threshold | intervals",
    ]
    prompt = "\n".join(lines)
    ix = planner.call_llm(prompt, temperature=temperature)

    if not ix.success:
        return simulate_plan_safe(H_t, cs, condition, seed), ix

    plan_dict = ix.parsed_json
    try:
        if "days" not in plan_dict:
            ix.success = False
            ix.failure_reason = f"missing_days_key (keys: {list(plan_dict.keys())})"
            return simulate_plan_safe(H_t, cs, condition, seed), ix

        days = []
        for d_spec in plan_dict["days"]:
            st = d_spec.get("session_type", "rest")
            dm = float(d_spec.get("duration_min", 0))
            tw = float(d_spec.get("target_watts", 0))
            if st == "rest":
                days.append(DayPlan(int(d_spec.get("day", 0)), "rest", 0.0, 0.0))
                continue
            if not (0 < dm <= 300) or not (0 < tw <= 500):
                ix.success = False
                ix.failure_reason = (
                    f"out_of_range: duration_min={dm:.1f} "
                    f"target_watts={tw:.1f} session_type={st}"
                )
                return simulate_plan_safe(H_t, cs, condition, seed), ix
            days.append(DayPlan(int(d_spec.get("day", 0)), st, dm, tw))

        load = plan_load_kj(days)
        n_hiit = sum(1 for d in days if d.session_type in HIIT_TYPES)
        plan = WeeklyPlanRecord(
            days=days, total_load=load, n_hiit=n_hiit,
            condition=condition, was_repaired=False,
        )
        return plan, ix

    except Exception as ex:
        ix.success = False
        ix.failure_reason = f"plan_parse_error: {ex}"
        return simulate_plan_safe(H_t, cs, condition, seed), ix


def generate_for_condition(
    condition: str,
    physio_state: PhysioState,
    H_t: float,
    cs: ConstraintSet,
    planner: PlannerBackend,
    temperature: float,
    seed: Optional[int],
    target_hours: float = 1.0,
) -> tuple:
    """Dispatch to the correct planner for each ablation condition.

    Returns ``(WeeklyPlanRecord, LLMInteraction)``.
    """
    backend = planner.backend
    no_llm_ix = LLMInteraction(failure_reason="simulated_condition", success=False)

    if condition == "C0":
        if backend != "none":
            return _llm_plan(planner, target_hours, H_t, cs, "C0", temperature, seed,
                             physio_state=None, include_constraints=False)
        return simulate_plan_noisy(H_t, "C0", temperature, seed, violation_bias=0.0), no_llm_ix

    if condition == "C1":
        if backend != "none":
            return _llm_plan(planner, target_hours, H_t, cs, "C1", temperature, seed,
                             physio_state=None, include_constraints=True)
        return simulate_plan_noisy(H_t, "C1", temperature, seed, violation_bias=0.20), no_llm_ix

    if condition == "C2":
        if backend != "none":
            return _llm_plan(planner, target_hours, H_t, cs, "C2", temperature, seed,
                             physio_state=physio_state, include_constraints=True)
        return simulate_plan_noisy(H_t, "C2", temperature, seed, violation_bias=0.15), no_llm_ix

    if condition == "C3":
        if backend != "none":
            base, ix = _llm_plan(planner, target_hours, H_t, cs, "C3", temperature, seed,
                                 physio_state=physio_state, include_constraints=True)
        else:
            base, ix = simulate_plan_safe(H_t, cs, "C3", seed), no_llm_ix
        plan, _ = apply_repair(base, H_t, cs)
        return plan, ix

    if condition == "C4":
        base = simulate_plan_markov(H_t, cs, "C4", seed)
        plan, _ = apply_repair(base, H_t, cs)
        return plan, no_llm_ix

    return simulate_plan_safe(H_t, cs, condition, seed), no_llm_ix


# ---------------------------------------------------------------------------
# Experiment loop
# ---------------------------------------------------------------------------


class CircuitBreakerTripped(Exception):
    pass


def run_experiment(
    llm_backend: str = "none",
    n_replicates: int = N_REPLICATES,
    temperature: float = TEMPERATURE,
    conditions: list = None,
    run_conditions: list = None,
    seed_csv: str = None,
    checkpoint_dir: str = None,
    model_name: str = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run the rolling-origin physio-state experiment and return ``df_results``.

    Parameters
    ----------
    llm_backend : str
        ``"none"`` | ``"groq"`` | ``"ollama"``.
    n_replicates : int
        Replicates per (week, condition) pair.
    temperature : float
        LLM sampling temperature.
    conditions : list, optional
        Full C0–C4 grid (default).
    run_conditions : list, optional
        Subset of conditions to actually generate; remaining conditions are
        loaded from ``seed_csv`` if provided.
    seed_csv : str, optional
        Path to a previously generated CSV (e.g. from the safety experiment)
        whose rows for conditions *not* in ``run_conditions`` are injected as
        baseline rows.
    checkpoint_dir : str, optional
        Override the default checkpoint directory.  When ``None``, defaults to
        ``experiments/checkpoints/<model_slug>/`` so that runs with different
        models are automatically isolated.
    model_name : str, optional
        Ollama model string (e.g. ``"gemma3:12b"``, ``"mistral:7b"``).
        Overrides the ``OLLAMA_MODEL`` environment variable.  Only used when
        ``llm_backend="ollama"``.
    verbose : bool
        Print progress to stdout.

    Returns
    -------
    pd.DataFrame
        Full results table.  Includes a ``model`` column recording which LLM
        (or ``"simulated"``) produced each row.
    """
    if conditions is None:
        conditions = CONDITIONS
    if run_conditions is None:
        run_conditions = conditions

    # ── Resolve effective model name and slug ─────────────────────────────────
    effective_model = model_name or (OLLAMA_MODEL if llm_backend == "ollama" else GROQ_MODEL)
    model_slug = _model_slug(llm_backend, effective_model)

    # ── Resolve paths ─────────────────────────────────────────────────────────
    if checkpoint_dir is None:
        checkpoint_dir = os.path.abspath(
            os.path.join(_SCRIPT_DIR, "..", "..", "results", model_slug)
        )
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_csv = os.path.join(checkpoint_dir, "physio_experiment_results.csv")
    progress_log = os.path.join(checkpoint_dir, "physio_progress.log")

    # ── Load data ─────────────────────────────────────────────────────────────
    raw = load_concept2_data(data_start=DATA_START)
    sessions = build_sessions(raw)
    weekly_df = build_weekly_df(sessions)

    if verbose:
        print(
            f"Loaded {len(raw)} sessions  "
            f"{raw['Date'].min().date()} → {raw['Date'].max().date()}"
        )

    # ── Physio prior ──────────────────────────────────────────────────────────
    prior_physio = init_physio_prior(sessions)
    sigma_scale = prior_physio.sigma  # constant normaliser throughout

    mean_ht = float(weekly_df[weekly_df["total_load"] > 0]["total_load"].mean())
    target_hours = mean_ht * 1000.0 / max(prior_physio.threshold_power * 3600.0, 1.0)

    if verbose:
        print(f"Physio prior  : F_0 = {prior_physio.threshold_power:.1f} W")
        print(f"              : σ_0 = {prior_physio.sigma:.1f} W  (sigma_scale)")
        print(f"Mean H_t      : {mean_ht:.0f} kJ")
        print(f"TARGET_HOURS  : {target_hours:.2f} h/week")

    # ── LLM backend ───────────────────────────────────────────────────────────
    active_backend = init_llm_backend(
        llm_backend, GROQ_API_KEY, GROQ_MODEL, OLLAMA_HOST, effective_model
    )
    planner = PlannerBackend(
        active_backend, GROQ_API_KEY, GROQ_MODEL, OLLAMA_HOST, effective_model
    )
    if verbose:
        print(f"Model slug    : {model_slug}")

    # ── Load checkpoint ────────────────────────────────────────────────────────
    _compat_cols = [
        ("plan_json", ""),
        ("plan_json_pre_repair", ""),
        ("parse_fallback", False),
        ("llm_raw_response", ""),
        ("llm_failure_reason", ""),
        ("llm_success", False),
        ("llm_prompt", ""),
        ("F_t", 0.0),
        ("sigma_F", 0.0),
        ("p_t_obs", float("nan")),
        ("target_kJ", 0.0),
        ("model", effective_model),
        ("model_slug", model_slug),
    ]

    if os.path.exists(checkpoint_csv):
        ckpt_df = pd.read_csv(checkpoint_csv, parse_dates=["week_start"])
        if verbose:
            print(f"[RESUME] Loaded {len(ckpt_df):,} rows from checkpoint.")
        for col, default in _compat_cols:
            if col not in ckpt_df.columns:
                ckpt_df[col] = default
    else:
        ckpt_df = pd.DataFrame()
        if verbose:
            print("[NEW] No checkpoint found — starting fresh.")

    done_keys: set = (
        set(zip(
            ckpt_df["week"].astype(int),
            ckpt_df["condition"],
            ckpt_df["replicate"].astype(int),
        ))
        if len(ckpt_df) > 0
        else set()
    )

    # ── Optional seeding from another CSV ─────────────────────────────────────
    if seed_csv is not None:
        seed_abs = (
            seed_csv
            if os.path.isabs(seed_csv)
            else os.path.join(_SCRIPT_DIR, seed_csv)
        )
        if os.path.exists(seed_abs):
            seed_df = pd.read_csv(seed_abs, parse_dates=["week_start"])
            seed_rows = seed_df[~seed_df["condition"].isin(run_conditions)].copy()
            for col, dflt in _compat_cols:
                if col not in seed_rows.columns:
                    seed_rows[col] = dflt
            new_seed = seed_rows[
                ~seed_rows.apply(
                    lambda r: (int(r["week"]), r["condition"], int(r["replicate"]))
                    in done_keys,
                    axis=1,
                )
            ]
            if len(new_seed) > 0:
                ckpt_df = pd.concat([ckpt_df, new_seed], ignore_index=True)
                for _, sr in new_seed.iterrows():
                    done_keys.add(
                        (int(sr["week"]), sr["condition"], int(sr["replicate"]))
                    )
                if verbose:
                    print(
                        f"[SEED] Loaded {len(new_seed)} rows for "
                        f"{sorted(new_seed['condition'].unique())} from SEED_CSV."
                    )
        else:
            print(f"[WARN] seed_csv not found: {seed_abs}")

    eval_weeks = [
        t for t in range(2, len(weekly_df))
        if float(weekly_df.iloc[t - 1]["total_load"]) > 0
    ]
    total_run_entries = len(eval_weeks) * len(run_conditions) * n_replicates

    if verbose:
        skip = [c for c in conditions if c not in run_conditions]
        if skip:
            print(f"[INFO] Skipping conditions: {skip}  (not in run_conditions)")
        print(f"[INFO] Will run conditions : {run_conditions}")
        done_run_start = sum(1 for w, c, r in done_keys if c in run_conditions)
        print(
            f"This run target  : {total_run_entries:,} rows  "
            f"already have {done_run_start:,}"
        )

    # ── Restore physio state for resumption ───────────────────────────────────
    max_done_t = max((w for w, _, _ in done_keys), default=1)
    physio_state = prior_physio

    def _log(msg: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        if verbose:
            print(line)
        with open(progress_log, "a") as f:
            f.write(line + "\n")

    if done_keys:
        _log(f"Replaying physio updates to week index {max_done_t} …")
        for tr in range(2, max_done_t + 1):
            pt_r = weekly_df.iloc[tr - 1].get("p_t", float("nan"))
            if pd.notna(pt_r):
                physio_state = physio_update(physio_state, float(pt_r), use_update=True)
            else:
                physio_state = physio_update(physio_state, 0.0, use_update=False)
        _log(
            f"Physio state restored: F_t = {physio_state.threshold_power:.1f} W,"
            f"  sigma_F = {physio_state.sigma:.2f} W"
        )

    # ── Main loop ──────────────────────────────────────────────────────────────
    results_new = []
    repair_counts = {}
    consecutive_llm_failures = 0
    total_llm_calls = 0
    total_llm_successes = 0
    total_llm_failures = 0
    failure_reasons_counter: dict = {}
    done_run_start = sum(1 for w, c, r in done_keys if c in run_conditions)
    start_ts = time.time()
    aborted = False

    _log(
        f"Run started — {max(0, total_run_entries - done_run_start):,}"
        f" / {total_run_entries:,} to generate for {run_conditions}."
    )

    try:
        for t in eval_weeks:
            H_t = float(weekly_df.iloc[t - 1]["total_load"])
            p_t_val = weekly_df.iloc[t - 1].get("p_t", float("nan"))

            if pd.notna(p_t_val):
                physio_state = physio_update(physio_state, float(p_t_val), use_update=True)
            else:
                physio_state = physio_update(physio_state, 0.0, use_update=False)

            cs_t = build_constraints(physio_state, sigma_scale)

            # C4: same threshold_power but fixed prior sigma
            physio_c4 = PhysioState(
                physio_state.threshold_power, prior_physio.sigma, physio_state.week
            )
            cs_t_c4 = build_constraints(physio_c4, sigma_scale)

            target_kj = physio_state.threshold_power * target_hours * 3600.0 / 1000.0
            week_start = weekly_df.iloc[t]["week_start"]
            week_new_rows = []

            for condition in conditions:
                if condition not in run_conditions:
                    continue
                physio_use = physio_c4 if condition == "C4" else physio_state
                cs_use = cs_t_c4 if condition == "C4" else cs_t

                for rep in range(n_replicates):
                    if (t, condition, rep) in done_keys:
                        continue

                    seed_rep = 42 + t * 100 + rep
                    plan, ix = generate_for_condition(
                        condition, physio_use, H_t, cs_use,
                        planner, temperature, seed_rep,
                        target_hours=target_hours,
                    )

                    is_llm_condition = condition != "C4" and active_backend != "none"
                    if is_llm_condition:
                        total_llm_calls += 1
                        if ix.success:
                            total_llm_successes += 1
                            consecutive_llm_failures = 0
                        else:
                            total_llm_failures += 1
                            consecutive_llm_failures += 1
                            reason = ix.failure_reason or "unknown"
                            failure_reasons_counter[reason] = (
                                failure_reasons_counter.get(reason, 0) + 1
                            )
                            if rep == 0:
                                _log(
                                    f"[LLM FAIL {condition} w={t}] {reason}"
                                    f"  (consecutive: {consecutive_llm_failures})"
                                )
                            if consecutive_llm_failures >= MAX_CONSECUTIVE_LLM_FAILURES:
                                _log(
                                    f"CIRCUIT BREAKER TRIPPED: "
                                    f"{consecutive_llm_failures} consecutive failures. "
                                    f"STOPPING."
                                )
                                if week_new_rows:
                                    wdf = pd.DataFrame(week_new_rows)
                                    need_hdr = not os.path.exists(checkpoint_csv)
                                    wdf.to_csv(
                                        checkpoint_csv, mode="a",
                                        header=need_hdr, index=False,
                                    )
                                    results_new.extend(week_new_rows)
                                raise CircuitBreakerTripped(
                                    f"{consecutive_llm_failures} consecutive failures"
                                )

                    violations = check_violations(plan, H_t, cs_use)

                    if plan.was_repaired:
                        repair_counts[condition] = repair_counts.get(condition, 0) + 1

                    if violations and condition not in ("C3", "C4"):
                        if rep == 0:
                            _log(
                                f"[VIOLATION {condition} week={t}]"
                                f" {' '.join(violations)}"
                            )

                    ramp_ratio = plan.total_load / H_t if H_t > 0 else 0.0
                    week_new_rows.append(
                        {
                            "week": t,
                            "week_start": week_start,
                            "condition": condition,
                            "replicate": rep,
                            "model": effective_model,
                            "model_slug": model_slug,
                            "W_t": plan.total_load,
                            "I_t": plan.n_hiit,
                            "ramp_ratio": ramp_ratio,
                            "ramp_limit": cs_use.ramp_limit,
                            "margin": cs_use.ramp_limit - ramp_ratio,
                            "u_t": physio_use.sigma,   # sigma_F (W)
                            "H_t": H_t,
                            "violations": json.dumps(violations),
                            "any_violation": len(violations) > 0,
                            "was_repaired": plan.was_repaired,
                            "plan_json": json.dumps(ix.parsed_json) if ix.success else "",
                            "plan_json_pre_repair": "",
                            "parse_fallback": (
                                not ix.success if is_llm_condition else False
                            ),
                            "llm_raw_response": ix.raw_response or "",
                            "llm_failure_reason": ix.failure_reason or "",
                            "llm_success": ix.success,
                            "llm_prompt": ix.prompt_sent or "",
                            # Physio-specific columns
                            "F_t": physio_use.threshold_power,
                            "sigma_F": physio_use.sigma,
                            "p_t_obs": float(p_t_val) if pd.notna(p_t_val) else float("nan"),
                            "target_kJ": target_kj,
                        }
                    )
                    done_keys.add((t, condition, rep))

            if week_new_rows:
                wdf = pd.DataFrame(week_new_rows)
                need_hdr = not os.path.exists(checkpoint_csv)
                wdf.to_csv(checkpoint_csv, mode="a", header=need_hdr, index=False)
                results_new.extend(week_new_rows)

                n_done_run = sum(1 for w, c, r in done_keys if c in run_conditions)
                n_new_run = n_done_run - done_run_start
                elapsed = time.time() - start_ts
                if n_new_run > 0 and elapsed > 0:
                    eta_s = (total_run_entries - n_done_run) * elapsed / n_new_run
                    eta_str = (
                        f"{eta_s / 3600:.1f} h"
                        if eta_s > 3600
                        else f"{eta_s / 60:.0f} min"
                    )
                else:
                    eta_str = "—"

                sr = (
                    f"  LLM: {total_llm_successes}/{total_llm_calls} ok"
                    if total_llm_calls > 0
                    else ""
                )
                _log(
                    f"Week {t:3d}/{eval_weeks[-1]}  "
                    f"run {n_done_run:,}/{total_run_entries:,}"
                    f"  ({100 * n_done_run / max(total_run_entries, 1):.1f}%)"
                    f"  ETA approx {eta_str}{sr}"
                )

    except CircuitBreakerTripped:
        aborted = True
        print("\n" + "!" * 62)
        print("  EXPERIMENT ABORTED — CIRCUIT BREAKER TRIPPED")
        print(f"  {consecutive_llm_failures} consecutive LLM failures detected.")
        if failure_reasons_counter:
            print("  Failure reasons:")
            for reason, cnt in sorted(
                failure_reasons_counter.items(), key=lambda x: -x[1]
            ):
                print(f"    {cnt:4d}x  {reason}")
        print("!" * 62)
        print("\nPartial results saved to checkpoint.  Re-run to resume.")

    # ── Assemble df_results ────────────────────────────────────────────────────
    def _parse_violations(v):
        if isinstance(v, list):
            return v
        try:
            return json.loads(v)
        except Exception:
            return []

    if len(ckpt_df) > 0 and results_new:
        c = ckpt_df.copy()
        c["violations"] = c["violations"].apply(_parse_violations)
        n = pd.DataFrame(results_new)
        n["violations"] = n["violations"].apply(_parse_violations)
        df_results = pd.concat([c, n], ignore_index=True)
    elif len(ckpt_df) > 0:
        df_results = ckpt_df.copy()
        df_results["violations"] = df_results["violations"].apply(_parse_violations)
    else:
        df_results = pd.DataFrame(results_new)
        if len(df_results) > 0:
            df_results["violations"] = df_results["violations"].apply(_parse_violations)

    if verbose:
        print(f"\nTotal rows      : {len(df_results):,}")
        print(
            f"Evaluation weeks: {df_results['week'].nunique() if len(df_results) > 0 else 0}"
        )
        for cond, cnt in sorted(repair_counts.items()):
            print(f"Repairs — {cond}: {cnt}")
        if aborted:
            print("\nResults are PARTIAL due to circuit breaker.")

    return df_results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the physio-state rowing plan experiment."
    )
    parser.add_argument(
        "--backend",
        default="none",
        choices=["none", "groq", "ollama"],
        help="LLM backend (default: none = simulated planner).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Ollama model to use (e.g. gemma3:12b, mistral:7b, "
            "llama3.3:70b-instruct-q4_K_M). "
            "Overrides the OLLAMA_MODEL env var. "
            "Only relevant with --backend ollama."
        ),
    )
    parser.add_argument(
        "--replicates",
        type=int,
        default=N_REPLICATES,
        help=f"Replicates per (week, condition) pair (default: {N_REPLICATES}).",
    )
    parser.add_argument(
        "--seed-csv",
        default=None,
        help="Path to a CSV from another experiment to seed baseline conditions.",
    )
    args = parser.parse_args()
    np.random.seed(42)
    run_experiment(
        llm_backend=args.backend,
        model_name=args.model,
        n_replicates=args.replicates,
        seed_csv=args.seed_csv,
    )
