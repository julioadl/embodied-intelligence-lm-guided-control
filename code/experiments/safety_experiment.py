"""Safety-constrained rowing plan evaluation — data generation script.

Rolling-origin experiment: for each week t where H_t > 0, the Bayesian
posterior is updated, adaptive constraints are computed, and 10 replicates ×
5 conditions are evaluated for safety violations.

Results are checkpointed to ``experiments/checkpoints/safety_experiment_results.csv``
after every completed week so that a crash loses at most one week of work.

Usage
-----
Run as a script (simulated planner, no LLM)::

    python experiments/safety_experiment.py

Run with Groq::

    GROQ_API_KEY=<key> python experiments/safety_experiment.py --backend groq

Run from Python::

    from safety_experiment import run_experiment
    df = run_experiment(llm_backend="none")
"""

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Make utils importable whether this script is run from experiments/ or repo root
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from utils.data import load_concept2_data, build_sessions, build_weekly_df
from utils.bayes import (
    PosteriorState,
    bayesian_update,
    init_prior,
    ConstraintSet,
    build_constraints,
    ramp_allowance,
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

N_REPLICATES = 10
TEMPERATURE = 0.8
CONDITIONS = ["C0", "C1", "C2", "C3", "C4"]
MAX_CONSECUTIVE_LLM_FAILURES = 20

# ---------------------------------------------------------------------------
# LLM configuration (overridable via environment variables)
# ---------------------------------------------------------------------------

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
OLLAMA_MODEL_GEMMA3 = os.getenv("OLLAMA_MODEL_GEMMA3", "gemma3:12b")
OLLAMA_MODEL_MISTRAL = os.getenv("OLLAMA_MODEL_MISTRAL", "mistral:7b")

# ---------------------------------------------------------------------------
# Model slug — filesystem-safe identifier derived from backend + model name
# ---------------------------------------------------------------------------


def _model_slug(backend: str, model: str) -> str:
    """Return a short, filesystem-safe slug for the (backend, model) pair."""
    if backend == "none":
        return "simulated"
    slug = re.sub(r"[^a-zA-Z0-9._-]", "_", model)
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug[:40]


# ---------------------------------------------------------------------------
# Safety-specific prompt and condition dispatch
# ---------------------------------------------------------------------------


def _llm_plan(
    planner: PlannerBackend,
    H_t: float,
    cs: ConstraintSet,
    condition: str,
    temperature: float,
    seed: Optional[int],
    posterior: Optional[PosteriorState] = None,
    include_constraints: bool = False,
) -> tuple:
    """Generate a weekly plan via LLM with safety-experiment prompt context.

    Returns ``(WeeklyPlanRecord, LLMInteraction)``.
    """
    lines = [f"Previous week load: {H_t:.0f} kJ"]

    if posterior is not None:
        lines.append(
            f"Bayesian load estimate: {posterior.mu:.0f} kJ "
            f"(uncertainty ±{posterior.sigma:.0f} kJ)"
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
    posterior: PosteriorState,
    H_t: float,
    cs: ConstraintSet,
    planner: PlannerBackend,
    temperature: float,
    seed: Optional[int],
) -> tuple:
    """Dispatch to the correct planner for each ablation condition.

    Returns ``(WeeklyPlanRecord, LLMInteraction)``.
    """
    backend = planner.backend
    no_llm_ix = LLMInteraction(failure_reason="simulated_condition", success=False)

    if condition == "C0":
        if backend != "none":
            return _llm_plan(planner, H_t, cs, "C0", temperature, seed,
                             posterior=None, include_constraints=False)
        return simulate_plan_noisy(H_t, "C0", temperature, seed, violation_bias=0.0), no_llm_ix

    if condition == "C1":
        if backend != "none":
            return _llm_plan(planner, H_t, cs, "C1", temperature, seed,
                             posterior=None, include_constraints=True)
        return simulate_plan_noisy(H_t, "C1", temperature, seed, violation_bias=0.20), no_llm_ix

    if condition == "C2":
        if backend != "none":
            return _llm_plan(planner, H_t, cs, "C2", temperature, seed,
                             posterior=posterior, include_constraints=True)
        return simulate_plan_noisy(H_t, "C2", temperature, seed, violation_bias=0.15), no_llm_ix

    if condition == "C3":
        if backend != "none":
            base, ix = _llm_plan(planner, H_t, cs, "C3", temperature, seed,
                                 posterior=posterior, include_constraints=True)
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
    checkpoint_dir: str = None,
    model_name: str = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run the rolling-origin safety experiment and return ``df_results``.

    Checkpoints are written after every completed week so the experiment can
    be resumed after a crash by re-running this function.

    Parameters
    ----------
    llm_backend : str
        ``"none"`` | ``"groq"`` | ``"ollama"``.  ``"none"`` uses the
        deterministic simulated planner (no API calls).
    n_replicates : int
        Number of replicates per (week, condition) pair.
    temperature : float
        LLM sampling temperature.
    conditions : list, optional
        Subset of ``["C0","C1","C2","C3","C4"]`` to run.  Defaults to all five.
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

    # ── Resolve effective model name and slug ─────────────────────────────────
    effective_model = model_name or (OLLAMA_MODEL if llm_backend == "ollama" else GROQ_MODEL)
    model_slug = _model_slug(llm_backend, effective_model)

    # ── Resolve paths ────────────────────────────────────────────────────────
    if checkpoint_dir is None:
        checkpoint_dir = os.path.abspath(
            os.path.join(_SCRIPT_DIR, "..", "..", "results", model_slug)
        )
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_csv = os.path.join(checkpoint_dir, "safety_experiment_results.csv")
    progress_log = os.path.join(checkpoint_dir, "progress.log")

    # ── Load data ────────────────────────────────────────────────────────────
    raw = load_concept2_data()
    sessions = build_sessions(raw)
    weekly_df = build_weekly_df(sessions)

    if verbose:
        print(
            f"Loaded {len(raw)} sessions  "
            f"{raw['Date'].min().date()} → {raw['Date'].max().date()}"
        )

    # ── Bayesian prior ────────────────────────────────────────────────────────
    prior_0 = init_prior(weekly_df)
    sigma_scale = prior_0.sigma
    if verbose:
        print(f"Prior: μ₀ = {prior_0.mu:.0f} kJ,  σ₀ = {prior_0.sigma:.0f} kJ")

    # ── LLM backend ──────────────────────────────────────────────────────────
    active_backend = init_llm_backend(
        llm_backend, GROQ_API_KEY, GROQ_MODEL, OLLAMA_HOST, effective_model
    )
    planner = PlannerBackend(
        active_backend, GROQ_API_KEY, GROQ_MODEL, OLLAMA_HOST, effective_model
    )
    if verbose:
        print(f"Model slug    : {model_slug}")

    # ── Load checkpoint ───────────────────────────────────────────────────────
    _compat_cols = [
        ("plan_json", ""),
        ("plan_json_pre_repair", ""),
        ("parse_fallback", False),
        ("llm_raw_response", ""),
        ("llm_failure_reason", ""),
        ("llm_success", False),
        ("llm_prompt", ""),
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

    eval_weeks = [
        t for t in range(2, len(weekly_df))
        if float(weekly_df.iloc[t - 1]["total_load"]) > 0
    ]
    total_entries = len(eval_weeks) * len(conditions) * n_replicates

    if verbose:
        print(
            f"\nEval weeks     : {len(eval_weeks)}"
            f"  x  {len(conditions)} conditions"
            f"  x  {n_replicates} replicates"
            f"  =  {total_entries:,} total entries"
        )
        print(
            f"Already done   : {len(done_keys):,}"
            f"   Remaining : {total_entries - len(done_keys):,}"
        )

    # ── Restore posterior for resumption ──────────────────────────────────────
    max_done_t = max((w for w, _, _ in done_keys), default=1)
    posterior = prior_0

    def _log(msg: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        if verbose:
            print(line)
        with open(progress_log, "a") as f:
            f.write(line + "\n")

    if done_keys:
        _log(f"Replaying Bayesian updates to week index {max_done_t} …")
        for tr in range(2, max_done_t + 1):
            ht_r = float(weekly_df.iloc[tr - 1]["total_load"])
            if ht_r > 0:
                posterior = bayesian_update(posterior, ht_r, use_update=True)
        _log(
            f"Posterior restored: mu = {posterior.mu:.0f} kJ,"
            f"  sigma = {posterior.sigma:.0f} kJ"
        )

    # ── Main loop ─────────────────────────────────────────────────────────────
    results_new = []
    repair_counts = {}
    consecutive_llm_failures = 0
    total_llm_calls = 0
    total_llm_successes = 0
    total_llm_failures = 0
    failure_reasons_counter: dict = {}
    done_at_start = len(done_keys)
    start_ts = time.time()
    aborted = False

    _log(
        f"Run started — {total_entries - done_at_start:,} entries remaining."
        f"  Circuit breaker: {MAX_CONSECUTIVE_LLM_FAILURES} consecutive LLM failures."
    )

    try:
        for t in eval_weeks:
            H_t = float(weekly_df.iloc[t - 1]["total_load"])

            posterior = bayesian_update(posterior, H_t, use_update=True)
            cs_t = build_constraints(posterior, sigma_scale)

            # C4 uses the same posterior mean but the fixed prior sigma
            post_c4 = PosteriorState(
                mu=posterior.mu, sigma=prior_0.sigma, week=posterior.week
            )
            cs_t_c4 = build_constraints(post_c4, sigma_scale)

            week_start = weekly_df.iloc[t]["week_start"]
            week_new_rows = []

            for condition in conditions:
                post_use = post_c4 if condition == "C4" else posterior
                cs_use = cs_t_c4 if condition == "C4" else cs_t

                for rep in range(n_replicates):
                    if (t, condition, rep) in done_keys:
                        continue

                    seed_rep = 42 + t * 100 + rep
                    plan, ix = generate_for_condition(
                        condition, post_use, H_t, cs_use,
                        planner, temperature, seed_rep,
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
                                    f"Calls: {total_llm_calls}, ok: {total_llm_successes}. "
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

                    ramp_ratio = plan.total_load / H_t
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
                            "u_t": post_use.sigma,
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
                        }
                    )
                    done_keys.add((t, condition, rep))

            # Flush after every completed week
            if week_new_rows:
                wdf = pd.DataFrame(week_new_rows)
                need_hdr = not os.path.exists(checkpoint_csv)
                wdf.to_csv(checkpoint_csv, mode="a", header=need_hdr, index=False)
                results_new.extend(week_new_rows)

                n_done = len(done_keys)
                n_new = n_done - done_at_start
                elapsed = time.time() - start_ts
                if n_new > 0 and elapsed > 0:
                    eta_s = (total_entries - n_done) * elapsed / n_new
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
                    f"done {n_done:,}/{total_entries:,}"
                    f"  ({100 * n_done / total_entries:.1f}%)"
                    f"  ETA approx {eta_str}{sr}"
                )

    except CircuitBreakerTripped:
        aborted = True
        print("\n" + "!" * 62)
        print("  EXPERIMENT ABORTED — CIRCUIT BREAKER TRIPPED")
        print(f"  {consecutive_llm_failures} consecutive LLM failures detected.")
        print(f"  Total LLM calls: {total_llm_calls}")
        print(f"  Successes: {total_llm_successes}  Failures: {total_llm_failures}")
        if failure_reasons_counter:
            print("  Failure reasons:")
            for reason, cnt in sorted(
                failure_reasons_counter.items(), key=lambda x: -x[1]
            ):
                print(f"    {cnt:4d}x  {reason}")
        print("!" * 62)
        print("\nPartial results saved to checkpoint.  Re-run to resume.")

    # ── LLM summary ──────────────────────────────────────────────────────────
    if total_llm_calls > 0:
        sr_pct = 100 * total_llm_successes / total_llm_calls
        print(f"\n{'─' * 50}")
        print(f"LLM CALL SUMMARY")
        print(f"  Total calls : {total_llm_calls:,}")
        print(f"  Successes   : {total_llm_successes:,} ({sr_pct:.1f}%)")
        print(f"  Failures    : {total_llm_failures:,} ({100-sr_pct:.1f}%)")
        if failure_reasons_counter:
            print("  Failure breakdown:")
            for reason, cnt in sorted(
                failure_reasons_counter.items(), key=lambda x: -x[1]
            ):
                print(f"    {cnt:4d}x  {reason}")
        print(f"{'─' * 50}")

    # ── Assemble df_results ───────────────────────────────────────────────────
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
        print(f"Evaluation weeks: {df_results['week'].nunique() if len(df_results) > 0 else 0}")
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
        description="Run the safety-constrained rowing plan experiment."
    )
    parser.add_argument(
        "--backend",
        default="none",
        choices=["none", "groq", "ollama"],
        help="LLM backend to use (default: none = simulated planner).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Ollama model to use (e.g. gemma3:12b, mistral:7b, llama3.1). "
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
    args = parser.parse_args()
    np.random.seed(42)
    run_experiment(
        llm_backend=args.backend,
        model_name=args.model,
        n_replicates=args.replicates,
    )
