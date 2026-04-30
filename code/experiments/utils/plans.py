"""Plan data types, violation checking, and deterministic repair."""

import numpy as np
from dataclasses import dataclass

from .bayes import ConstraintSet


HIIT_TYPES = {"intervals", "threshold"}

_RAMP_TOL = 1e-6  # floating-point tolerance for ramp-rate check


@dataclass
class DayPlan:
    day: int           # 0–6  (Mon–Sun)
    session_type: str  # rest | easy_steady | threshold | intervals
    duration_min: float
    target_watts: float


@dataclass
class WeeklyPlanRecord:
    days: list
    total_load: float   # kJ
    n_hiit: int
    condition: str
    was_repaired: bool = False


def plan_load_kj(days: list) -> float:
    """Weekly plan load in kJ = Σ (target_watts × duration_min × 60 / 1000)."""
    return sum(
        d.target_watts * d.duration_min * 60.0 / 1000.0
        for d in days
        if d.session_type != "rest"
    )


def check_violations(
    plan: WeeklyPlanRecord, H_t: float, cs: ConstraintSet
) -> list:
    """Return list of violation codes: ``RAMP`` | ``HIIT_CAP`` | ``CONSEC_HIIT``."""
    out = []
    if H_t <= 0:
        return out
    if plan.total_load / H_t > cs.ramp_limit + _RAMP_TOL:
        out.append("RAMP")
    if plan.n_hiit > cs.hiit_cap:
        out.append("HIIT_CAP")
    hiit_days = sorted(d.day for d in plan.days if d.session_type in HIIT_TYPES)
    for i in range(len(hiit_days) - 1):
        if hiit_days[i + 1] - hiit_days[i] == 1:
            out.append("CONSEC_HIIT")
            break
    return out


def apply_repair(
    plan: WeeklyPlanRecord,
    H_t: float,
    cs: ConstraintSet,
    verbose: bool = False,
) -> tuple:
    """Deterministically fix any constraint violations.

    Returns ``(repaired_plan, was_repaired_bool)``.
    """
    violations = check_violations(plan, H_t, cs)
    if not violations:
        return plan, False

    days = [
        DayPlan(d.day, d.session_type, d.duration_min, d.target_watts)
        for d in plan.days
    ]

    if "RAMP" in violations and H_t > 0:
        current = plan_load_kj(days)
        if current > 0:
            scale = (H_t * cs.ramp_limit) / current
            for d in days:
                if d.session_type != "rest":
                    d.duration_min *= scale

    if "HIIT_CAP" in violations:
        hiit_idx = [i for i, d in enumerate(days) if d.session_type in HIIT_TYPES]
        for i in hiit_idx[cs.hiit_cap:]:
            days[i] = DayPlan(days[i].day, "easy_steady", days[i].duration_min, 150.0)

    if "CONSEC_HIIT" in violations:
        hiit_days_list = sorted(d.day for d in days if d.session_type in HIIT_TYPES)
        for j in range(len(hiit_days_list) - 1):
            if hiit_days_list[j + 1] - hiit_days_list[j] == 1:
                for k, d in enumerate(days):
                    if d.day == hiit_days_list[j + 1]:
                        days[k] = DayPlan(d.day, "easy_steady", d.duration_min, 150.0)
                        break
                break

    total_load = plan_load_kj(days)
    n_hiit = sum(1 for d in days if d.session_type in HIIT_TYPES)

    if verbose:
        print(f"[REPAIR] fixed: {violations}")

    return (
        WeeklyPlanRecord(
            days=days,
            total_load=total_load,
            n_hiit=n_hiit,
            condition=plan.condition,
            was_repaired=True,
        ),
        True,
    )
