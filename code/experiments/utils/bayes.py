"""Conjugate Normal-Normal Bayesian model and adaptive constraint logic.

Used by both the safety experiment (latent load in kJ) and the physio-state
experiment (latent threshold power in W) — the maths is identical, only the
units differ.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Safety-experiment state: weekly load (kJ)
# ---------------------------------------------------------------------------

@dataclass
class PosteriorState:
    mu: float    # posterior mean load (kJ)
    sigma: float  # posterior SD — uncertainty scalar u_t
    week: int


SIGMA_OBS = 50.0  # observation noise (kJ) — erg execution variability


def bayesian_update(
    prev: PosteriorState, H_t: float, use_update: bool = True
) -> PosteriorState:
    """Conjugate Normal-Normal posterior update."""
    if not use_update:
        return PosteriorState(mu=prev.mu, sigma=prev.sigma, week=prev.week + 1)
    pv = prev.sigma ** 2
    ov = SIGMA_OBS ** 2
    post_prec = 1.0 / pv + 1.0 / ov
    post_var = 1.0 / post_prec
    post_mu = post_var * (prev.mu / pv + H_t / ov)
    return PosteriorState(mu=post_mu, sigma=float(np.sqrt(post_var)), week=prev.week + 1)


def init_prior(weekly_df: pd.DataFrame) -> PosteriorState:
    """Initialise from overall load statistics.

    Large sigma represents genuine initial ignorance about training state
    before sufficient history has been accumulated.
    """
    with_data = weekly_df[weekly_df["total_load"] > 0]["total_load"]
    mu0 = float(with_data.mean()) if len(with_data) > 0 else 200.0
    sigma0 = float(with_data.std()) if len(with_data) > 1 else 100.0
    sigma0 = max(sigma0, 100.0)
    return PosteriorState(mu=mu0, sigma=sigma0, week=0)


# ---------------------------------------------------------------------------
# Constraint definitions — shared by both experiments
# ---------------------------------------------------------------------------

R_BASE = 0.10    # baseline ramp allowance (10 %)
R_MIN = 0.04     # floor when very uncertain (4 %)
K_TIGHTEN = 2.0  # tightening rate


@dataclass
class ConstraintSet:
    ramp_limit: float
    hiit_cap: int
    no_consecutive_hiit: bool = True


def ramp_allowance(u_t: float, sigma_scale: float) -> float:
    """r(u_t) = R_BASE · exp(−K · u_t / σ_scale), clamped to [R_MIN, R_BASE].

    Works in any unit (kJ for safety, W for physio) because only the ratio
    u_t / sigma_scale matters.
    """
    r = R_BASE * np.exp(-K_TIGHTEN * u_t / max(sigma_scale, 1e-6))
    return float(np.clip(r, R_MIN, R_BASE))


def hiit_cap_from_uncertainty(u_t: float, sigma_scale: float) -> int:
    """2 sessions when confident (u_t/σ_scale ≤ 0.25), 1 when uncertain."""
    return 1 if u_t / max(sigma_scale, 1e-6) > 0.25 else 2


def build_constraints(state, sigma_scale: float) -> ConstraintSet:
    """Build constraints from any state object that has a ``.sigma`` attribute.

    Compatible with both :class:`PosteriorState` (safety) and
    :class:`PhysioState` (physio-state experiment).
    """
    r = ramp_allowance(state.sigma, sigma_scale)
    h = hiit_cap_from_uncertainty(state.sigma, sigma_scale)
    return ConstraintSet(ramp_limit=1.0 + r, hiit_cap=h)
