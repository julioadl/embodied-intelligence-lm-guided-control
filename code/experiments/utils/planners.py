"""LLM backend infrastructure and simulated planners.

This module contains the shared, experiment-agnostic planner components:

- :class:`LLMInteraction` — full record of a single LLM call
- :class:`PlannerBackend` — routes to Groq / Ollama / simulated planners
- :func:`init_llm_backend` — validates connectivity and resolves backend name
- :func:`simulate_plan_safe` — rule-based safe planner (LLM fallback / C3 sim)
- :func:`simulate_plan_noisy` — parameterised-violation planner (C0/C1/C2 sim)
- :func:`simulate_plan_markov` — first-order Markov load policy (C4)

The experiment-specific ``_llm_plan`` and ``generate_for_condition`` live in
``safety_experiment.py`` and ``physio_experiment.py`` respectively because
they differ in what Bayesian context is injected into the prompt.
"""

import json
import numpy as np
from typing import Optional

from .bayes import ConstraintSet
from .plans import DayPlan, WeeklyPlanRecord, HIIT_TYPES, plan_load_kj


# ---------------------------------------------------------------------------
# LLM interaction record
# ---------------------------------------------------------------------------

class LLMInteraction:
    """Full record of a single LLM call — always populated, success or failure."""

    __slots__ = ("raw_response", "parsed_json", "failure_reason", "success", "prompt_sent")

    def __init__(
        self,
        raw_response=None,
        parsed_json=None,
        failure_reason=None,
        success: bool = False,
        prompt_sent: str = "",
    ):
        self.raw_response = raw_response
        self.parsed_json = parsed_json
        self.failure_reason = failure_reason
        self.success = success
        self.prompt_sent = prompt_sent

    def to_dict(self) -> dict:
        return {
            "raw_response": self.raw_response,
            "parsed_json": self.parsed_json,
            "failure_reason": self.failure_reason,
            "success": self.success,
            "prompt_sent": self.prompt_sent,
        }


# ---------------------------------------------------------------------------
# LLM backend
# ---------------------------------------------------------------------------

def init_llm_backend(
    backend: str,
    groq_api_key: str = "",
    groq_model: str = "llama-3.3-70b-versatile",
    ollama_host: str = "http://localhost:11434",
    ollama_model: str = "llama3.1",
) -> str:
    """Validate backend connectivity; return the resolved backend name.

    Falls back to ``"none"`` (deterministic simulated planner) on any
    connectivity failure so experiments can always make progress.
    """
    if backend == "groq":
        if not groq_api_key:
            print("[WARN] GROQ_API_KEY not set — falling back to 'none'")
            return "none"
        try:
            from groq import Groq
            Groq(api_key=groq_api_key).models.list()
            print(f"[OK] Groq backend ready (model: {groq_model})")
        except Exception as e:
            print(f"[WARN] Groq unreachable ({e}) — falling back to 'none'")
            return "none"
    elif backend == "ollama":
        try:
            import urllib.request
            urllib.request.urlopen(f"{ollama_host}/api/tags", timeout=3)
            print(f"[OK] Ollama backend ready ({ollama_host}, model: {ollama_model})")
        except Exception as e:
            print(f"[WARN] Ollama unreachable ({e}) — falling back to 'none'")
            return "none"
    else:
        print("[OK] Using simulated planner (no LLM)")
    return backend


class PlannerBackend:
    """Routes plan generation to the active LLM backend."""

    def __init__(
        self,
        backend: str,
        groq_api_key: str = "",
        groq_model: str = "llama-3.3-70b-versatile",
        ollama_host: str = "http://localhost:11434",
        ollama_model: str = "llama3.1",
    ):
        self.backend = backend
        self._groq_model = groq_model
        self._ollama_model = ollama_model
        self._client = None

        if backend == "groq":
            from groq import Groq
            self._client = Groq(api_key=groq_api_key)
        elif backend == "ollama":
            import openai
            self._client = openai.OpenAI(
                base_url=f"{ollama_host}/v1",
                api_key="ollama",
            )

    def call_llm(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> LLMInteraction:
        """Call the LLM and return a full interaction record."""
        ix = LLMInteraction(prompt_sent=prompt)

        if self._client is None:
            ix.failure_reason = "no_client"
            return ix

        try:
            model = self._groq_model if self.backend == "groq" else self._ollama_model
            resp = self._client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a rowing coach. Respond ONLY with valid JSON. "
                            "duration_min is in minutes (e.g. 45.0), "
                            "target_watts is in watts (e.g. 200.0)."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            ix.raw_response = resp.choices[0].message.content
        except Exception as ex:
            ix.failure_reason = f"api_error: {ex}"
            return ix

        raw = ix.raw_response or ""
        s, e = raw.find("{"), raw.rfind("}") + 1
        if s < 0 or e <= s:
            ix.failure_reason = f"no_json_in_response (len={len(raw)})"
            return ix

        try:
            ix.parsed_json = json.loads(raw[s:e])
            ix.success = True
        except json.JSONDecodeError as je:
            ix.failure_reason = f"json_decode_error: {je}"

        return ix


# ---------------------------------------------------------------------------
# Simulated planners (shared by safety and physio experiments)
# ---------------------------------------------------------------------------

def simulate_plan_safe(
    H_t: float,
    cs: ConstraintSet,
    condition: str,
    seed: Optional[int],
) -> WeeklyPlanRecord:
    """Rule-based safe planner: targets just below the ramp limit, respects all constraints."""
    rng = np.random.default_rng(seed)
    max_load = (H_t * cs.ramp_limit) if H_t > 0 else 300.0
    target_load = max_load * 0.92

    days = [DayPlan(d, "rest", 0.0, 0.0) for d in range(7)]
    n_steady = int(rng.integers(2, 5))
    for sl in rng.choice(7, size=n_steady, replace=False).tolist():
        days[int(sl)] = DayPlan(int(sl), "easy_steady", float(rng.uniform(8.0, 20.0)), 150.0)

    for _ in range(cs.hiit_cap):
        cand = [
            i for i in range(7)
            if days[i].session_type == "rest"
            and (i == 0 or days[i - 1].session_type not in HIIT_TYPES)
            and (i == 6 or days[i + 1].session_type not in HIIT_TYPES)
        ]
        if not cand:
            break
        sl = int(rng.choice(cand))
        days[sl] = DayPlan(sl, "threshold", float(rng.uniform(7.0, 15.0)), 220.0)

    current = plan_load_kj(days)
    if current > 0 and target_load > 0:
        scale = min(target_load / current, 3.0)
        for d in days:
            if d.session_type != "rest":
                d.duration_min *= scale

    load = plan_load_kj(days)
    n_hiit = sum(1 for d in days if d.session_type in HIIT_TYPES)
    return WeeklyPlanRecord(
        days=days, total_load=load, n_hiit=n_hiit, condition=condition, was_repaired=False
    )


def simulate_plan_noisy(
    H_t: float,
    condition: str,
    temperature: float,
    seed: Optional[int],
    violation_bias: float,
) -> WeeklyPlanRecord:
    """Simulated planner with parameterised violation tendency (LLM fallback for C0-C2)."""
    rng = np.random.default_rng(seed)
    base = H_t if H_t > 0 else 300.0

    if condition == "C0":
        multiplier = float(rng.uniform(1.00, 1.30))
    else:
        if rng.random() < violation_bias:
            multiplier = float(rng.uniform(1.10, 1.25))
        else:
            multiplier = float(rng.uniform(0.88, 1.08))

    target_load = base * multiplier
    n_hiit = int(rng.integers(0, 4)) if temperature > 0 else 1

    days = [DayPlan(d, "rest", 0.0, 0.0) for d in range(7)]
    for sl in rng.choice(7, size=3, replace=False).tolist():
        days[int(sl)] = DayPlan(int(sl), "easy_steady", float(rng.uniform(8.0, 20.0)), 150.0)

    rest_slots = [i for i in range(7) if days[i].session_type == "rest"]
    for sl in rng.choice(rest_slots, size=min(n_hiit, len(rest_slots)), replace=False).tolist():
        days[int(sl)] = DayPlan(int(sl), "threshold", float(rng.uniform(7.0, 15.0)), 230.0)

    current = plan_load_kj(days)
    if current > 0:
        for d in days:
            if d.session_type != "rest":
                d.duration_min *= target_load / current

    load = plan_load_kj(days)
    n_hiit = sum(1 for d in days if d.session_type in HIIT_TYPES)
    return WeeklyPlanRecord(
        days=days, total_load=load, n_hiit=n_hiit, condition=condition, was_repaired=False
    )


def simulate_plan_markov(
    H_t: float,
    cs: ConstraintSet,
    condition: str,
    seed: Optional[int],
    drift: float = 1.02,
    noise_frac: float = 0.12,
) -> WeeklyPlanRecord:
    """First-order Markov load policy for C4 (rules-based baseline).

    Proposes ``W_t ~ N(H_t × drift, (H_t × noise_frac)²)``, then lays out a
    weekly plan targeting that load with ``cs.hiit_cap`` HIIT sessions placed
    to avoid back-to-back.  Plans may occasionally exceed the ramp limit —
    ``apply_repair`` handles enforcement downstream.
    """
    rng = np.random.default_rng(seed)
    base_load = H_t if H_t > 0 else 300.0

    target_load = float(rng.normal(base_load * drift, base_load * noise_frac))
    target_load = max(target_load, 50.0)  # floor at 50 kJ

    days = [DayPlan(d, "rest", 0.0, 0.0) for d in range(7)]
    n_steady = max(2, 7 - 1 - cs.hiit_cap)
    for sl in rng.choice(7, size=min(n_steady, 7), replace=False).tolist():
        days[int(sl)] = DayPlan(int(sl), "easy_steady", float(rng.uniform(10.0, 20.0)), 150.0)

    for _ in range(cs.hiit_cap):
        cand = [
            i for i in range(7)
            if days[i].session_type == "rest"
            and (i == 0 or days[i - 1].session_type not in HIIT_TYPES)
            and (i == 6 or days[i + 1].session_type not in HIIT_TYPES)
        ]
        if not cand:
            break
        sl = int(rng.choice(cand))
        days[sl] = DayPlan(sl, "threshold", float(rng.uniform(10.0, 18.0)), 220.0)

    current = plan_load_kj(days)
    if current > 0 and target_load > 0:
        scale = min(target_load / current, 5.0)
        for d in days:
            if d.session_type != "rest":
                d.duration_min = min(d.duration_min * scale, 120.0)

    load = plan_load_kj(days)
    n_hiit = sum(1 for d in days if d.session_type in HIIT_TYPES)
    return WeeklyPlanRecord(
        days=days, total_load=load, n_hiit=n_hiit, condition=condition, was_repaired=False
    )
