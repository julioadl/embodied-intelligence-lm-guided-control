# Paper Companion: Safety Cannot Emerge from Learning: Why Structural Constraints Are Necessary in AI Health Coaching Systems

This package accompanies the paper on safety-aware LLM planning for rowing training.  
It contains the code, data, results, and figures needed to reproduce the reported experiments for the rowing/safety project.

## Project Overview

The project studies how an LLM can generate weekly rowing plans under explicit safety constraints and uncertainty-aware guidance derived from athlete training history.

Two experimental tracks are included:

- **Safety experiment**: evaluates whether generated weekly plans violate constraints (ramp-rate, HIIT cap, no back-to-back HIIT) across ablation conditions `C0–C4`.
- **Physio-state experiment**: evaluates planning behavior when prompts include inferred aerobic-threshold state and uncertainty, again across `C0–C4`.

Both experiments are run in rolling-origin fashion over Concept2 rowing logs and produce per-week, per-condition, per-replicate outputs.

## Experiment Design

### Common Evaluation Structure

- Evaluation is performed over rolling weekly windows from historical rowing logs.
- Each evaluation week is tested under 5 ablation conditions (`C0` to `C4`).
- Each `(week, condition)` pair is repeated across multiple replicates.
- Main outputs include:
  - planned weekly load (`W_t`)
  - HIIT count (`I_t`)
  - safety violations and violation flags
  - model metadata (`model`, `model_slug`)

### Ablation Conditions (`C0` to `C4`)

- `C0`: LLM receives minimal context (previous-week load only).
- `C1`: `C0` + explicit safety constraints in the prompt.
- `C2`: `C1` + state estimate in prompt:
  - safety experiment: Bayesian load posterior (`mu`, `sigma`)
  - physio experiment: threshold-power state (`F_t`, `sigma_F`)
- `C3`: `C2` + deterministic post-generation repair (`apply_repair`).
- `C4`: rules/Markov baseline + deterministic repair (non-LLM baseline condition).

Interpretation:
- `C0`-`C2` isolate the effect of prompt information.
- `C3` isolates the effect of adding deterministic repair to LLM output.
- `C4` provides a non-LLM reference using the same repair logic.

## Models Included In This Package

This package includes results/figures for the following real-model slugs:

- `openai_gpt-oss-120b`
- `llama3.3_70b-instruct-q4_K_M`
- `gemma3_27b`
- `mistral-small3.1_24b`
- `phi4_14b`
- `qwen2_72b-q2`

These correspond to the model-specific folders under `results/` and `figures/`.

## What This Package Includes

- `code/experiments/`
  - experiment entrypoints:
    - `safety_experiment.py`
    - `physio_experiment.py`
  - figure-generation pipeline:
    - `run_physio_figures.sh`
    - `physio_state_evaluation.ipynb`
  - shared utilities in `utils/`
- `data/`
  - Concept2 rowing exports used by the experiments
- `results/`
  - model-specific result folders for included real-model runs
  - curated aggregate CSVs when available
- `figures/`
  - per-model and comparison figures generated from experiment outputs
- `requirements.txt`
  - Python dependencies

## Scope and Exclusions

- Includes only rowing/safety project assets used for this paper package.
- Excludes simulated-only artifacts (`backend=none`, `model_slug=simulated`).
- Excludes tennis-related assets from other project work.

## Setup

From `paper_companion/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Experiments

Safety experiment (example backend/model):

```bash
python3 code/experiments/safety_experiment.py --backend ollama --model llama3.3:70b-instruct-q4_K_M
```

Physio-state experiment (example backend/model):

```bash
python3 code/experiments/physio_experiment.py --backend ollama --model llama3.3:70b-instruct-q4_K_M
```

Outputs are written under `results/<model_slug>/`.

## Reproducibility Workflow (Start To Finish)

From `paper_companion/`:

1. Install dependencies.
2. Run one or more model configurations for:
   - `code/experiments/safety_experiment.py`
   - `code/experiments/physio_experiment.py`
3. Confirm new CSVs appear in `results/<model_slug>/`.
4. Generate figures with `./code/experiments/run_physio_figures.sh`.
5. Collect outputs from:
   - `results/` for tables/metrics
   - `figures/<model_slug>/` for per-model panels
   - `figures/comparison/` for cross-model comparison plots

Minimal example sequence:

```bash
python3 code/experiments/safety_experiment.py --backend ollama --model llama3.3:70b-instruct-q4_K_M
python3 code/experiments/physio_experiment.py --backend ollama --model llama3.3:70b-instruct-q4_K_M
./code/experiments/run_physio_figures.sh llama3.3_70b-instruct-q4_K_M
```

## Generate Figures

Generate figures for all available model slugs:

```bash
./code/experiments/run_physio_figures.sh
```

Generate figures for one model slug:

```bash
./code/experiments/run_physio_figures.sh openai_gpt-oss-120b
```

Outputs are written to:
- `figures/<model_slug>/` (per-model figures)
- `figures/comparison/` (cross-model comparison figures)

## Directory Guide

- `code/experiments/`: all scripts/notebook needed to rerun analyses
- `data/`: rowing input data used by both experiments
- `results/`: reproducibility outputs (model-specific CSVs + curated aggregates)
- `figures/`: generated figure artifacts used in reporting
- `MANIFEST.md`: explicit inclusion/exclusion policy for this package
