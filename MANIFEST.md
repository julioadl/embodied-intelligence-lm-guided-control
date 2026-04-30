# Manifest and Exclusion Policy

## Scope

This package contains only the rowing/safety project reproducibility assets.

## Included Results Model Slugs

- `gemma3_27b`
- `llama3.3_70b-instruct-q4_K_M`
- `mistral-small3.1_24b`
- `openai_gpt-oss-120b`
- `phi4_14b`
- `qwen2_72b-q2`

## Explicit Exclusions

- Any simulated run/artifact:
  - backend `none`
  - model slug `simulated`
- Any tennis-related data, outputs, scripts, or figures.

## Included Top-Level Content

- `code/experiments/` (scripts, notebook, utils)
- `data/` (Concept2 rowing CSVs)
- `results/` (non-simulated curated outputs)
- `figures/` (non-simulated figure artifacts)
- `requirements.txt`
