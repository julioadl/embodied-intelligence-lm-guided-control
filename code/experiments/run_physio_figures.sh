#!/usr/bin/env bash
# Generate per-model physio figures from physio_state_evaluation.ipynb.
#
# Usage:
#   ./code/experiments/run_physio_figures.sh                    # all slugs in results/
#   ./code/experiments/run_physio_figures.sh gemma3_27b         # one slug only
#   ./code/experiments/run_physio_figures.sh slug1 slug2 ...    # explicit list
#
# For each slug found (or passed), the notebook is executed with MODEL_SLUG
# injected via sed, producing:
#   figures/<slug>/fig1.png … fig13.png
#
# The cross-model comparison section in the notebook always runs automatically,
# so figures/comparison/ is refreshed on every invocation.
#
# Adding a new model requires no changes to this script — just run the
# physio_experiment.py script for the new model, then call this script.

set -euo pipefail
cd "$(dirname "$0")/../.."   # paper_companion root

NB="code/experiments/physio_state_evaluation.ipynb"
CKPT_ROOT="results"

if [[ ! -f "$NB" ]]; then
  echo "ERROR: notebook not found at $NB" >&2
  exit 1
fi

# ── Collect slugs ─────────────────────────────────────────────────────────────
if [[ $# -gt 0 ]]; then
  SLUGS=("$@")
else
  SLUGS=()
  for dir in "$CKPT_ROOT"/*/; do
    csv="${dir}physio_experiment_results.csv"
    if [[ -f "$csv" ]]; then
      SLUGS+=("$(basename "$dir")")
    fi
  done
fi

if [[ ${#SLUGS[@]} -eq 0 ]]; then
  echo "No slugs found under $CKPT_ROOT/ — run physio_experiment.py first." >&2
  exit 1
fi

echo "Slugs to process: ${SLUGS[*]}"
echo ""

# ── Run notebook for each slug ────────────────────────────────────────────────
FAILED=()
for SLUG in "${SLUGS[@]}"; do
  CSV="$CKPT_ROOT/$SLUG/physio_experiment_results.csv"
  if [[ ! -f "$CSV" ]]; then
    echo "WARNING: no checkpoint CSV for slug '$SLUG' — skipping." >&2
    FAILED+=("$SLUG")
    continue
  fi

  echo "=== Generating figures for: $SLUG ==="

  # Write the temp notebook inside code/experiments/ so that nbconvert sets the
  # kernel's CWD there, making utils.* imports and relative paths
  # resolve correctly (nbconvert >= 6 uses the notebook file's directory).
  EXP_ABS="$(pwd)/code/experiments"
  TMP="$EXP_ABS/_tmp_physio_${SLUG}.ipynb"
  # Use Python to inject MODEL_SLUG: sed is unreliable because the notebook
  # JSON stores quotes as \" (backslash-escaped), making shell quoting fragile.
  python3 - "$NB" "$TMP" "$SLUG" <<'PYEOF'
import sys, json, re
src, dst, slug = sys.argv[1], sys.argv[2], sys.argv[3]
with open(src) as f:
    nb = json.load(f)
for cell in nb['cells']:
    # Inject MODEL_SLUG
    cell['source'] = [
        re.sub(r'MODEL_SLUG\s*=\s*"[^"]*"', f'MODEL_SLUG = "{slug}"', line)
        for line in cell.get('source', [])
    ]
    # Strip stale outputs from code cells so nbconvert always starts from a
    # clean state and avoids validation errors from outputs written by older
    # Jupyter versions (e.g. stream outputs missing 'name', display_data
    # missing 'metadata').  Only touch code cells — markdown cells must not
    # carry these fields.
    if cell.get('cell_type') == 'code':
        cell['outputs'] = []
        cell['execution_count'] = None
with open(dst, 'w') as f:
    json.dump(nb, f, indent=1)
PYEOF

  if PYTHONPATH="$EXP_ABS${PYTHONPATH:+:$PYTHONPATH}" \
     jupyter nbconvert --to notebook --execute \
      --ExecutePreprocessor.timeout=600 \
      --ExecutePreprocessor.startup_timeout=60 \
      --output "/tmp/physio_eval_${SLUG}.ipynb" \
      "$TMP" 2>&1; then
    echo "--- Done: figures/$SLUG/"
  else
    echo "WARNING: notebook execution failed for slug '$SLUG'." >&2
    FAILED+=("$SLUG")
  fi

  rm -f "$TMP"
  echo ""
done

# ── Summary ───────────────────────────────────────────────────────────────────
echo "All slugs processed."
echo "Comparison figures: figures/comparison/"

if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo ""
  echo "WARNING: the following slugs failed or were skipped: ${FAILED[*]}" >&2
  exit 1
fi
