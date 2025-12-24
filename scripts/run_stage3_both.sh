#!/bin/bash
# Run Stage 3 twice: once with conditional baselines, once without.
# Outputs: outputs/stage3_edges_conditional.csv and outputs/stage3_edges_unconditional.csv

set -e

# Check for python3
if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 not found. Please install Python 3.11+ or activate your venv."
    exit 1
fi

# Check for required files
if [ ! -f "outputs/stage2_discrepancies.csv" ]; then
    echo "ERROR: outputs/stage2_discrepancies.csv not found. Run Stage 2 first."
    exit 1
fi

RESULTS_CSV="${1:-data/history/results_2025-10-01_to_2025-12-22.csv}"
ODDS_HIST_CSV="${2:-data/history/odds_history.csv}"

if [ ! -f "$RESULTS_CSV" ]; then
    echo "ERROR: Historical results CSV not found: $RESULTS_CSV"
    echo "  Usage: $0 [results_csv] [odds_history_csv]"
    exit 1
fi

if [ ! -f "$ODDS_HIST_CSV" ]; then
    echo "ERROR: Historical odds CSV not found: $ODDS_HIST_CSV"
    echo "  Usage: $0 [results_csv] [odds_history_csv]"
    exit 1
fi

echo "=== Running Stage 3 with Conditional Baselines ==="
python3 -m src.stage3_model \
    --results_csv "$ODDS_HIST_CSV" \
    --historical_results_csv "$RESULTS_CSV" \
    --today_stage2_csv outputs/stage2_discrepancies.csv \
    --edge_threshold 0.03 \
    --min_n 30 \
    --level_a_min_n 100

# Rename output to conditional version
if [ -f "outputs/stage3_edges.csv" ]; then
    mv outputs/stage3_edges.csv outputs/stage3_edges_conditional.csv
    echo "  → Saved to outputs/stage3_edges_conditional.csv"
fi

echo ""
echo "=== Running Stage 3 with Unconditional Baselines Only ==="
python3 -m src.stage3_model \
    --results_csv "$ODDS_HIST_CSV" \
    --today_stage2_csv outputs/stage2_discrepancies.csv \
    --edge_threshold 0.03

# Rename output to unconditional version
if [ -f "outputs/stage3_edges.csv" ]; then
    mv outputs/stage3_edges.csv outputs/stage3_edges_unconditional.csv
    echo "  → Saved to outputs/stage3_edges_unconditional.csv"
fi

echo ""
echo "=== Both runs complete ==="
echo "  Conditional:   outputs/stage3_edges_conditional.csv"
echo "  Unconditional: outputs/stage3_edges_unconditional.csv"
echo ""
echo "Next steps:"
echo "  1. Validate conditional output:"
echo "     python3 scripts/validate_stage3_output.py --csv outputs/stage3_edges_conditional.csv"
echo ""
echo "  2. Compare both outputs:"
echo "     python3 scripts/compare_stage3_runs.py --conditional outputs/stage3_edges_conditional.csv --unconditional outputs/stage3_edges_unconditional.csv"

