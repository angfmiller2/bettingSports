#!/bin/bash
# Stage 3 runner script
# Usage: ./scripts/run_stage3.sh [RESULTS_CSV]
#   RESULTS_CSV: Path to historical results CSV (defaults to latest data/history/results_*.csv)

set -e

# Check if python3 is available
if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 not found. Please install Python 3."
    exit 1
fi

# Check if stage2 output exists
STAGE2_CSV="outputs/stage2_discrepancies.csv"
if [ ! -f "$STAGE2_CSV" ]; then
    echo "ERROR: $STAGE2_CSV not found."
    echo "Please run Stage 2 first to generate the discrepancies file."
    exit 1
fi

# Determine results CSV
if [ -n "$1" ]; then
    RESULTS_CSV="$1"
    if [ ! -f "$RESULTS_CSV" ]; then
        echo "ERROR: Results CSV not found: $RESULTS_CSV"
        exit 1
    fi
else
    # Find latest results CSV by modified time
    RESULTS_CSV=$(ls -t data/history/results_*.csv 2>/dev/null | head -1)
    if [ -z "$RESULTS_CSV" ] || [ ! -f "$RESULTS_CSV" ]; then
        echo "ERROR: No results CSV found in data/history/"
        echo "Please provide a results CSV as the first argument, or run backfill_results.py first."
        exit 1
    fi
    echo "Using latest results CSV: $RESULTS_CSV"
fi

# Run Stage 3
echo "Running Stage 3 model..."
python3 -m src.stage3_model \
    --results_csv "$RESULTS_CSV" \
    --today_stage2_csv "$STAGE2_CSV" \
    --edge_threshold 0.03

