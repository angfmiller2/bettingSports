# Conditional Baselines Validation

This guide explains how to validate that conditional baselines are working correctly in Stage 3.

## Overview

Conditional baselines use game context (home/away and rest days) to provide more accurate win probability estimates. They use hierarchical backoff:
- **Level A**: (team, is_home, rest_bucket) - most specific
- **Level B**: (team, is_home)
- **Level C**: (team)
- **Level D**: (league, is_home) - league anchor (fallback)

## Running Stage 3 with Conditional Baselines

```bash
python3 -m src.stage3_model \
  --results_csv data/history/odds_history.csv \
  --historical_results_csv data/history/results_2025-10-01_to_2025-12-22.csv \
  --today_stage2_csv outputs/stage2_discrepancies.csv \
  --edge_threshold 0.03 \
  --min_n 30
```

This will generate `outputs/stage3_edges.csv` with conditional baseline columns:
- `Rest Bucket`: Rest days category (0, 1, 2, or 3+)
- `Baseline Level Used`: Which baseline level was used (A, B, C, or D)

## Validation Steps

### 1. Validate Output Structure

Check that conditional baseline columns are present and distributions are reasonable:

```bash
python3 scripts/validate_stage3_output.py --csv outputs/stage3_edges.csv
```

**Expected Output:**
- Count of moneyline rows
- Baseline Level Used distribution (A/B/C/D percentages)
- Baseline N summary (min/median/mean/max)
- Edge summary (mean |Edge|, max |Edge|)
- Rest bucket spot check (sample of TeamPicked + Rest Bucket + Level)
- Sample view of 15 rows with key columns

**What to Look For:**
- ✅ Baseline Level Used should be mostly A/B/C (not all D)
- ✅ Rest Bucket values should be 0-3
- ✅ TeamPicked should match Home Team (for Side=Home) or Away Team (for Side=Away)
- ⚠️ If >50% use Level D, you may need more historical data

### 2. Compare Conditional vs Unconditional

Run Stage 3 twice (with and without conditional baselines) and compare:

```bash
# Run both versions
./scripts/run_stage3_both.sh

# Compare outputs
python3 scripts/compare_stage3_runs.py \
  --conditional outputs/stage3_edges_conditional.csv \
  --unconditional outputs/stage3_edges_unconditional.csv
```

**Expected Output:**
- Row counts for each version
- Mean |Edge| and max |Edge| for each
- Top 10 discrepancies where conditional and unconditional edges differ most
- Baseline Level Used distribution (conditional only)

**What to Look For:**
- ✅ Conditional edges should differ from unconditional (not identical)
- ✅ Conditional edges may be more conservative (smaller absolute values) due to context-specific baselines
- ✅ Large discrepancies indicate cases where rest/home-away context matters

### 3. Quick Validation (One Command)

To run both conditional and unconditional and compare in one go:

```bash
./scripts/run_stage3_both.sh
```

This script:
1. Runs Stage 3 with conditional baselines → `outputs/stage3_edges_conditional.csv`
2. Runs Stage 3 with unconditional baselines → `outputs/stage3_edges_unconditional.csv`
3. Prints next steps for validation

## Troubleshooting

### "Conditional baseline columns missing" Error

If validation script reports missing columns, conditional baselines were not enabled. Ensure:
- `--historical_results_csv` argument is provided
- The historical results CSV file exists and is readable
- The CSV has required columns: `Date`, `Home Team`, `Away Team`, `Home Goals`, `Away Goals`

### "WARNING: >50% use Level D"

If most rows use Level D (league anchor), this indicates insufficient team-specific history. Consider:
- Reducing `--min_n` threshold (default: 30)
- Adding more historical game results to `--historical_results_csv`
- Checking that historical results cover a reasonable time period (e.g., full season)

### "WARNING: Conditional baselines DISABLED"

This warning appears when `--historical_results_csv` is not provided. This is expected if you want unconditional baselines only. To enable conditional baselines, add the argument.

## Files Reference

- **Output CSV**: `outputs/stage3_edges.csv`
  - Contains edges with conditional baseline columns (if enabled)
- **Validation Script**: `scripts/validate_stage3_output.py`
  - Checks output structure and distributions
- **Comparison Script**: `scripts/compare_stage3_runs.py`
  - Compares conditional vs unconditional outputs
- **Run Both Script**: `scripts/run_stage3_both.sh`
  - Convenience script to run both versions and compare

