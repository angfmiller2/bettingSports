#!/usr/bin/env python3
"""
Validate Stage 3 output CSV.

Checks for conditional baseline columns, level distribution, rest buckets,
and provides a sample view of the output.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Validate Stage 3 output CSV for conditional baselines"
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="outputs/stage3_edges.csv",
        help="Path to Stage 3 output CSV (default: outputs/stage3_edges.csv)",
    )
    args = parser.parse_args()
    
    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"ERROR: CSV file not found: {csv_path}")
        return 1
    
    print(f"Reading {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"ERROR: Failed to read CSV: {e}")
        return 1
    
    if df.empty:
        print("ERROR: CSV is empty")
        return 1
    
    print(f"\nTotal rows: {len(df)}")
    
    # Check if conditional baseline columns exist
    required_conditional_cols = ["Rest Bucket", "Baseline Level Used"]
    missing_cols = [col for col in required_conditional_cols if col not in df.columns]
    
    if missing_cols:
        print(f"\nERROR: Conditional baseline columns missing: {missing_cols}")
        print("  This indicates conditional baselines were not run.")
        print("  Run Stage 3 with --historical_results_csv to enable conditional baselines.")
        return 1
    
    # Filter to moneyline markets
    if "Market" not in df.columns:
        print("ERROR: 'Market' column not found")
        return 1
    
    ml_df = df[df["Market"] == "Moneyline"].copy()
    print(f"Moneyline rows: {len(ml_df)}")
    
    if ml_df.empty:
        print("WARNING: No moneyline rows found in CSV")
        return 0
    
    # DATA_ERROR and missing Team/Opponent check
    print("\n=== Data Quality Checks ===")
    data_error_count = 0
    missing_team_count = 0
    missing_opponent_count = 0
    
    if "Flag" in ml_df.columns:
        data_error_count = (ml_df["Flag"] == "DATA_ERROR").sum()
        print(f"  DATA_ERROR rows: {data_error_count}")
    
    if "Team" in ml_df.columns:
        missing_team_count = ml_df["Team"].isna().sum() + (ml_df["Team"] == "").sum()
        print(f"  Missing Team (NaN or empty): {missing_team_count}")
    
    if "Opponent" in ml_df.columns:
        missing_opponent_count = ml_df["Opponent"].isna().sum() + (ml_df["Opponent"] == "").sum()
        print(f"  Missing Opponent (NaN or empty): {missing_opponent_count}")
    
    # Baseline Level Used distribution
    print("\n=== Baseline Level Used Distribution ===")
    level_counts = ml_df["Baseline Level Used"].value_counts(dropna=False)
    for level, count in level_counts.items():
        pct = (count / len(ml_df)) * 100
        print(f"  {level}: {count} ({pct:.1f}%)")
    
    # Check for rows with missing Baseline Level Used
    missing_level = ml_df[ml_df["Baseline Level Used"].isna()]
    if not missing_level.empty:
        print(f"\n  WARNING: {len(missing_level)} moneyline rows have missing Baseline Level Used")
        print(f"  These rows should have a level (A/B/C/D) when conditional baselines are enabled.")
        
        # Build table of rows with missing Baseline Level Used
        print("\n  Rows with missing Baseline Level Used:")
        table_cols = ["Game", "Side"]
        if "Home Team" in missing_level.columns:
            table_cols.append("Home Team")
        if "Away Team" in missing_level.columns:
            table_cols.append("Away Team")
        
        # Compute TeamPicked if possible
        has_team_cols = "Home Team" in missing_level.columns and "Away Team" in missing_level.columns
        if has_team_cols and "Side" in missing_level.columns:
            missing_level = missing_level.copy()
            missing_level["TeamPicked"] = missing_level.apply(
                lambda row: row["Home Team"] if row["Side"] == "Home" else (
                    row["Away Team"] if row["Side"] == "Away" else None
                ),
                axis=1
            )
            table_cols.append("TeamPicked")
        else:
            print("    NOTE: TeamPicked cannot be computed (Home Team/Away Team columns missing)")
        
        # Add other relevant columns if present
        for col in ["Rest Bucket", "Baseline N", "Baseline Mean Prob"]:
            if col in missing_level.columns:
                table_cols.append(col)
        
        # Display table
        available_cols = [col for col in table_cols if col in missing_level.columns]
        if available_cols:
            display_df = missing_level[available_cols].head(20)  # Limit to first 20 rows
            print(display_df.to_string(index=False))
            if len(missing_level) > 20:
                print(f"    ... and {len(missing_level) - 20} more rows")
    
    # Check for excessive Level D usage
    level_d_count = (ml_df["Baseline Level Used"] == "D").sum()
    level_d_pct = (level_d_count / len(ml_df)) * 100 if len(ml_df) > 0 else 0
    if level_d_pct > 50:
        print(f"\n  WARNING: {level_d_pct:.1f}% of rows use Level D (league anchor).")
        print(f"  This indicates insufficient team-specific history.")
    
    # Baseline N summary
    print("\n=== Baseline N Summary ===")
    if "Baseline N" in ml_df.columns:
        baseline_n = pd.to_numeric(ml_df["Baseline N"], errors="coerce")
        print(f"  Min: {baseline_n.min():.0f}")
        print(f"  Median: {baseline_n.median():.0f}")
        print(f"  Mean: {baseline_n.mean():.1f}")
        print(f"  Max: {baseline_n.max():.0f}")
    
    # Edge summary (all rows)
    print("\n=== Edge Summary (All Rows) ===")
    if "Edge" in ml_df.columns:
        edge = pd.to_numeric(ml_df["Edge"], errors="coerce")
        abs_edge = edge.abs()
        print(f"  Mean |Edge|: {abs_edge.mean():.4f}")
        print(f"  Max |Edge|: {abs_edge.max():.4f}")
    
    # Edge summary (excluding MODEL_MISMATCH)
    if "Flag" in ml_df.columns:
        ml_excluding_mismatch = ml_df[ml_df["Flag"] != "MODEL_MISMATCH"].copy()
        if not ml_excluding_mismatch.empty and "Edge" in ml_excluding_mismatch.columns:
            print("\n=== Edge Summary (Excluding MODEL_MISMATCH) ===")
            edge_excl = pd.to_numeric(ml_excluding_mismatch["Edge"], errors="coerce")
            abs_edge_excl = edge_excl.abs()
            print(f"  Mean |Edge|: {abs_edge_excl.mean():.4f}")
            print(f"  Max |Edge|: {abs_edge_excl.max():.4f}")
        
        # Baseline Level Used distribution (excluding MODEL_MISMATCH)
        if "Baseline Level Used" in ml_excluding_mismatch.columns:
            print("\n=== Baseline Level Used Distribution (Excluding MODEL_MISMATCH) ===")
            level_dist_excl = ml_excluding_mismatch["Baseline Level Used"].value_counts(dropna=False).sort_index()
            for level, count in level_dist_excl.items():
                print(f"  {level}: {count}")
        print(f"  Mean Edge: {edge.mean():.4f}")
    
    # Rest bucket spot check
    print("\n=== Rest Bucket Spot Check ===")
    if "Side" in ml_df.columns and "Home Team" in ml_df.columns and "Away Team" in ml_df.columns:
        ml_df["TeamPicked"] = ml_df.apply(
            lambda row: row["Home Team"] if row["Side"] == "Home" else (
                row["Away Team"] if row["Side"] == "Away" else None
            ),
            axis=1
        )
        
        missing_teams = ml_df["TeamPicked"].isna().sum()
        if missing_teams > 0:
            print(f"  WARNING: {missing_teams} rows have missing TeamPicked (Side/Home/Away mapping issue)")
        
        # Sample view of TeamPicked + Rest Bucket + Baseline Level Used
        sample_cols = ["TeamPicked", "Rest Bucket", "Baseline Level Used"]
        if all(col in ml_df.columns for col in sample_cols):
            sample_df = ml_df[sample_cols].head(10)
            print("\n  Sample (first 10 rows):")
            for idx, row in sample_df.iterrows():
                team = row["TeamPicked"] if pd.notna(row["TeamPicked"]) else "MISSING"
                rest = row["Rest Bucket"] if pd.notna(row["Rest Bucket"]) else "N/A"
                level = row["Baseline Level Used"] if pd.notna(row["Baseline Level Used"]) else "N/A"
                print(f"    {team:30s} | Rest: {rest:3s} | Level: {level}")
    
    # Sample view of key columns
    print("\n=== Sample View (15 rows) ===")
    view_cols = [
        "Game", "Side", "Team", "Opponent", "Home Team", "Away Team", 
        "Rest Bucket", "Opponent Bucket", "Strength Diff Bucket",
        "Baseline Level Used", "Baseline N", "Baseline Mean Prob",
        "Today Implied Prob", "Edge", "Flag"
    ]
    available_cols = [col for col in view_cols if col in ml_df.columns]
    sample_view = ml_df[available_cols].head(15)
    
    # Format for readability
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', 30)
    print(sample_view.to_string(index=False))
    
    print("\n✓ Validation complete")
    return 0


if __name__ == "__main__":
    exit(main())

