#!/usr/bin/env python3
"""
Compare conditional vs unconditional Stage 3 outputs.

Shows differences in edge calculations and baseline level usage.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Compare conditional vs unconditional Stage 3 outputs"
    )
    parser.add_argument(
        "--conditional",
        type=str,
        required=True,
        help="Path to conditional baseline output CSV",
    )
    parser.add_argument(
        "--unconditional",
        type=str,
        required=True,
        help="Path to unconditional baseline output CSV",
    )
    args = parser.parse_args()
    
    cond_path = Path(args.conditional)
    uncond_path = Path(args.unconditional)
    
    if not cond_path.exists():
        print(f"ERROR: Conditional CSV not found: {cond_path}")
        return 1
    if not uncond_path.exists():
        print(f"ERROR: Unconditional CSV not found: {uncond_path}")
        return 1
    
    print(f"Reading conditional output: {cond_path}")
    try:
        cond_df = pd.read_csv(cond_path)
    except Exception as e:
        print(f"ERROR: Failed to read conditional CSV: {e}")
        return 1
    
    print(f"Reading unconditional output: {uncond_path}")
    try:
        uncond_df = pd.read_csv(uncond_path)
    except Exception as e:
        print(f"ERROR: Failed to read unconditional CSV: {e}")
        return 1
    
    print(f"\nConditional rows: {len(cond_df)}")
    print(f"Unconditional rows: {len(uncond_df)}")
    
    # Filter to moneyline
    if "Market" not in cond_df.columns or "Market" not in uncond_df.columns:
        print("ERROR: 'Market' column not found in one or both CSVs")
        return 1
    
    cond_ml = cond_df[cond_df["Market"] == "Moneyline"].copy()
    uncond_ml = uncond_df[uncond_df["Market"] == "Moneyline"].copy()
    
    print(f"Conditional moneyline rows: {len(cond_ml)}")
    print(f"Unconditional moneyline rows: {len(uncond_ml)}")
    
    # Edge summary for each
    print("\n=== Edge Summary ===")
    for name, df in [("Conditional", cond_ml), ("Unconditional", uncond_ml)]:
        if "Edge" in df.columns:
            edge = pd.to_numeric(df["Edge"], errors="coerce")
            abs_edge = edge.abs()
            mean_abs = abs_edge.mean()
            max_abs = abs_edge.max()
            print(f"  {name}:")
            print(f"    Mean |Edge|: {mean_abs:.4f}")
            print(f"    Max |Edge|:  {max_abs:.4f}")
    
    # Merge on Game + Side to compare edges
    merge_cols = ["Date", "Game", "Market", "Side"]
    if all(col in cond_ml.columns for col in merge_cols) and all(col in uncond_ml.columns for col in merge_cols):
        merged = cond_ml[merge_cols + ["Edge"]].merge(
            uncond_ml[merge_cols + ["Edge"]],
            on=merge_cols,
            suffixes=("_cond", "_uncond"),
            how="inner"
        )
        
        if len(merged) > 0:
            merged["Edge_cond_num"] = pd.to_numeric(merged["Edge_cond"], errors="coerce")
            merged["Edge_uncond_num"] = pd.to_numeric(merged["Edge_uncond"], errors="coerce")
            merged["Edge_diff"] = (merged["Edge_cond_num"] - merged["Edge_uncond_num"]).abs()
            
            print(f"\n=== Matched Rows: {len(merged)} ===")
            print(f"Mean |Edge_conditional - Edge_unconditional|: {merged['Edge_diff'].mean():.4f}")
            print(f"Max |Edge_conditional - Edge_unconditional|: {merged['Edge_diff'].max():.4f}")
            
            # Top 10 discrepancies
            print("\n=== Top 10 Discrepancies (by |Edge_cond - Edge_uncond|) ===")
            top_discrep = merged.nlargest(10, "Edge_diff")
            display_cols = ["Game", "Side", "Edge_cond", "Edge_uncond", "Edge_diff"]
            available_display_cols = [col for col in display_cols if col in top_discrep.columns]
            print(top_discrep[available_display_cols].to_string(index=False))
    
    # Baseline Level Used distribution (if available)
    if "Baseline Level Used" in cond_ml.columns:
        print("\n=== Conditional Baseline Level Used Distribution (Moneyline Only) ===")
        level_counts = cond_ml["Baseline Level Used"].value_counts(dropna=False)
        for level, count in level_counts.items():
            pct = (count / len(cond_ml)) * 100 if len(cond_ml) > 0 else 0
            print(f"  {level}: {count} ({pct:.1f}%)")
    
    print("\n✓ Comparison complete")
    return 0


if __name__ == "__main__":
    exit(main())

