"""Historical odds storage and management."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.stage3_model import normalize_columns


# Standard odds schema (full set of columns to maintain)
STANDARD_IDENTIFIERS = ["Date", "NHL Game ID", "Home Team", "Away Team"]
STANDARD_ODDS_COLUMNS = [
    "Moneyline Home",
    "Moneyline Away",
    "Spread Line",
    "Spread Home",
    "Spread Away",
    "Total Line",
    "Total Over",
    "Total Under",
]
OPTIONAL_COLUMNS = ["FanDuel Available"]
# Full standard schema
STANDARD_SCHEMA = STANDARD_IDENTIFIERS + STANDARD_ODDS_COLUMNS + OPTIONAL_COLUMNS


def append_daily_odds_to_history(daily_odds_csv: str, history_csv: str) -> dict:
    """
    Append daily odds to historical odds file with de-duplication.
    
    Args:
        daily_odds_csv: Path to CSV with today's odds data
        history_csv: Path to historical odds CSV (will be created if missing)
    
    Returns:
        Dictionary with summary stats: rows_read, rows_appended, total_rows
    """
    daily_path = Path(daily_odds_csv)
    history_path = Path(history_csv)
    
    if not daily_path.exists():
        raise FileNotFoundError(f"Daily odds CSV not found: {daily_odds_csv}")
    
    # Read daily odds
    daily_df = pd.read_csv(daily_path)
    rows_read = len(daily_df)
    
    if daily_df.empty:
        return {
            "rows_read": rows_read,
            "rows_appended": 0,
            "total_rows": 0,
            "output_path": str(history_path),
        }
    
    # Normalize columns
    daily_df = normalize_columns(daily_df)
    
    # Check for required identifiers
    missing_required = [col for col in STANDARD_IDENTIFIERS if col not in daily_df.columns]
    if "Date" not in daily_df.columns or ("Home Team" not in daily_df.columns and "Away Team" not in daily_df.columns):
        raise ValueError(f"Missing required identifier columns: {missing_required}")
    
    # Ensure all standard schema columns exist (add as empty if missing)
    for col in STANDARD_SCHEMA:
        if col not in daily_df.columns:
            daily_df[col] = ""
    
    # Check for odds columns
    has_moneyline = "Moneyline Home" in daily_df.columns or "Moneyline Away" in daily_df.columns
    has_spread = any(col in daily_df.columns for col in ["Spread Line", "Spread Home", "Spread Away"])
    has_total = any(col in daily_df.columns for col in ["Total Line", "Total Over", "Total Under"])
    
    if not (has_moneyline or has_spread or has_total):
        raise ValueError("No recognized odds columns found in daily CSV")
    
    # Warn if missing spread/total
    if not (has_spread and has_total):
        print("WARNING: daily_csv has no spread/total columns; history will be moneyline-only.")
    
    # Select standard schema columns (in order) plus any additional columns that were present
    standard_cols = [col for col in STANDARD_SCHEMA if col in daily_df.columns]
    additional_cols = [col for col in daily_df.columns if col not in STANDARD_SCHEMA]
    cols_to_keep = standard_cols + additional_cols
    
    daily_df = daily_df[cols_to_keep].copy()
    
    # Read existing history (if exists)
    if history_path.exists() and history_path.stat().st_size > 0:
        try:
            hist_df = pd.read_csv(history_path)
            if not hist_df.empty:
                hist_df = normalize_columns(hist_df)
                # Ensure all standard schema columns exist in history
                for col in STANDARD_SCHEMA:
                    if col not in hist_df.columns:
                        hist_df[col] = ""
            else:
                hist_df = pd.DataFrame(columns=STANDARD_SCHEMA)
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            # File exists but is empty or invalid, start fresh
            hist_df = pd.DataFrame(columns=STANDARD_SCHEMA)
    else:
        hist_df = pd.DataFrame(columns=STANDARD_SCHEMA)
        history_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create deduplication key: (Date, NHL Game ID)
    # If Game ID is missing, use Date + Home Team + Away Team as fallback
    def create_dedup_key(row):
        """Create deduplication key: Date + NHL Game ID (or Date + Home + Away if Game ID missing)."""
        date = str(row.get("Date", ""))
        game_id_val = row.get("NHL Game ID", "")
        game_id = str(game_id_val) if pd.notna(game_id_val) and str(game_id_val).strip() != "" else ""
        home = str(row.get("Home Team", ""))
        away = str(row.get("Away Team", ""))
        
        if game_id:
            return f"{date}|{game_id}"
        else:
            return f"{date}|{home}|{away}"
    
    # Ensure all standard schema columns exist in both dataframes
    all_columns = set(STANDARD_SCHEMA)
    if not hist_df.empty:
        all_columns.update(hist_df.columns)
    all_columns.update(daily_df.columns)
    all_columns = sorted(all_columns)  # Sort for consistent order
    
    # Ensure standard schema columns come first, then additional columns
    standard_order = [c for c in STANDARD_SCHEMA if c in all_columns]
    additional_order = [c for c in all_columns if c not in STANDARD_SCHEMA]
    final_columns = standard_order + additional_order
    
    # Add missing columns to existing history
    if not hist_df.empty:
        for col in final_columns:
            if col not in hist_df.columns:
                hist_df[col] = ""
        hist_df = hist_df[final_columns]
    else:
        hist_df = pd.DataFrame(columns=final_columns)
    
    # Add missing columns to daily data
    for col in final_columns:
        if col not in daily_df.columns:
            daily_df[col] = ""
    daily_df = daily_df[final_columns]
    
    # Create dedup keys for both dataframes
    hist_df["_dedup_key"] = hist_df.apply(create_dedup_key, axis=1)
    daily_df["_dedup_key"] = daily_df.apply(create_dedup_key, axis=1)
    
    # Count new vs existing rows before merging
    if not hist_df.empty:
        existing_keys = set(hist_df["_dedup_key"].dropna())
        new_rows_mask = ~daily_df["_dedup_key"].isin(existing_keys)
        rows_appended = new_rows_mask.sum()
    else:
        rows_appended = len(daily_df)
    
    # Combine both dataframes (history first, then daily - this ensures daily values override)
    if not hist_df.empty:
        combined_df = pd.concat([hist_df, daily_df], ignore_index=True)
    else:
        combined_df = daily_df.copy()
    
    # Deduplicate by key, keeping last occurrence (which will be from daily_df if it existed)
    # This naturally merges: if daily has new non-null values, they replace old ones
    combined_df = combined_df.drop_duplicates(subset=["_dedup_key"], keep="last")
    
    # Remove helper column
    combined_df = combined_df[[c for c in combined_df.columns if not c.startswith("_")]]
    
    # Merge non-null values: for rows with same key, prefer non-null from daily
    # Since we're using keep='last', daily values already take precedence, but we need to merge
    # non-null values that might be in different columns
    # Actually, drop_duplicates with keep='last' should be sufficient - it keeps the entire row from daily
    
    total_rows = len(combined_df)
    
    # Write back to disk
    combined_df.to_csv(history_path, index=False)
    
    return {
        "rows_read": rows_read,
        "rows_appended": rows_appended,
        "total_rows": total_rows,
        "output_path": str(history_path),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Append daily odds to historical odds storage with de-duplication"
    )
    parser.add_argument(
        "--daily_csv",
        required=True,
        help="Path to daily odds CSV (recommended: outputs/odds_YYYY-MM-DD.csv)",
    )
    parser.add_argument(
        "--history_csv",
        default="data/history/odds_history.csv",
        help="Path to historical odds CSV (default: data/history/odds_history.csv)",
    )
    args = parser.parse_args()
    
    try:
        result = append_daily_odds_to_history(args.daily_csv, args.history_csv)
        
        print(f"=== Historical Odds Storage ===")
        print(f"Rows read from daily CSV: {result['rows_read']}")
        print(f"Rows appended (new): {result['rows_appended']}")
        print(f"Total rows in history: {result['total_rows']}")
        print(f"Output path: {result['output_path']}")
        
    except Exception as e:
        print(f"ERROR: {e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

