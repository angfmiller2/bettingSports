from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.odds import decimal_to_implied_prob
from src.features import (
    build_team_game_rows,
    add_rest_features,
    add_opponent_strength_features,
    get_today_rest_bucket,
    get_today_opponent_bucket,
    get_today_strength_diff_bucket,
)
from src.baselines import compute_baseline_tables, lookup_baseline


# Column name mapping for normalization
COLUMN_NAME_MAP = {
    "Moneyline Home": ["Moneyline Home", "ML Home", "Home ML", "Home Moneyline", "HomeMoneyline"],
    "Moneyline Away": ["Moneyline Away", "ML Away", "Away ML", "Away Moneyline", "AwayMoneyline"],
    "Spread Line": ["Spread Line", "Puck Line", "Line", "Spread"],
    "Spread Home": ["Spread Home", "Home Spread", "Home PL", "Puckline Home"],
    "Spread Away": ["Spread Away", "Away Spread", "Away PL", "Puckline Away"],
    "Total Line": ["Total Line", "Total", "O/U", "OU Line"],
    "Total Over": ["Total Over", "Over", "O"],
    "Total Under": ["Total Under", "Under", "U"],
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names by stripping whitespace, collapsing multiple spaces,
    and mapping common variants to standard names.
    """
    df = df.copy()
    
    # Normalize existing column names: strip, collapse spaces, title case for matching
    normalized_actual = {}
    for col in df.columns:
        # Strip whitespace and collapse multiple spaces to single space
        normalized = re.sub(r'\s+', ' ', str(col).strip())
        normalized_actual[col] = normalized
    
    # Build reverse map: variant -> standard name (with case-insensitive matching)
    variant_to_standard = {}
    for standard_name, variants in COLUMN_NAME_MAP.items():
        for variant in variants:
            # Normalize variant the same way (strip and collapse spaces)
            normalized_variant = re.sub(r'\s+', ' ', variant.strip())
            # Store all case variations
            variant_to_standard[normalized_variant] = standard_name
            variant_to_standard[normalized_variant.lower()] = standard_name
            variant_to_standard[normalized_variant.upper()] = standard_name
            variant_to_standard[normalized_variant.title()] = standard_name
            variant_to_standard[normalized_variant.capitalize()] = standard_name
    
    # Create rename mapping
    rename_map = {}
    for actual_col, normalized_col in normalized_actual.items():
        # Try exact match first
        if normalized_col in variant_to_standard:
            rename_map[actual_col] = variant_to_standard[normalized_col]
        # Try case-insensitive match (lowercase)
        elif normalized_col.lower() in variant_to_standard:
            rename_map[actual_col] = variant_to_standard[normalized_col.lower()]
    
    # Rename columns
    if rename_map:
        df = df.rename(columns=rename_map)
    
    return df


def parse_price_to_decimal(x) -> float | None:
    """
    Parse odds/price to decimal format.
    
    Returns None for missing/blank values.
    Accepts:
    - Decimal odds: float > 1.0 and < 100 (returned as-is)
    - American odds: abs(x) >= 100 (converted to decimal)
      - Positive: +110 -> 1 + 110/100 = 2.1
      - Negative: -120 -> 1 + 100/120 = 1.833...
    - Strings: "+110", "-120", "EVEN" (EVEN -> 2.0)
    """
    # Handle None/NaN
    if x is None or pd.isna(x):
        return None
    
    # Handle string
    if isinstance(x, str):
        x = x.strip()
        if x == "" or x.lower() == "nan":
            return None
        # Handle EVEN
        if x.upper() == "EVEN":
            return 2.0
        # Remove non-numeric except leading +/-
        x_clean = re.sub(r'[^\d.+-]', '', x)
        if x_clean == "" or x_clean == "+" or x_clean == "-":
            return None
        try:
            x = float(x_clean)
        except (ValueError, TypeError):
            return None
    
    # Handle numeric
    try:
        x_float = float(x)
    except (TypeError, ValueError):
        return None
    
    # Check if it's American odds (abs >= 100)
    if abs(x_float) >= 100:
        if x_float > 0:
            return 1 + x_float / 100
        elif x_float < 0:
            return 1 + 100 / abs(x_float)
        else:
            return None
    
    # Otherwise assume decimal odds (must be > 1.0 and < 100)
    if 1.0 < x_float < 100:
        return x_float
    
    return None


def compute_baselines_moneyline(hist_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute moneyline baselines from historical data.
    Groups by team (home or away) and computes mean, std, and count of implied probabilities.
    """
    rows = []
    
    # Process home team moneylines
    if "Moneyline Home" in hist_df.columns and "Home Team" in hist_df.columns:
        home_df = hist_df[["Home Team", "Moneyline Home"]].copy()
        home_df = home_df.rename(columns={"Home Team": "team", "Moneyline Home": "odds"})
        home_df["side"] = "Home"
        rows.append(home_df)
    
    # Process away team moneylines
    if "Moneyline Away" in hist_df.columns and "Away Team" in hist_df.columns:
        away_df = hist_df[["Away Team", "Moneyline Away"]].copy()
        away_df = away_df.rename(columns={"Away Team": "team", "Moneyline Away": "odds"})
        away_df["side"] = "Away"
        rows.append(away_df)
    
    if not rows:
        return pd.DataFrame(columns=["team", "side", "baseline_mean", "baseline_std", "baseline_n"])
    
    # Combine and process
    combined = pd.concat(rows, ignore_index=True)
    
    # Parse odds to decimal format
    combined["odds_decimal"] = combined["odds"].apply(parse_price_to_decimal)
    
    # Filter valid decimal odds (> 1.0)
    combined = combined[combined["odds_decimal"].notna() & (combined["odds_decimal"] > 1.0)]
    
    # Compute implied probabilities from decimal odds
    combined["implied_prob"] = combined["odds_decimal"].apply(decimal_to_implied_prob)
    combined = combined[combined["implied_prob"].notna()]
    
    # Group by team and side, compute stats
    baselines = (
        combined.groupby(["team", "side"])["implied_prob"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    baselines.columns = ["team", "side", "baseline_mean", "baseline_std", "baseline_n"]
    
    return baselines


def compute_baselines_spread(hist_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute spread baselines from historical data.
    Groups by team, side (Home/Away), and Spread Line, then computes mean, std, and count.
    """
    rows = []
    
    required_cols = ["Spread Line", "Spread Home", "Spread Away"]
    if not all(col in hist_df.columns for col in required_cols):
        return pd.DataFrame(columns=["team", "side", "line", "baseline_mean", "baseline_std", "baseline_n"])
    
    # Process home team spreads
    if "Home Team" in hist_df.columns:
        home_df = hist_df[["Home Team", "Spread Line", "Spread Home"]].copy()
        home_df = home_df.rename(columns={"Home Team": "team", "Spread Home": "odds"})
        home_df["side"] = "Home"
        rows.append(home_df[["team", "side", "Spread Line", "odds"]].rename(columns={"Spread Line": "line"}))
    
    # Process away team spreads
    if "Away Team" in hist_df.columns:
        away_df = hist_df[["Away Team", "Spread Line", "Spread Away"]].copy()
        away_df = away_df.rename(columns={"Away Team": "team", "Spread Away": "odds"})
        away_df["side"] = "Away"
        rows.append(away_df[["team", "side", "Spread Line", "odds"]].rename(columns={"Spread Line": "line"}))
    
    if not rows:
        return pd.DataFrame(columns=["team", "side", "line", "baseline_mean", "baseline_std", "baseline_n"])
    
    # Combine and process
    combined = pd.concat(rows, ignore_index=True)
    
    # Parse odds to decimal format
    combined["odds_decimal"] = combined["odds"].apply(parse_price_to_decimal)
    
    # Filter valid decimal odds (> 1.0) and valid line
    combined = combined[combined["odds_decimal"].notna() & (combined["odds_decimal"] > 1.0)]
    combined = combined[combined["line"].notna()]
    
    # Compute implied probabilities from decimal odds
    combined["implied_prob"] = combined["odds_decimal"].apply(decimal_to_implied_prob)
    combined = combined[combined["implied_prob"].notna()]
    
    # Group by team, side, and line, compute stats
    baselines = (
        combined.groupby(["team", "side", "line"])["implied_prob"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    baselines.columns = ["team", "side", "line", "baseline_mean", "baseline_std", "baseline_n"]
    
    return baselines


def compute_baselines_total(hist_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute total (over/under) baselines from historical data.
    Groups by Total Line and side (Over/Under), then computes mean, std, and count.
    """
    rows = []
    
    required_cols = ["Total Line", "Total Over", "Total Under"]
    if not all(col in hist_df.columns for col in required_cols):
        return pd.DataFrame(columns=["side", "line", "baseline_mean", "baseline_std", "baseline_n"])
    
    # Process Over
    over_df = hist_df[["Total Line", "Total Over"]].copy()
    over_df = over_df.rename(columns={"Total Over": "odds"})
    over_df["side"] = "Over"
    rows.append(over_df[["side", "Total Line", "odds"]].rename(columns={"Total Line": "line"}))
    
    # Process Under
    under_df = hist_df[["Total Line", "Total Under"]].copy()
    under_df = under_df.rename(columns={"Total Under": "odds"})
    under_df["side"] = "Under"
    rows.append(under_df[["side", "Total Line", "odds"]].rename(columns={"Total Line": "line"}))
    
    if not rows:
        return pd.DataFrame(columns=["side", "line", "baseline_mean", "baseline_std", "baseline_n"])
    
    # Combine and process
    combined = pd.concat(rows, ignore_index=True)
    
    # Parse odds to decimal format
    combined["odds_decimal"] = combined["odds"].apply(parse_price_to_decimal)
    
    # Filter valid decimal odds (> 1.0) and valid line
    combined = combined[combined["odds_decimal"].notna() & (combined["odds_decimal"] > 1.0)]
    combined = combined[combined["line"].notna()]
    
    # Compute implied probabilities from decimal odds
    combined["implied_prob"] = combined["odds_decimal"].apply(decimal_to_implied_prob)
    combined = combined[combined["implied_prob"].notna()]
    
    # Group by side and line, compute stats
    baselines = (
        combined.groupby(["side", "line"])["implied_prob"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    baselines.columns = ["side", "line", "baseline_mean", "baseline_std", "baseline_n"]
    
    return baselines


def _format_edge_row(
    date: str,
    game_id: str,
    game: str,
    market: str,
    side: str,
    line: str,
    today_odds: float,
    today_prob: float,
    baseline_mean: float,
    baseline_std: float,
    baseline_n: int,
    edge_threshold: float,
    rest_bucket: int | None = None,
    baseline_level: str | None = None,
    team: str | None = None,
    opponent: str | None = None,
    opp_bucket: str | None = None,
    strength_diff_bucket: str | None = None,
) -> dict:
    """
    Format an edge row with proper handling of insufficient history.
    If baseline_n < 5, sets Flag to INSUFFICIENT_HISTORY and blanks baseline fields.
    """
    if baseline_n < 5:
        # Insufficient history: blank baseline fields, set flag, no edge calculation
        row_dict = {
            "Date": date,
            "NHL Game ID": game_id if pd.notna(game_id) and game_id != "" else "",
            "Game": game,
            "Market": market,
            "Side": side,
            "Line": line if pd.notna(line) and line != "" else "",
            "Today Odds": round(float(today_odds), 4) if pd.notna(today_odds) else "",
            "Today Implied Prob": round(float(today_prob), 4) if pd.notna(today_prob) else "",
            "Rest Bucket": int(rest_bucket) if rest_bucket is not None else "",
            "Baseline Mean Prob": "",  # Blank for insufficient history
            "Baseline Std": "",  # Blank for insufficient history
            "Baseline N": int(baseline_n) if pd.notna(baseline_n) else "",
            "Baseline Level Used": baseline_level if baseline_level else "",
            "Edge": "",  # Blank for insufficient history
            "Flag": "INSUFFICIENT_HISTORY",
            "Sort Key": "0",  # 0 for insufficient history (will be converted to empty string later)
        }
        # Add Team and Opponent columns (for moneyline markets)
        # Ensure no NaN values - convert to empty string
        if team is not None and pd.notna(team) and str(team).strip() != "":
            row_dict["Team"] = str(team).strip()
        else:
            row_dict["Team"] = ""
        
        if opponent is not None and pd.notna(opponent) and str(opponent).strip() != "":
            row_dict["Opponent"] = str(opponent).strip()
        else:
            row_dict["Opponent"] = ""
        
        # Add Opponent Bucket and Strength Diff Bucket columns
        if opp_bucket is not None and pd.notna(opp_bucket) and str(opp_bucket).strip() != "":
            row_dict["Opponent Bucket"] = str(opp_bucket).strip()
        else:
            row_dict["Opponent Bucket"] = ""
        
        if strength_diff_bucket is not None and pd.notna(strength_diff_bucket) and str(strength_diff_bucket).strip() != "":
            row_dict["Strength Diff Bucket"] = str(strength_diff_bucket).strip()
        else:
            row_dict["Strength Diff Bucket"] = ""
        
        return row_dict
    else:
        # Sufficient history: compute edge normally
        edge = today_prob - baseline_mean
        
        # Guardrail: If baseline and today prob differ too much, flag as MODEL_MISMATCH (hard abstention)
        if abs(baseline_mean - today_prob) > 0.20:
            flag = "MODEL_MISMATCH"
        elif abs(edge) >= edge_threshold:
            flag = "EDGE"
        else:
            flag = ""
        row_dict = {
            "Date": date,
            "NHL Game ID": game_id if pd.notna(game_id) and game_id != "" else "",
            "Game": game,
            "Market": market,
            "Side": side,
            "Line": line if pd.notna(line) and line != "" else "",
            "Today Odds": round(float(today_odds), 4) if pd.notna(today_odds) else "",
            "Today Implied Prob": round(float(today_prob), 4) if pd.notna(today_prob) else "",
            "Rest Bucket": int(rest_bucket) if rest_bucket is not None else "",
            "Baseline Mean Prob": round(float(baseline_mean), 4) if pd.notna(baseline_mean) else "",
            "Baseline Std": round(float(baseline_std), 4) if pd.notna(baseline_std) else "",
            "Baseline N": int(baseline_n) if pd.notna(baseline_n) else "",
            "Baseline Level Used": baseline_level if baseline_level else "",
            "Edge": round(float(edge), 4) if pd.notna(edge) else "",
            "Flag": flag,
            "Sort Key": round(abs(float(edge)), 4) if pd.notna(edge) else 0,
        }
        # Add Team and Opponent columns (for moneyline markets)
        # Ensure no NaN values - convert to empty string
        if team is not None and pd.notna(team) and str(team).strip() != "":
            row_dict["Team"] = str(team).strip()
        else:
            row_dict["Team"] = ""
        
        if opponent is not None and pd.notna(opponent) and str(opponent).strip() != "":
            row_dict["Opponent"] = str(opponent).strip()
        else:
            row_dict["Opponent"] = ""
        
        # Add Opponent Bucket and Strength Diff Bucket columns
        if opp_bucket is not None and pd.notna(opp_bucket) and str(opp_bucket).strip() != "":
            row_dict["Opponent Bucket"] = str(opp_bucket).strip()
        else:
            row_dict["Opponent Bucket"] = ""
        
        if strength_diff_bucket is not None and pd.notna(strength_diff_bucket) and str(strength_diff_bucket).strip() != "":
            row_dict["Strength Diff Bucket"] = str(strength_diff_bucket).strip()
        else:
            row_dict["Strength Diff Bucket"] = ""
        
        return row_dict


def process_today_edges(
    today_df: pd.DataFrame,
    ml_baselines: pd.DataFrame,
    spread_baselines: pd.DataFrame,
    total_baselines: pd.DataFrame,
    edge_threshold: float,
    conditional_baseline_tables: dict[str, pd.DataFrame] | None = None,
    results_df: pd.DataFrame | None = None,
    min_n: int = 30,
    level_a_min_n: int = 100,
) -> pd.DataFrame:
    """
    Process today's games and compute edges against baselines.
    Returns a DataFrame with one row per market/side combination.
    """
    edge_rows = []
    
    # Counters for conditional baseline diagnostics
    ml_rest_bucket_defaulted_count = 0
    ml_baseline_fallback_to_d_count = 0
    ml_team_parsed_from_game_count = 0  # Counter for fallback team parsing
    ml_level_a_used_count = 0  # Counter for Level A usage
    ml_level_a_backed_off_count = 0  # Counter for Level A backoff (N < level_a_min_n)
    ml_level_bcd_used_count = 0  # Counter for Level B/C/D usage
    ml_model_mismatch_count = 0  # Counter for MODEL_MISMATCH flags
    ml_data_error_count = 0  # Counter for DATA_ERROR flags
    
    # Ensure we have required columns (NHL Game ID is optional)
    if "Date" not in today_df.columns:
        return pd.DataFrame()
    
    # Check if team columns exist (for fallback logic)
    # Normalize column names might have changed them, so check both normalized and original
    has_team_columns = (
        "Home Team" in today_df.columns and "Away Team" in today_df.columns
    )
    
    # Ensure we have the column names we need (after normalization)
    if not has_team_columns:
        # Try to find them with case-insensitive matching
        col_lower = {col.lower(): col for col in today_df.columns}
        if "home team" in col_lower and "away team" in col_lower:
            today_df = today_df.rename(columns={
                col_lower["home team"]: "Home Team",
                col_lower["away team"]: "Away Team"
            })
            has_team_columns = True
    
    # Create Game column if missing
    if "Game" not in today_df.columns:
        if has_team_columns:
            today_df["Game"] = today_df["Away Team"] + " @ " + today_df["Home Team"]
        else:
            today_df["Game"] = ""
    
    def get_team_from_row(row, side: str) -> tuple[str, str]:
        """
        Get team and opponent from row based on Side.
        
        Returns:
            (team, opponent) tuple, or (None, None) if unable to determine
        """
        if side == "Home":
            if has_team_columns:
                team = row.get("Home Team")
                opponent = row.get("Away Team")
                return (team, opponent) if pd.notna(team) else (None, None)
            else:
                # Fallback: parse from Game string
                game_str = row.get("Game", "")
                if isinstance(game_str, str) and " @ " in game_str:
                    parts = game_str.split(" @ ", 1)
                    if len(parts) == 2:
                        return (parts[1].strip(), parts[0].strip())  # Home team is after @
                return (None, None)
        elif side == "Away":
            if has_team_columns:
                team = row.get("Away Team")
                opponent = row.get("Home Team")
                return (team, opponent) if pd.notna(team) else (None, None)
            else:
                # Fallback: parse from Game string
                game_str = row.get("Game", "")
                if isinstance(game_str, str) and " @ " in game_str:
                    parts = game_str.split(" @ ", 1)
                    if len(parts) == 2:
                        return (parts[0].strip(), parts[1].strip())  # Away team is before @
                return (None, None)
        return (None, None)
    
    for _, row in today_df.iterrows():
        date = row.get("Date", "")
        game_id = row.get("NHL Game ID", "") if "NHL Game ID" in today_df.columns else ""
        game = row.get("Game", "")
        
        # Process Moneyline markets
        if "Moneyline Home" in today_df.columns:
            ml_home_odds = row.get("Moneyline Home")
            ml_home_decimal = parse_price_to_decimal(ml_home_odds) if ml_home_odds is not None else None
            if ml_home_decimal is not None and ml_home_decimal > 1.0:
                # Get team from row based on Side='Home'
                home_team, away_team_opponent = get_team_from_row(row, "Home")
                
                # Determine Team and Opponent for output
                # Home team: Team = Home Team, Opponent = Away Team
                team_for_output = home_team if home_team is not None and pd.notna(home_team) and str(home_team).strip() != "" else None
                opponent_for_output = away_team_opponent if away_team_opponent is not None and pd.notna(away_team_opponent) and str(away_team_opponent).strip() != "" else None
                
                # Validate Team/Opponent - if missing, set DATA_ERROR
                if team_for_output is None or opponent_for_output is None:
                    ml_data_error_count += 1
                    edge_rows.append({
                        "Date": date,
                        "NHL Game ID": game_id if pd.notna(game_id) and game_id != "" else "",
                        "Game": game,
                        "Market": "Moneyline",
                        "Side": "Home",
                        "Line": "",
                        "Today Odds": round(float(ml_home_decimal), 4) if pd.notna(ml_home_decimal) else "",
                        "Today Implied Prob": "",
                        "Rest Bucket": "",
                        "Baseline Mean Prob": "",
                        "Baseline Std": "",
                        "Baseline N": "",
                        "Baseline Level Used": "",
                        "Edge": "",
                        "Flag": "DATA_ERROR",
                        "Sort Key": 0,
                        "Team": "",
                        "Opponent": "",
                        "Opponent Bucket": "",
                        "Strength Diff Bucket": "",
                    })
                    print(f"  WARNING: DATA_ERROR for Moneyline Home - Game: {game}, missing Home Team or Away Team (team={team_for_output}, opponent={opponent_for_output})")
                    continue
                
                # Track if we used fallback parsing
                if not has_team_columns:
                    ml_team_parsed_from_game_count += 1
                
                today_prob = decimal_to_implied_prob(ml_home_decimal)
                if pd.notna(today_prob):
                    
                    # Use conditional baselines if available, otherwise fall back to unconditional
                    if conditional_baseline_tables is not None and results_df is not None:
                        # Conditional baseline lookup
                        is_home = True  # Home team is at home
                        
                        # Get rest_bucket - always set to int 0-3
                        try:
                            rest_bucket_raw = get_today_rest_bucket(home_team, date, results_df)
                            if rest_bucket_raw is None or pd.isna(rest_bucket_raw):
                                rest_bucket = 3
                                ml_rest_bucket_defaulted_count += 1
                                print(f"  WARNING: rest_bucket lookup failed for team '{home_team}', defaulting to 3")
                            else:
                                rest_bucket = int(rest_bucket_raw)
                                if rest_bucket < 0 or rest_bucket > 3:
                                    rest_bucket = 3
                                    ml_rest_bucket_defaulted_count += 1
                                    print(f"  WARNING: rest_bucket out of range ({rest_bucket_raw}) for team '{home_team}', defaulting to 3")
                        except Exception as e:
                            rest_bucket = 3
                            ml_rest_bucket_defaulted_count += 1
                            print(f"  WARNING: rest_bucket lookup exception for team '{home_team}': {e}, defaulting to 3")
                        
                        # Get opponent bucket and strength_diff_bucket for Level A lookup
                        opp_bucket = None
                        strength_diff_bucket = None
                        if away_team_opponent:
                            try:
                                opp_bucket = get_today_opponent_bucket(away_team_opponent, date, results_df)
                                strength_diff_bucket = get_today_strength_diff_bucket(home_team, away_team_opponent, date, results_df)
                            except Exception as e:
                                opp_bucket = "MID"  # Default fallback
                                strength_diff_bucket = "MID"  # Default fallback
                        
                        # Lookup baseline - always returns a level (A/B/C/D)
                        baseline_level = None
                        try:
                            baseline_mean, baseline_std, baseline_n, baseline_level = lookup_baseline(
                                team=home_team,
                                is_home=is_home,
                                rest_bucket=rest_bucket,
                                tables=conditional_baseline_tables,
                                min_n=min_n,
                                opp_bucket=opp_bucket,
                                strength_diff_bucket=strength_diff_bucket,
                                level_a_min_n=level_a_min_n,
                            )
                            # Track Level A usage vs backoff
                            if baseline_level == "A":
                                ml_level_a_used_count += 1
                            elif baseline_level in ["B", "C", "D"]:
                                ml_level_bcd_used_count += 1
                            else:
                                # Check if Level A was attempted but backed off
                                level_a_table = conditional_baseline_tables.get("level_a", pd.DataFrame())
                                if not level_a_table.empty and opp_bucket is not None and strength_diff_bucket is not None:
                                    level_a_mask = (
                                        (level_a_table["team"] == home_team)
                                        & (level_a_table["is_home"] == is_home)
                                        & (level_a_table["rest_bucket"] == rest_bucket)
                                        & (level_a_table["opp_bucket"] == opp_bucket)
                                        & (level_a_table["strength_diff_bucket"] == strength_diff_bucket)
                                    )
                                    level_a_matches = level_a_table[level_a_mask]
                                    if not level_a_matches.empty:
                                        level_a_n = level_a_matches.iloc[0]["n"]
                                        if level_a_n < level_a_min_n:
                                            ml_level_a_backed_off_count += 1
                            # Verify baseline_level is valid
                            if baseline_level not in ['A', 'B', 'C', 'D']:
                                baseline_level = None  # Trigger fallback
                        except (KeyError, IndexError, ValueError) as e:
                            # Missing key or lookup failure - fallback to Level D
                            baseline_level = None
                        
                        # Fallback to Level D if lookup failed or returned invalid level
                        if baseline_level is None or baseline_level not in ['A', 'B', 'C', 'D']:
                            try:
                                level_d = conditional_baseline_tables.get('level_d', pd.DataFrame())
                                if not level_d.empty:
                                    level_d_matches = level_d[level_d['is_home'] == is_home]
                                    if not level_d_matches.empty:
                                        level_d_row = level_d_matches.iloc[0]
                                        baseline_mean = float(level_d_row['mean'])
                                        baseline_std = float(level_d_row['std'])
                                        baseline_n = int(level_d_row['n'])
                                        baseline_level = 'D'
                                        ml_baseline_fallback_to_d_count += 1
                                    else:
                                        # No Level D match for is_home, use first row or default
                                        level_d_row = level_d.iloc[0]
                                        baseline_mean = float(level_d_row['mean'])
                                        baseline_std = float(level_d_row['std'])
                                        baseline_n = int(level_d_row['n'])
                                        baseline_level = 'D'
                                        ml_baseline_fallback_to_d_count += 1
                                else:
                                    # No Level D table, use defaults
                                    baseline_mean = 0.5
                                    baseline_std = 0.0
                                    baseline_n = 0
                                    baseline_level = 'D'
                                    ml_baseline_fallback_to_d_count += 1
                            except Exception:
                                # Fallback failed, use defaults
                                baseline_mean = 0.5
                                baseline_std = 0.0
                                baseline_n = 0
                                baseline_level = 'D'
                                ml_baseline_fallback_to_d_count += 1
                        
                        edge_rows.append(_format_edge_row(
                            date=date,
                            game_id=game_id,
                            game=game,
                            market="Moneyline",
                            side="Home",
                            line="",
                            today_odds=ml_home_decimal,
                            today_prob=today_prob,
                            baseline_mean=baseline_mean,
                            baseline_std=baseline_std,
                            baseline_n=baseline_n,
                            edge_threshold=edge_threshold,
                            rest_bucket=rest_bucket,
                            baseline_level=baseline_level,
                            team=team_for_output,
                            opponent=opponent_for_output,
                            opp_bucket=opp_bucket,
                            strength_diff_bucket=strength_diff_bucket,
                        ))
                    else:
                        # Unconditional baseline lookup (fallback)
                        baseline = ml_baselines[
                            (ml_baselines["team"] == home_team) & (ml_baselines["side"] == "Home")
                        ]
                        if not baseline.empty:
                            baseline_mean = baseline.iloc[0]["baseline_mean"]
                            baseline_std = baseline.iloc[0]["baseline_std"]
                            baseline_n = baseline.iloc[0]["baseline_n"]
                            
                            edge_rows.append(_format_edge_row(
                                date=date,
                                game_id=game_id,
                                game=game,
                                market="Moneyline",
                                side="Home",
                                line="",
                                today_odds=ml_home_decimal,
                                today_prob=today_prob,
                                baseline_mean=baseline_mean,
                                baseline_std=baseline_std,
                                baseline_n=baseline_n,
                                edge_threshold=edge_threshold,
                                rest_bucket=None,
                                baseline_level=None,
                                team=team_for_output,
                                opponent=opponent_for_output,
                            ))
        
        if "Moneyline Away" in today_df.columns:
            ml_away_odds = row.get("Moneyline Away")
            ml_away_decimal = parse_price_to_decimal(ml_away_odds) if ml_away_odds is not None else None
            if ml_away_decimal is not None and ml_away_decimal > 1.0:
                # Get team from row based on Side='Away'
                away_team, home_team_opponent = get_team_from_row(row, "Away")
                if away_team is None or home_team_opponent is None:
                    # Data error: cannot determine team/opponent
                    edge_rows.append({
                        "Date": date,
                        "NHL Game ID": game_id if pd.notna(game_id) and game_id != "" else "",
                        "Game": game,
                        "Market": "Moneyline",
                        "Side": "Away",
                        "Line": "",
                        "Today Odds": round(float(ml_away_decimal), 4) if pd.notna(ml_away_decimal) else "",
                        "Today Implied Prob": "",
                        "Rest Bucket": "",
                        "Baseline Mean Prob": "",
                        "Baseline Std": "",
                        "Baseline N": "",
                        "Baseline Level Used": "",
                        "Edge": "",
                        "Flag": "DATA_ERROR",
                        "Sort Key": 0,
                        "Team": "",
                        "Opponent": "",
                        "Opponent Bucket": "",
                        "Strength Diff Bucket": "",
                    })
                    print(f"  WARNING: DATA_ERROR for Moneyline Away - Game: {game}, missing Home Team or Away Team columns")
                    continue
                # Track if we used fallback parsing
                if not has_team_columns:
                    ml_team_parsed_from_game_count += 1
                today_prob = decimal_to_implied_prob(ml_away_decimal)
                if pd.notna(today_prob):
                    # Determine Team and Opponent for output
                    # Away team: Team = Away Team, Opponent = Home Team
                    team_for_output = away_team
                    opponent_for_output = home_team_opponent
                    
                    # Use conditional baselines if available, otherwise fall back to unconditional
                    if conditional_baseline_tables is not None and results_df is not None:
                        # Conditional baseline lookup
                        is_home = False  # Away team is not at home
                        
                        # Get rest_bucket - always set to int 0-3
                        try:
                            rest_bucket_raw = get_today_rest_bucket(away_team, date, results_df)
                            if rest_bucket_raw is None or pd.isna(rest_bucket_raw):
                                rest_bucket = 3
                                ml_rest_bucket_defaulted_count += 1
                                print(f"  WARNING: rest_bucket lookup failed for team '{away_team}', defaulting to 3")
                            else:
                                rest_bucket = int(rest_bucket_raw)
                                if rest_bucket < 0 or rest_bucket > 3:
                                    rest_bucket = 3
                                    ml_rest_bucket_defaulted_count += 1
                                    print(f"  WARNING: rest_bucket out of range ({rest_bucket_raw}) for team '{away_team}', defaulting to 3")
                        except Exception as e:
                            rest_bucket = 3
                            ml_rest_bucket_defaulted_count += 1
                            print(f"  WARNING: rest_bucket lookup exception for team '{away_team}': {e}, defaulting to 3")
                        
                        # Get opponent bucket and strength_diff_bucket for Level A lookup
                        opp_bucket = None
                        strength_diff_bucket = None
                        if home_team_opponent:
                            try:
                                opp_bucket = get_today_opponent_bucket(home_team_opponent, date, results_df)
                                strength_diff_bucket = get_today_strength_diff_bucket(away_team, home_team_opponent, date, results_df)
                            except Exception as e:
                                opp_bucket = "MID"  # Default fallback
                                strength_diff_bucket = "MID"  # Default fallback
                        
                        # Lookup baseline - always returns a level (A/B/C/D)
                        baseline_level = None
                        try:
                            baseline_mean, baseline_std, baseline_n, baseline_level = lookup_baseline(
                                team=away_team,
                                is_home=is_home,
                                rest_bucket=rest_bucket,
                                tables=conditional_baseline_tables,
                                min_n=min_n,
                                opp_bucket=opp_bucket,
                                strength_diff_bucket=strength_diff_bucket,
                                level_a_min_n=level_a_min_n,
                            )
                            # Track Level A usage vs backoff
                            if baseline_level == "A":
                                ml_level_a_used_count += 1
                            elif baseline_level in ["B", "C", "D"]:
                                ml_level_bcd_used_count += 1
                            else:
                                # Check if Level A was attempted but backed off due to N < level_a_min_n
                                level_a_table = conditional_baseline_tables.get("level_a", pd.DataFrame())
                                if not level_a_table.empty and opp_bucket is not None and strength_diff_bucket is not None:
                                    level_a_mask = (
                                        (level_a_table["team"] == away_team)
                                        & (level_a_table["is_home"] == is_home)
                                        & (level_a_table["rest_bucket"] == rest_bucket)
                                        & (level_a_table["opp_bucket"] == opp_bucket)
                                        & (level_a_table["strength_diff_bucket"] == strength_diff_bucket)
                                    )
                                    level_a_matches = level_a_table[level_a_mask]
                                    if not level_a_matches.empty:
                                        level_a_n = level_a_matches.iloc[0]["n"]
                                        if level_a_n < level_a_min_n:
                                            ml_level_a_backed_off_count += 1
                            # Verify baseline_level is valid
                            if baseline_level not in ['A', 'B', 'C', 'D']:
                                baseline_level = None  # Trigger fallback
                        except (KeyError, IndexError, ValueError) as e:
                            # Missing key or lookup failure - fallback to Level D
                            baseline_level = None
                        
                        # Fallback to Level D if lookup failed or returned invalid level
                        if baseline_level is None or baseline_level not in ['A', 'B', 'C', 'D']:
                            try:
                                level_d = conditional_baseline_tables.get('level_d', pd.DataFrame())
                                if not level_d.empty:
                                    level_d_matches = level_d[level_d['is_home'] == is_home]
                                    if not level_d_matches.empty:
                                        level_d_row = level_d_matches.iloc[0]
                                        baseline_mean = float(level_d_row['mean'])
                                        baseline_std = float(level_d_row['std'])
                                        baseline_n = int(level_d_row['n'])
                                        baseline_level = 'D'
                                        ml_baseline_fallback_to_d_count += 1
                                    else:
                                        # No Level D match for is_home, use first row or default
                                        level_d_row = level_d.iloc[0]
                                        baseline_mean = float(level_d_row['mean'])
                                        baseline_std = float(level_d_row['std'])
                                        baseline_n = int(level_d_row['n'])
                                        baseline_level = 'D'
                                        ml_baseline_fallback_to_d_count += 1
                                else:
                                    # No Level D table, use defaults
                                    baseline_mean = 0.5
                                    baseline_std = 0.0
                                    baseline_n = 0
                                    baseline_level = 'D'
                                    ml_baseline_fallback_to_d_count += 1
                            except Exception:
                                # Fallback failed, use defaults
                                baseline_mean = 0.5
                                baseline_std = 0.0
                                baseline_n = 0
                                baseline_level = 'D'
                                ml_baseline_fallback_to_d_count += 1
                        
                        edge_rows.append(_format_edge_row(
                            date=date,
                            game_id=game_id,
                            game=game,
                            market="Moneyline",
                            side="Away",
                            line="",
                            today_odds=ml_away_decimal,
                            today_prob=today_prob,
                            baseline_mean=baseline_mean,
                            baseline_std=baseline_std,
                            baseline_n=baseline_n,
                            edge_threshold=edge_threshold,
                            rest_bucket=rest_bucket,
                            baseline_level=baseline_level,
                            team=team_for_output,
                            opponent=opponent_for_output,
                            opp_bucket=opp_bucket,
                            strength_diff_bucket=strength_diff_bucket,
                        ))
                    else:
                        # Unconditional baseline lookup (fallback)
                        baseline = ml_baselines[
                            (ml_baselines["team"] == away_team) & (ml_baselines["side"] == "Away")
                        ]
                        if not baseline.empty:
                            baseline_mean = baseline.iloc[0]["baseline_mean"]
                            baseline_std = baseline.iloc[0]["baseline_std"]
                            baseline_n = baseline.iloc[0]["baseline_n"]
                            
                            edge_rows.append(_format_edge_row(
                                date=date,
                                game_id=game_id,
                                game=game,
                                market="Moneyline",
                                side="Away",
                                line="",
                                today_odds=ml_away_decimal,
                                today_prob=today_prob,
                                baseline_mean=baseline_mean,
                                baseline_std=baseline_std,
                                baseline_n=baseline_n,
                                edge_threshold=edge_threshold,
                                rest_bucket=None,
                                baseline_level=None,
                                team=team_for_output,
                                opponent=opponent_for_output,
                            ))
        
        # Process Spread markets
        if all(col in today_df.columns for col in ["Spread Line", "Spread Home", "Home Team"]):
            spread_line = row.get("Spread Line")
            spread_home_odds = row.get("Spread Home")
            home_team = row.get("Home Team")
            spread_home_decimal = parse_price_to_decimal(spread_home_odds) if spread_home_odds is not None else None
            if pd.notna(spread_line) and spread_home_decimal is not None and spread_home_decimal > 1.0 and isinstance(home_team, str):
                today_prob = decimal_to_implied_prob(spread_home_decimal)
                if pd.notna(today_prob):
                    # Look up baseline
                    baseline = spread_baselines[
                        (spread_baselines["team"] == home_team)
                        & (spread_baselines["side"] == "Home")
                        & (spread_baselines["line"] == spread_line)
                    ]
                    if not baseline.empty:
                        baseline_mean = baseline.iloc[0]["baseline_mean"]
                        baseline_std = baseline.iloc[0]["baseline_std"]
                        baseline_n = baseline.iloc[0]["baseline_n"]
                        
                        edge_rows.append(_format_edge_row(
                            date=date,
                            game_id=game_id,
                            game=game,
                            market="Spread",
                            side="Home",
                            line=str(spread_line),
                            today_odds=spread_home_decimal,
                            today_prob=today_prob,
                            baseline_mean=baseline_mean,
                            baseline_std=baseline_std,
                            baseline_n=baseline_n,
                            edge_threshold=edge_threshold,
                        ))
        
        if all(col in today_df.columns for col in ["Spread Line", "Spread Away", "Away Team"]):
            spread_line = row.get("Spread Line")
            spread_away_odds = row.get("Spread Away")
            away_team = row.get("Away Team")
            spread_away_decimal = parse_price_to_decimal(spread_away_odds) if spread_away_odds is not None else None
            if pd.notna(spread_line) and spread_away_decimal is not None and spread_away_decimal > 1.0 and isinstance(away_team, str):
                today_prob = decimal_to_implied_prob(spread_away_decimal)
                if pd.notna(today_prob):
                    # Look up baseline
                    baseline = spread_baselines[
                        (spread_baselines["team"] == away_team)
                        & (spread_baselines["side"] == "Away")
                        & (spread_baselines["line"] == spread_line)
                    ]
                    if not baseline.empty:
                        baseline_mean = baseline.iloc[0]["baseline_mean"]
                        baseline_std = baseline.iloc[0]["baseline_std"]
                        baseline_n = baseline.iloc[0]["baseline_n"]
                        
                        edge_rows.append(_format_edge_row(
                            date=date,
                            game_id=game_id,
                            game=game,
                            market="Spread",
                            side="Away",
                            line=str(spread_line),
                            today_odds=spread_away_decimal,
                            today_prob=today_prob,
                            baseline_mean=baseline_mean,
                            baseline_std=baseline_std,
                            baseline_n=baseline_n,
                            edge_threshold=edge_threshold,
                            rest_bucket=None,  # Not implemented for non-moneyline
                            baseline_level=None,
                        ))
        
        # Process Total markets
        if all(col in today_df.columns for col in ["Total Line", "Total Over"]):
            total_line = row.get("Total Line")
            total_over_odds = row.get("Total Over")
            total_over_decimal = parse_price_to_decimal(total_over_odds) if total_over_odds is not None else None
            if pd.notna(total_line) and total_over_decimal is not None and total_over_decimal > 1.0:
                today_prob = decimal_to_implied_prob(total_over_decimal)
                if pd.notna(today_prob):
                    # Look up baseline
                    baseline = total_baselines[
                        (total_baselines["side"] == "Over") & (total_baselines["line"] == total_line)
                    ]
                    if not baseline.empty:
                        baseline_mean = baseline.iloc[0]["baseline_mean"]
                        baseline_std = baseline.iloc[0]["baseline_std"]
                        baseline_n = baseline.iloc[0]["baseline_n"]
                        
                        edge_rows.append(_format_edge_row(
                            date=date,
                            game_id=game_id,
                            game=game,
                            market="Total",
                            side="Over",
                            line=str(total_line),
                            today_odds=total_over_decimal,
                            today_prob=today_prob,
                            baseline_mean=baseline_mean,
                            baseline_std=baseline_std,
                            baseline_n=baseline_n,
                            edge_threshold=edge_threshold,
                            rest_bucket=None,  # Not implemented for non-moneyline
                            baseline_level=None,
                        ))
        
        if all(col in today_df.columns for col in ["Total Line", "Total Under"]):
            total_line = row.get("Total Line")
            total_under_odds = row.get("Total Under")
            total_under_decimal = parse_price_to_decimal(total_under_odds) if total_under_odds is not None else None
            if pd.notna(total_line) and total_under_decimal is not None and total_under_decimal > 1.0:
                today_prob = decimal_to_implied_prob(total_under_decimal)
                if pd.notna(today_prob):
                    # Look up baseline
                    baseline = total_baselines[
                        (total_baselines["side"] == "Under") & (total_baselines["line"] == total_line)
                    ]
                    if not baseline.empty:
                        baseline_mean = baseline.iloc[0]["baseline_mean"]
                        baseline_std = baseline.iloc[0]["baseline_std"]
                        baseline_n = baseline.iloc[0]["baseline_n"]
                        
                        edge_rows.append(_format_edge_row(
                            date=date,
                            game_id=game_id,
                            game=game,
                            market="Total",
                            side="Under",
                            line=str(total_line),
                            today_odds=total_under_decimal,
                            today_prob=today_prob,
                            baseline_mean=baseline_mean,
                            baseline_std=baseline_std,
                            baseline_n=baseline_n,
                            edge_threshold=edge_threshold,
                            rest_bucket=None,  # Not implemented for non-moneyline
                            baseline_level=None,
                        ))
    
    # Print conditional baseline diagnostics summary
    if conditional_baseline_tables is not None:
        print(f"\n=== Conditional Baseline Diagnostics ===")
        print(f"Moneyline rows where rest_bucket was defaulted to 3: {ml_rest_bucket_defaulted_count}")
        print(f"Moneyline rows where baseline lookup fell back to Level D: {ml_baseline_fallback_to_d_count}")
        print(f"Moneyline rows using Level A baseline: {ml_level_a_used_count}")
        print(f"Moneyline rows backed off from Level A (N < {level_a_min_n}): {ml_level_a_backed_off_count}")
        print(f"Moneyline rows using Level B/C/D baseline: {ml_level_bcd_used_count}")
        print(f"Level A minimum N threshold: {level_a_min_n}")
    
    # Print team mapping diagnostics
    if ml_team_parsed_from_game_count > 0:
        print(f"\nWARNING: {ml_team_parsed_from_game_count} moneyline rows used Game string fallback for team mapping")
        print("  (Home Team/Away Team columns missing)")
    
    edges_df = pd.DataFrame(edge_rows)
    
    # Moneyline sanity check: detect potential team mapping reversals
    if not edges_df.empty and "Market" in edges_df.columns:
        ml_df = edges_df[edges_df["Market"] == "Moneyline"].copy()
        if not ml_df.empty:
            # Convert probability columns to numeric
            ml_df["Today Implied Prob"] = pd.to_numeric(ml_df["Today Implied Prob"], errors="coerce")
            ml_df["Baseline Mean Prob"] = pd.to_numeric(ml_df["Baseline Mean Prob"], errors="coerce")
            
            # Identify suspicious rows: high today prob but low baseline prob
            suspicious = ml_df[
                (ml_df["Today Implied Prob"] >= 0.65) & 
                (ml_df["Baseline Mean Prob"] <= 0.40)
            ]
            
            suspicious_count = len(suspicious)
            ml_total = len(ml_df)
            suspicious_pct = (suspicious_count / ml_total * 100) if ml_total > 0 else 0
            
            if suspicious_count >= 2 or suspicious_pct > 10.0:
                print(f"\n⚠️  WARNING: {suspicious_count} moneyline rows ({suspicious_pct:.1f}%) have Today Implied Prob >= 0.65 and Baseline Mean Prob <= 0.40")
                print("  This may indicate team mapping is reversed (Home/Away swapped).")
                
                # Print 5 example rows
                example_cols = ["Game", "Side", "Team", "Opponent", "Today Implied Prob", 
                               "Baseline Mean Prob", "Rest Bucket", "Baseline Level Used"]
                available_cols = [col for col in example_cols if col in suspicious.columns]
                example_rows = suspicious[available_cols].head(5)
                
                if not example_rows.empty:
                    print("\n  Example rows:")
                    print(example_rows.to_string(index=False))
    
    return edges_df


def main():
    parser = argparse.ArgumentParser(
        description="Stage 3: Compute edges by comparing today's odds against historical baselines"
    )
    parser.add_argument(
        "--results_csv",
        default="data/history/odds_history.csv",
        help="Historical odds snapshots CSV (moneyline/spread/total prices). Default: data/history/odds_history.csv",
    )
    parser.add_argument(
        "--today_stage2_csv",
        required=True,
        help="Today's Stage 2 discrepancies CSV",
    )
    parser.add_argument(
        "--edge_threshold",
        type=float,
        default=0.03,
        help="Edge threshold for flagging (abs(edge) >= threshold)",
    )

    # NEW: conditional moneyline baselines from historical game outcomes
    parser.add_argument(
        "--historical_results_csv",
        type=str,
        default=None,
        help="Historical game results CSV (final outcomes) used to build conditional moneyline baselines. "
             "If omitted, Stage 3 uses unconditional baselines only.",
    )
    parser.add_argument(
        "--min_n",
        type=int,
        default=30,
        help="Minimum sample size for baseline selection (Levels B/C/D) (default: 30)",
    )
    parser.add_argument(
        "--level_a_min_n",
        type=int,
        default=None,
        help="Minimum sample size for Level A baseline (default: None, uses --min_n)",
    )

    args = parser.parse_args()

    
    # Validate input files
    results_path = Path(args.results_csv)
    today_path = Path(args.today_stage2_csv)
    
    if not results_path.exists():
        raise SystemExit(f"ERROR: results_csv not found: {results_path}")
    if not today_path.exists():
        raise SystemExit(f"ERROR: today_stage2_csv not found: {today_path}")
    
    # Read CSVs
    try:
        hist_df = pd.read_csv(results_path)
    except Exception as e:
        raise SystemExit(f"ERROR: Failed to read results_csv: {e}")
    
    try:
        today_df = pd.read_csv(today_path)
    except Exception as e:
        raise SystemExit(f"ERROR: Failed to read today_stage2_csv: {e}")
    
    if hist_df.empty:
        raise SystemExit("ERROR: results_csv is empty")
    if today_df.empty:
        raise SystemExit("ERROR: today_stage2_csv is empty")
    
    # Normalize column names
    hist_df = normalize_columns(hist_df)
    today_df = normalize_columns(today_df)
    
    # Validate that historical CSV contains odds columns
    odds_columns = ["Moneyline Home", "Moneyline Away", "Spread Home", "Spread Away", "Total Over", "Total Under"]
    hist_odds_cols = [col for col in odds_columns if col in hist_df.columns]
    
    if not hist_odds_cols:
        # Print first 20 column names to help debug
        hist_cols_sample = list(hist_df.columns[:20])
        raise SystemExit(
            f"ERROR: results_csv has no odds columns and looks like a results/boxscore file (e.g., Home Goals).\n"
            f"Stage 3 requires historical odds snapshots (moneyline/spread/total prices).\n"
            f"Point --results_csv to data/history/odds_history.csv (or similar).\n\n"
            f"Historical CSV columns (first 20): {hist_cols_sample}"
        )
    
    # Determine today's dates to exclude from historical baselines
    today_dates = set()
    if "Date" in today_df.columns:
        today_dates = set(today_df["Date"].dropna().astype(str).unique())
    
    # Filter historical data to exclude today's dates
    hist_rows_total = len(hist_df)
    if "Date" in hist_df.columns and today_dates:
        # Convert Date column to string for comparison
        hist_df["Date"] = hist_df["Date"].astype(str)
        hist_df = hist_df[~hist_df["Date"].isin(today_dates)]
    hist_rows_after_exclusion = len(hist_df)
    
    print(f"Historical rows total: {hist_rows_total}")
    print(f"Historical rows after excluding today's date(s) {sorted(today_dates)}: {hist_rows_after_exclusion}")
    
    # Validate that we have historical data after exclusion
    if hist_rows_after_exclusion == 0:
        raise ValueError(
            f"No historical odds remain after excluding today's date(s) {sorted(today_dates)}. "
            f"Add prior-day odds snapshots to odds_history.csv."
        )
    
    # Debug: print first 5 normalized column names
    print(f"Historical CSV normalized columns (first 5): {list(hist_df.columns[:5])}")
    print(f"Today CSV normalized columns (first 5): {list(today_df.columns[:5])}")
    
    # Compute baselines for each market
    print("Computing baselines from historical data...")
    ml_baselines = compute_baselines_moneyline(hist_df)
    spread_baselines = compute_baselines_spread(hist_df)
    total_baselines = compute_baselines_total(hist_df)
    
    # Compute conditional baselines if historical results CSV is provided
    conditional_baseline_tables = None
    results_df_for_baselines = None
    if args.historical_results_csv is None:
        print("\nWARNING: Conditional baselines DISABLED; using unconditional baselines only.")
        print("  To enable conditional baselines, provide --historical_results_csv")
    elif args.historical_results_csv:
        results_path = Path(args.historical_results_csv)
        if not results_path.exists():
            print(f"\nWARNING: --historical_results_csv not found: {results_path}")
            print("  Falling back to unconditional baselines only.")
            conditional_baseline_tables = None
            results_df_for_baselines = None
        else:
            try:
                results_df_for_baselines = pd.read_csv(results_path)
                print("Building conditional baselines from historical results...")
                
                # Build team-perspective rows
                team_games_df = build_team_game_rows(results_df_for_baselines)
                if not team_games_df.empty:
                    # Add rest features
                    team_games_df = add_rest_features(team_games_df)
                    # Add opponent strength features
                    team_games_df = add_opponent_strength_features(team_games_df)
                    
                    # Compute baseline tables
                    conditional_baseline_tables = compute_baseline_tables(team_games_df)
                    
                    print(f"  Conditional baselines computed:")
                    print(f"    Level A (team, is_home, rest_bucket, opp_bucket): {len(conditional_baseline_tables['level_a'])} rows")
                    print(f"    Level B (team, is_home): {len(conditional_baseline_tables['level_b'])} rows")
                    print(f"    Level C (team): {len(conditional_baseline_tables['level_c'])} rows")
                    print(f"    Level D (league, is_home): {len(conditional_baseline_tables['level_d'])} rows")
                else:
                    print("WARNING: No team game rows generated from results CSV, skipping conditional baselines")
            except Exception as e:
                print(f"WARNING: Failed to build conditional baselines: {e}")
                print("  Falling back to unconditional baselines")
                import traceback
                traceback.print_exc()
    
    # Debug: print counts of usable rows
    hist_ml_count = 0
    if "Moneyline Home" in hist_df.columns and "Moneyline Away" in hist_df.columns:
        for col in ["Moneyline Home", "Moneyline Away"]:
            parsed = hist_df[col].apply(parse_price_to_decimal)
            hist_ml_count += (parsed.notna() & (parsed > 1.0)).sum()
    print(f"  Historical rows with usable moneyline prices: {hist_ml_count}")
    
    hist_spread_count = 0
    if all(c in hist_df.columns for c in ["Spread Home", "Spread Away"]):
        for col in ["Spread Home", "Spread Away"]:
            parsed = hist_df[col].apply(parse_price_to_decimal)
            hist_spread_count += (parsed.notna() & (parsed > 1.0)).sum()
    print(f"  Historical rows with usable spread prices: {hist_spread_count}")
    
    hist_total_count = 0
    if all(c in hist_df.columns for c in ["Total Over", "Total Under"]):
        for col in ["Total Over", "Total Under"]:
            parsed = hist_df[col].apply(parse_price_to_decimal)
            hist_total_count += (parsed.notna() & (parsed > 1.0)).sum()
    print(f"  Historical rows with usable total prices: {hist_total_count}")
    
    print(f"  Moneyline baselines: {len(ml_baselines)} team/side combinations")
    print(f"  Spread baselines: {len(spread_baselines)} team/side/line combinations")
    print(f"  Total baselines: {len(total_baselines)} side/line combinations")
    
    # Process today's games and compute edges
    print("Computing edges for today's games...")
    edges_df = process_today_edges(
        today_df,
        ml_baselines,
        spread_baselines,
        total_baselines,
        args.edge_threshold,
        conditional_baseline_tables=conditional_baseline_tables,
        results_df=results_df_for_baselines,
        min_n=args.min_n,
        level_a_min_n=args.level_a_min_n,
    )
    
    if edges_df.empty:
        print("WARNING: No edges computed. Check that today's CSV has matching columns with historical data.")
        # Create empty output with correct columns
        edges_df = pd.DataFrame(columns=[
            "Date", "NHL Game ID", "Game", "Market", "Side", "Line",
            "Today Odds", "Today Implied Prob", "Baseline Mean Prob",
            "Baseline Std", "Baseline N", "Edge", "Flag", "Sort Key"
        ])
    else:
        # Sort by Sort Key (absolute edge, descending)
        # Convert empty strings to 0 for sorting
        edges_df = edges_df.copy()
        edges_df["Sort Key"] = pd.to_numeric(edges_df["Sort Key"], errors="coerce").fillna(0)
        edges_df = edges_df.sort_values("Sort Key", ascending=False, na_position="last")
        # Convert back: 0 becomes empty string for CSV output
        edges_df["Sort Key"] = edges_df["Sort Key"].apply(
            lambda x: "" if (x == 0 or pd.isna(x)) else round(x, 4)
        )
    
    # Format DataFrame for Excel: replace NaNs with empty strings, ensure proper date format
    edges_df = edges_df.copy()
    # Convert Date to string format YYYY-MM-DD if it's a datetime
    if "Date" in edges_df.columns:
        edges_df["Date"] = pd.to_datetime(edges_df["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
        edges_df["Date"] = edges_df["Date"].fillna("")
    # Replace NaNs with empty strings for Excel compatibility
    edges_df = edges_df.fillna("")
    
    # Write output with Excel-friendly CSV formatting (comma delimiter, quoted fields when needed)
    out_path = Path("outputs") / "stage3_edges.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Use default quoting (QUOTE_MINIMAL) which quotes fields containing commas, quotes, or newlines
    edges_df.to_csv(out_path, index=False)
    print(f"\nWrote -> {out_path}")
    
    # Print summary
    print(f"\n=== Summary ===")
    print(f"Rows processed: {len(today_df)}")
    print(f"Edges computed: {len(edges_df)}")
    edge_only_count = (edges_df['Flag'] == 'EDGE').sum()
    print(f"EDGE flags (abs(edge) >= {args.edge_threshold}, excluding MODEL_MISMATCH): {edge_only_count}")
    insufficient_history_count = (edges_df['Flag'] == 'INSUFFICIENT_HISTORY').sum()
    if insufficient_history_count > 0:
        print(f"INSUFFICIENT_HISTORY flags (baseline N < 5): {insufficient_history_count}")
    model_mismatch_count = (edges_df['Flag'] == 'MODEL_MISMATCH').sum()
    if model_mismatch_count > 0:
        print(f"MODEL_MISMATCH flags (model abstains): {model_mismatch_count}")
    
    # Print top 10 EDGE rows (excluding MODEL_MISMATCH)
    edge_rows_df = edges_df[edges_df['Flag'] == 'EDGE'].copy()
    if not edge_rows_df.empty and 'Edge' in edge_rows_df.columns:
        # Convert Edge to numeric for sorting
        edge_rows_df['Edge'] = pd.to_numeric(edge_rows_df['Edge'], errors='coerce')
        edge_rows_df['Abs Edge'] = edge_rows_df['Edge'].abs()
        top_10_edges = edge_rows_df.nlargest(10, 'Abs Edge')
        print(f"\n=== Top 10 EDGE Rows (by absolute edge) ===")
        display_cols = ['Game', 'Market', 'Side', 'Today Implied Prob', 'Baseline Mean Prob', 'Edge', 'Flag', 'Baseline Level Used']
        available_cols = [col for col in display_cols if col in top_10_edges.columns]
        print(top_10_edges[available_cols].to_string(index=False))
    
    # Print top 5 MODEL_MISMATCH rows for debugging
    mismatch_rows_df = edges_df[edges_df['Flag'] == 'MODEL_MISMATCH'].copy()
    if not mismatch_rows_df.empty and 'Edge' in mismatch_rows_df.columns:
        mismatch_rows_df['Edge'] = pd.to_numeric(mismatch_rows_df['Edge'], errors='coerce')
        mismatch_rows_df['Abs Edge'] = mismatch_rows_df['Edge'].abs()
        top_5_mismatch = mismatch_rows_df.nlargest(5, 'Abs Edge')
        print(f"\n=== Top 5 MODEL_MISMATCH Rows (by absolute edge) ===")
        display_cols = ['Game', 'Market', 'Side', 'Today Implied Prob', 'Baseline Mean Prob', 'Edge', 'Flag', 'Baseline Level Used']
        available_cols = [col for col in display_cols if col in top_5_mismatch.columns]
        print(top_5_mismatch[available_cols].to_string(index=False))
    
    # Sanity check: warn if many moneyline rows use Level D (league anchor)
    if conditional_baseline_tables is not None and not edges_df.empty:
        ml_rows = edges_df[edges_df["Market"] == "Moneyline"]
        if not ml_rows.empty and "Baseline Level Used" in ml_rows.columns:
            level_d_count = (ml_rows["Baseline Level Used"] == "D").sum()
            level_d_pct = (level_d_count / len(ml_rows)) * 100 if len(ml_rows) > 0 else 0
            if level_d_pct > 50:
                print(f"\nWARNING: {level_d_pct:.1f}% of moneyline rows use Level D (league anchor) baseline.")
                print(f"  This indicates insufficient team-specific history. Consider:")
                print(f"  - Adding more historical results to --historical_results_csv")
                print(f"  - Reducing --min_n threshold (currently {args.min_n})")
    
    if not edges_df.empty:
        print(f"\nTop 10 by absolute edge:")
        top_10 = edges_df.head(10)
        for _, row in top_10.iterrows():
            edge_str = f"{row['Edge']:+.4f}" if pd.notna(row['Edge']) and row['Edge'] != "" else "N/A"
            print(
                f"  {row['Game']:40s} | {row['Market']:8s} {row['Side']:5s} | "
                f"Edge: {edge_str} | {row['Flag']}"
            )


if __name__ == "__main__":
    main()
