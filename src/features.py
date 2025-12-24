"""
Feature engineering for conditional baselines.

This module handles building team-perspective historical data and computing
rest features (rest days and rest buckets) from game results.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def build_team_game_rows(results_df: pd.DataFrame, debug_game_id: str | None = None, debug_date: str | None = None) -> pd.DataFrame:
    """
    Build a team-perspective historical table from results.
    
    Creates one row per (game, team) with columns:
    - date: Game date
    - game_id: NHL Game ID (if available)
    - team: Team name
    - opponent: Opponent team name
    - is_home: True if team is home, False if away
    - team_win: 1 if team won, 0 if lost
    - rest_days: Days of rest (will be computed by add_rest_features)
    - rest_bucket: Rest bucket category (will be computed by add_rest_features)
    
    Args:
        results_df: DataFrame with columns:
            - Date (YYYY-MM-DD format)
            - Home Team
            - Away Team
            - Home Goals (or score)
            - Away Goals (or score)
            - NHL Game ID (optional)
        debug_game_id: Optional game ID to enable debug output for that game
        debug_date: Optional date (YYYY-MM-DD) to enable debug output for that date
    
    Returns:
        DataFrame with one row per team per game
    
    Note:
        Ensures team_win values are complementary: if home team wins (1), away team loses (0),
        and vice versa. In case of a tie (shouldn't happen in NHL), both get 0.
    """
    required_cols = ["Date", "Home Team", "Away Team"]
    missing = [col for col in required_cols if col not in results_df.columns]
    if missing:
        raise ValueError(f"results_df missing required columns: {missing}")
    
    # Check for score columns (need either Home Goals/Away Goals or winner indicator)
    has_home_goals = "Home Goals" in results_df.columns
    has_away_goals = "Away Goals" in results_df.columns
    
    if not (has_home_goals and has_away_goals):
        raise ValueError(
            "results_df must have 'Home Goals' and 'Away Goals' columns to determine winners. "
            f"Available columns: {list(results_df.columns)}"
        )
    
    rows = []
    debug_enabled = debug_game_id is not None or debug_date is not None
    
    for _, game_row in results_df.iterrows():
        date = game_row["Date"]
        game_id = game_row.get("NHL Game ID", "")
        home_team = game_row["Home Team"]
        away_team = game_row["Away Team"]
        home_goals = game_row["Home Goals"]
        away_goals = game_row["Away Goals"]
        
        # Skip if teams are missing
        if pd.isna(home_team) or pd.isna(away_team):
            continue
        
        # Skip if scores are missing
        if pd.isna(home_goals) or pd.isna(away_goals):
            continue
        
        # Determine winner (1 if team won, 0 if lost)
        # Note: In NHL, games don't end in ties (OT/SO determines winner)
        # But we handle ties gracefully: both teams get 0 (neither won)
        home_won = 1 if home_goals > away_goals else 0
        away_won = 1 if away_goals > home_goals else 0
        
        # Assertion: team_win values must be complementary (unless tie)
        # If home won, away must have lost (0), and vice versa
        # If tie, both are 0
        assert (home_won == 1 and away_won == 0) or (home_won == 0 and away_won == 1) or (home_won == 0 and away_won == 0), \
            f"team_win not complementary: home_won={home_won}, away_won={away_won}, home_goals={home_goals}, away_goals={away_goals}"
        
        # Check if this is the debug game
        is_debug_game = False
        if debug_enabled:
            if debug_game_id and str(game_id) == str(debug_game_id):
                is_debug_game = True
            elif debug_date and str(date) == str(debug_date):
                is_debug_game = True
        
        if is_debug_game:
            print(f"\n=== DEBUG: Game ID={game_id}, Date={date} ===")
            print(f"  home_team: {home_team}")
            print(f"  away_team: {away_team}")
            print(f"  home_score: {home_goals}")
            print(f"  away_score: {away_goals}")
        
        # Home team row
        home_row = {
            "date": date,
            "game_id": game_id if pd.notna(game_id) else "",
            "team": home_team,
            "opponent": away_team,
            "is_home": True,
            "team_win": home_won,
        }
        rows.append(home_row)
        
        if is_debug_game:
            print(f"  Generated HOME row: (team={home_row['team']}, is_home={home_row['is_home']}, team_win={home_row['team_win']})")
        
        # Away team row
        away_row = {
            "date": date,
            "game_id": game_id if pd.notna(game_id) else "",
            "team": away_team,
            "opponent": home_team,
            "is_home": False,
            "team_win": away_won,
        }
        rows.append(away_row)
        
        if is_debug_game:
            print(f"  Generated AWAY row: (team={away_row['team']}, is_home={away_row['is_home']}, team_win={away_row['team_win']})")
            print(f"  ✓ team_win values are complementary: {home_won} + {away_won} = {home_won + away_won}")
        
        # Final assertion: ensure away row team_win is complement of home row team_win
        # (they should sum to 1 unless it's a tie, in which case both are 0)
        win_sum = home_won + away_won
        assert win_sum in [0, 1], \
            f"team_win values should sum to 0 (tie) or 1 (one winner), but got {win_sum} for game {game_id}"
    
    team_df = pd.DataFrame(rows)
    
    # Convert date to datetime for sorting and calculations
    if not team_df.empty:
        team_df["date"] = pd.to_datetime(team_df["date"], errors="coerce")
        team_df = team_df.sort_values(["team", "date"])
    
    return team_df


def add_rest_features(team_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add rest_days and rest_bucket columns to team game rows.
    
    rest_days = max(0, (date - prev_game_date).days - 1)
    rest_bucket ∈ {0, 1, 2, 3+} where:
    - 0: 0 rest days
    - 1: 1 rest day
    - 2: 2 rest days
    - 3: 3+ rest days
    
    Args:
        team_df: DataFrame from build_team_game_rows (must have 'team' and 'date' columns)
    
    Returns:
        DataFrame with added 'rest_days' and 'rest_bucket' columns
    """
    if team_df.empty:
        return team_df.copy()
    
    df = team_df.copy()
    
    # Ensure date is datetime
    if df["date"].dtype != "datetime64[ns]":
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    
    # Compute rest_days per team
    df["rest_days"] = 0.0  # Initialize
    
    for team in df["team"].unique():
        team_mask = df["team"] == team
        team_games = df[team_mask].sort_values("date")
        
        if len(team_games) > 1:
            # Compute days between consecutive games
            prev_date = team_games["date"].iloc[0]
            rest_days_list = [0.0]  # First game has 0 rest days
            
            for i in range(1, len(team_games)):
                curr_date = team_games["date"].iloc[i]
                days_diff = (curr_date - prev_date).days - 1
                rest_days_list.append(max(0, days_diff))
                prev_date = curr_date
            
            # Assign back to dataframe
            df.loc[team_mask, "rest_days"] = rest_days_list
    
    # Convert rest_days to integer
    df["rest_days"] = df["rest_days"].astype(int)
    
    # Compute rest_bucket: 0, 1, 2, 3+
    df["rest_bucket"] = df["rest_days"].clip(upper=3)  # Clip to max 3 for bucket
    
    return df


def add_opponent_strength_features(team_df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Add opponent strength bucket to team game rows.
    
    Computes rolling win% for each opponent over their last N games (or season-to-date)
    and assigns opp_bucket ∈ {"LOW", "MID", "HIGH"} based on terciles.
    
    Args:
        team_df: DataFrame from build_team_game_rows + add_rest_features
            Must have columns: date, team, opponent, team_win
        window: Number of games to use for rolling win% (default: 20)
    
    Returns:
        DataFrame with added 'opp_bucket' column
    """
    if team_df.empty:
        return team_df.copy()
    
    df = team_df.copy()
    
    # Ensure date is datetime
    if df["date"].dtype != "datetime64[ns]":
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    
    # Sort by date for rolling calculations
    df = df.sort_values(["team", "date"]).reset_index(drop=True)
    
    # Compute rolling win% for each team (to determine opponent strength)
    # Build a lookup: for each game date, what is each team's rolling win%?
    team_win_pcts = {}  # {(date, team): win_pct}
    
    for team in df["team"].unique():
        team_games = df[df["team"] == team].sort_values("date")
        
        if len(team_games) == 0:
            continue
        
        # Compute rolling win% (use min(window, games_played) games)
        team_games = team_games.copy()
        team_games["rolling_wins"] = team_games["team_win"].rolling(window=window, min_periods=1).sum()
        team_games["rolling_games"] = team_games["team_win"].rolling(window=window, min_periods=1).count()
        team_games["rolling_win_pct"] = team_games["rolling_wins"] / team_games["rolling_games"]
        
        # Store win% at each date
        for _, row in team_games.iterrows():
            team_win_pcts[(row["date"], team)] = row["rolling_win_pct"]
    
    # For each row, look up team's and opponent's win% at that game date
    df["team_roll_wpct"] = df.apply(
        lambda row: team_win_pcts.get((row["date"], row["team"]), 0.5),
        axis=1
    )
    df["opp_roll_wpct"] = df.apply(
        lambda row: team_win_pcts.get((row["date"], row["opponent"]), 0.5),
        axis=1
    )
    
    # Compute strength difference: team_roll_wpct - opp_roll_wpct
    df["strength_diff"] = df["team_roll_wpct"] - df["opp_roll_wpct"]
    
    # Compute terciles across all opponent win% values for opp_bucket
    all_opp_win_pcts = df["opp_roll_wpct"].dropna()
    if len(all_opp_win_pcts) >= 3:
        opp_low_threshold = all_opp_win_pcts.quantile(0.333)
        opp_high_threshold = all_opp_win_pcts.quantile(0.667)
        
        def assign_opp_bucket(win_pct):
            if pd.isna(win_pct):
                return "MID"  # Default if missing
            if win_pct < opp_low_threshold:
                return "LOW"
            elif win_pct < opp_high_threshold:
                return "MID"
            else:
                return "HIGH"
        
        df["opp_bucket"] = df["opp_roll_wpct"].apply(assign_opp_bucket)
    else:
        # Not enough data for terciles, default all to MID
        df["opp_bucket"] = "MID"
    
    # Compute terciles across all strength_diff values for strength_diff_bucket
    all_strength_diffs = df["strength_diff"].dropna()
    if len(all_strength_diffs) >= 3:
        diff_low_threshold = all_strength_diffs.quantile(0.333)
        diff_high_threshold = all_strength_diffs.quantile(0.667)
        
        def assign_strength_diff_bucket(diff):
            if pd.isna(diff):
                return "MID"  # Default if missing
            if diff < diff_low_threshold:
                return "LOW"
            elif diff < diff_high_threshold:
                return "MID"
            else:
                return "HIGH"
        
        df["strength_diff_bucket"] = df["strength_diff"].apply(assign_strength_diff_bucket)
    else:
        # Not enough data for terciles, default all to MID
        df["strength_diff_bucket"] = "MID"
    
    # Drop temporary columns
    df = df.drop(columns=["team_roll_wpct", "opp_roll_wpct", "strength_diff"])
    
    return df


def get_today_opponent_bucket(
    opponent: str,
    game_date: str | datetime,
    results_df: pd.DataFrame,
    window: int = 20,
) -> str:
    """
    Get opponent strength bucket for a team's opponent on a given game date.
    
    Computes rolling win% for the opponent over their last N games and assigns
    opp_bucket ∈ {"LOW", "MID", "HIGH"} based on terciles across all historical games.
    
    Args:
        opponent: Opponent team name
        game_date: Date of the game (YYYY-MM-DD string or datetime)
        results_df: Historical results DataFrame with Date, Home Team, Away Team, Home Goals, Away Goals
        window: Number of games to use for rolling win% (default: 20)
    
    Returns:
        Opponent bucket ("LOW", "MID", or "HIGH")
    """
    if results_df.empty:
        return "MID"  # Default to MID if no history
    
    # Convert game_date to datetime
    if isinstance(game_date, str):
        game_date = pd.to_datetime(game_date, errors="coerce")
    if pd.isna(game_date):
        return "MID"  # Default if date is invalid
    
    # Build team games to compute opponent's win%
    team_games_df = build_team_game_rows(results_df)
    if team_games_df.empty:
        return "MID"
    
    # Filter to opponent's games before game_date
    opp_mask = team_games_df["team"] == opponent
    before_mask = team_games_df["date"] < game_date
    opp_before = team_games_df[opp_mask & before_mask]
    
    if opp_before.empty:
        return "MID"  # No previous games, default to MID
    
    # Sort by date and compute rolling win%
    opp_before = opp_before.sort_values("date")
    opp_before = opp_before.copy()
    opp_before["rolling_wins"] = opp_before["team_win"].rolling(window=window, min_periods=1).sum()
    opp_before["rolling_games"] = opp_before["team_win"].rolling(window=window, min_periods=1).count()
    opp_before["rolling_win_pct"] = opp_before["rolling_wins"] / opp_before["rolling_games"]
    
    # Get most recent win% (for the game just before game_date)
    if len(opp_before) > 0:
        most_recent_win_pct = opp_before["rolling_win_pct"].iloc[-1]
    else:
        return "MID"
    
    # Compute terciles across ALL historical games to determine thresholds
    # (This should ideally be computed once, but for simplicity we compute here)
    all_team_games = build_team_game_rows(results_df)
    if not all_team_games.empty:
        all_team_games = all_team_games.sort_values(["team", "date"]).reset_index(drop=True)
        all_win_pcts = []
        
        for team in all_team_games["team"].unique():
            team_games = all_team_games[all_team_games["team"] == team].sort_values("date")
            team_games = team_games.copy()
            team_games["rolling_wins"] = team_games["team_win"].rolling(window=window, min_periods=1).sum()
            team_games["rolling_games"] = team_games["team_win"].rolling(window=window, min_periods=1).count()
            team_games["rolling_win_pct"] = team_games["rolling_wins"] / team_games["rolling_games"]
            all_win_pcts.extend(team_games["rolling_win_pct"].dropna().tolist())
        
        if len(all_win_pcts) >= 3:
            low_threshold = pd.Series(all_win_pcts).quantile(0.333)
            high_threshold = pd.Series(all_win_pcts).quantile(0.667)
            
            if pd.isna(most_recent_win_pct) or most_recent_win_pct < low_threshold:
                return "LOW"
            elif most_recent_win_pct < high_threshold:
                return "MID"
            else:
                return "HIGH"
    
    return "MID"  # Default fallback


def get_today_strength_diff_bucket(
    team: str,
    opponent: str,
    game_date: str | datetime,
    results_df: pd.DataFrame,
    window: int = 20,
) -> str:
    """
    Get strength difference bucket for a team vs opponent on a given game date.
    
    Computes rolling win% for both team and opponent, then computes
    strength_diff = team_roll_wpct - opp_roll_wpct, and assigns
    strength_diff_bucket ∈ {"LOW", "MID", "HIGH"} based on terciles across all historical games.
    
    Args:
        team: Team name
        opponent: Opponent team name
        game_date: Date of the game (YYYY-MM-DD string or datetime)
        results_df: Historical results DataFrame with Date, Home Team, Away Team, Home Goals, Away Goals
        window: Number of games to use for rolling win% (default: 20)
    
    Returns:
        Strength difference bucket ("LOW", "MID", or "HIGH")
    """
    if results_df.empty:
        return "MID"  # Default to MID if no history
    
    # Convert game_date to datetime
    if isinstance(game_date, str):
        game_date = pd.to_datetime(game_date, errors="coerce")
    if pd.isna(game_date):
        return "MID"  # Default if date is invalid
    
    # Build team games to compute rolling win% for both teams
    team_games_df = build_team_game_rows(results_df)
    if team_games_df.empty:
        return "MID"
    
    # Get team's rolling win% as of game_date
    team_mask = team_games_df["team"] == team
    team_before_mask = team_games_df["date"] < game_date
    team_before = team_games_df[team_mask & team_before_mask]
    
    if team_before.empty:
        team_roll_wpct = 0.5  # Default if no prior games
    else:
        team_before = team_before.sort_values("date")
        team_before = team_before.copy()
        team_before["rolling_wins"] = team_before["team_win"].rolling(window=window, min_periods=1).sum()
        team_before["rolling_games"] = team_before["team_win"].rolling(window=window, min_periods=1).count()
        team_before["rolling_win_pct"] = team_before["rolling_wins"] / team_before["rolling_games"]
        team_roll_wpct = team_before["rolling_win_pct"].iloc[-1] if len(team_before) > 0 else 0.5
    
    # Get opponent's rolling win% as of game_date
    opp_mask = team_games_df["team"] == opponent
    opp_before_mask = team_games_df["date"] < game_date
    opp_before = team_games_df[opp_mask & opp_before_mask]
    
    if opp_before.empty:
        opp_roll_wpct = 0.5  # Default if no prior games
    else:
        opp_before = opp_before.sort_values("date")
        opp_before = opp_before.copy()
        opp_before["rolling_wins"] = opp_before["team_win"].rolling(window=window, min_periods=1).sum()
        opp_before["rolling_games"] = opp_before["team_win"].rolling(window=window, min_periods=1).count()
        opp_before["rolling_win_pct"] = opp_before["rolling_wins"] / opp_before["rolling_games"]
        opp_roll_wpct = opp_before["rolling_win_pct"].iloc[-1] if len(opp_before) > 0 else 0.5
    
    # Compute strength difference
    strength_diff = team_roll_wpct - opp_roll_wpct
    
    # Compute terciles across ALL historical games to determine thresholds
    all_team_games = build_team_game_rows(results_df)
    if not all_team_games.empty:
        all_team_games = all_team_games.sort_values(["team", "date"]).reset_index(drop=True)
        all_strength_diffs = []
        
        # Compute rolling win% for all teams at all dates
        team_win_pcts = {}
        for t in all_team_games["team"].unique():
            t_games = all_team_games[all_team_games["team"] == t].sort_values("date")
            t_games = t_games.copy()
            t_games["rolling_wins"] = t_games["team_win"].rolling(window=window, min_periods=1).sum()
            t_games["rolling_games"] = t_games["team_win"].rolling(window=window, min_periods=1).count()
            t_games["rolling_win_pct"] = t_games["rolling_wins"] / t_games["rolling_games"]
            for _, r in t_games.iterrows():
                team_win_pcts[(r["date"], t)] = r["rolling_win_pct"]
        
        # Compute strength_diff for all historical games
        for _, r in all_team_games.iterrows():
            team_wpct = team_win_pcts.get((r["date"], r["team"]), 0.5)
            opp_wpct = team_win_pcts.get((r["date"], r["opponent"]), 0.5)
            all_strength_diffs.append(team_wpct - opp_wpct)
        
        if len(all_strength_diffs) >= 3:
            diff_low_threshold = pd.Series(all_strength_diffs).quantile(0.333)
            diff_high_threshold = pd.Series(all_strength_diffs).quantile(0.667)
            
            if pd.isna(strength_diff) or strength_diff < diff_low_threshold:
                return "LOW"
            elif strength_diff < diff_high_threshold:
                return "MID"
            else:
                return "HIGH"
    
    return "MID"  # Default fallback


def get_today_rest_bucket(
    team: str,
    game_date: str | datetime,
    results_df: pd.DataFrame,
) -> int:
    """
    Get rest_bucket for a team on a given game date based on historical results.
    
    Looks up the most recent prior game for the team in results_df and computes
    rest_bucket based on days between that game and game_date.
    
    Args:
        team: Team name
        game_date: Date of the game (YYYY-MM-DD string or datetime)
        results_df: Historical results DataFrame with Date, Home Team, Away Team
    
    Returns:
        Rest bucket (0, 1, 2, or 3)
    """
    if results_df.empty:
        return 3  # Default to 3+ if no history
    
    # Convert game_date to datetime
    if isinstance(game_date, str):
        game_date = pd.to_datetime(game_date, errors="coerce")
    if pd.isna(game_date):
        return 3  # Default if date is invalid
    
    # Build team games to find previous game
    team_games_df = build_team_game_rows(results_df)
    if team_games_df.empty:
        return 3
    
    # Filter to this team and dates before game_date
    team_mask = team_games_df["team"] == team
    before_mask = team_games_df["date"] < game_date
    team_before = team_games_df[team_mask & before_mask]
    
    if team_before.empty:
        return 3  # No previous games, default to 3+
    
    # Get most recent game date
    most_recent_date = team_before["date"].max()
    
    # Compute rest_days
    days_diff = (game_date - most_recent_date).days - 1
    rest_days = max(0, days_diff)
    
    # Convert to bucket (0, 1, 2, 3+)
    rest_bucket = min(3, rest_days)  # Clip to 3 for bucket
    
    return int(rest_bucket)

