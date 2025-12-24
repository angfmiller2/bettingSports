"""
Conditional baseline computation with hierarchical backoff.

This module computes baselines at multiple levels of specificity and provides
a lookup function that uses the most specific level with sufficient sample size.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def compute_baseline_tables(team_games_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Compute baseline tables at different levels of specificity.
    
    Builds baselines at four levels:
    - Level A: (team, is_home, rest_bucket, opp_bucket) - most specific
    - Level B: (team, is_home)
    - Level C: (team)
    - Level D: (league, is_home) - league anchor (least specific)
    
    Each baseline table contains:
    - mean: Mean team_win probability
    - std: Standard deviation of team_win
    - n: Sample size (count)
    
    Args:
        team_games_df: DataFrame from build_team_game_rows + add_rest_features + add_opponent_strength_features
            Must have columns: team, is_home, rest_bucket, opp_bucket, strength_diff_bucket, team_win
    
    Returns:
        Dictionary with keys:
        - 'level_a': DataFrame with columns [team, is_home, rest_bucket, opp_bucket, strength_diff_bucket, mean, std, n]
        - 'level_b': DataFrame with columns [team, is_home, mean, std, n]
        - 'level_c': DataFrame with columns [team, mean, std, n]
        - 'level_d': DataFrame with columns [is_home, mean, std, n]
    """
    if team_games_df.empty:
        return {
            "level_a": pd.DataFrame(columns=["team", "is_home", "rest_bucket", "opp_bucket", "strength_diff_bucket", "mean", "std", "n"]),
            "level_b": pd.DataFrame(columns=["team", "is_home", "mean", "std", "n"]),
            "level_c": pd.DataFrame(columns=["team", "mean", "std", "n"]),
            "level_d": pd.DataFrame(columns=["is_home", "mean", "std", "n"]),
        }
    
    df = team_games_df.copy()
    
    # Ensure required columns exist
    required = ["team", "is_home", "team_win"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"team_games_df missing required columns: {missing}")
    
    # Ensure rest_bucket exists (if not, add default value of 3)
    if "rest_bucket" not in df.columns:
        df["rest_bucket"] = 3
    
    # Ensure opp_bucket exists (if not, add default value of "MID")
    if "opp_bucket" not in df.columns:
        df["opp_bucket"] = "MID"
    
    # Ensure strength_diff_bucket exists (if not, add default value of "MID")
    if "strength_diff_bucket" not in df.columns:
        df["strength_diff_bucket"] = "MID"
    
    tables = {}
    
    # Level A: (team, is_home, rest_bucket, opp_bucket, strength_diff_bucket)
    level_a = (
        df.groupby(["team", "is_home", "rest_bucket", "opp_bucket", "strength_diff_bucket"])["team_win"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    level_a.columns = ["team", "is_home", "rest_bucket", "opp_bucket", "strength_diff_bucket", "mean", "std", "n"]
    level_a["std"] = level_a["std"].fillna(0.0)  # Fill NaN std (when n=1) with 0
    tables["level_a"] = level_a
    
    # Level B: (team, is_home)
    level_b = (
        df.groupby(["team", "is_home"])["team_win"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    level_b.columns = ["team", "is_home", "mean", "std", "n"]
    level_b["std"] = level_b["std"].fillna(0.0)
    tables["level_b"] = level_b
    
    # Level C: (team)
    level_c = (
        df.groupby("team")["team_win"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    level_c.columns = ["team", "mean", "std", "n"]
    level_c["std"] = level_c["std"].fillna(0.0)
    tables["level_c"] = level_c
    
    # Level D: (league, is_home) - league-wide anchor
    # Note: "league" is just a placeholder, we group by is_home only
    level_d = (
        df.groupby("is_home")["team_win"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    level_d.columns = ["is_home", "mean", "std", "n"]
    level_d["std"] = level_d["std"].fillna(0.0)
    tables["level_d"] = level_d
    
    return tables


def lookup_baseline(
    team: str,
    is_home: bool,
    rest_bucket: int,
    tables: dict[str, pd.DataFrame],
    min_n: int = 30,
    opp_bucket: str | None = None,
    strength_diff_bucket: str | None = None,
    level_a_min_n: int = 100,
) -> Tuple[float, float, int, str]:
    """
    Lookup baseline using hierarchical backoff.
    
    Tries levels in order A -> B -> C -> D, using the most specific level
    with n >= min_n (or level_a_min_n for Level A). If none meet thresholds, uses Level D.
    
    Args:
        team: Team name
        is_home: True if team is home, False if away
        rest_bucket: Rest bucket (0, 1, 2, or 3)
        tables: Dictionary from compute_baseline_tables
        min_n: Minimum sample size required for levels B/C/D (default: 30)
        opp_bucket: Opponent bucket ("LOW", "MID", "HIGH") for Level A lookup
        strength_diff_bucket: Strength difference bucket ("LOW", "MID", "HIGH") for Level A lookup
        level_a_min_n: Minimum sample size required for Level A (default: 100)
    
    Returns:
        Tuple of (mean, std, n, level_used)
        - mean: Baseline mean probability
        - std: Baseline standard deviation
        - n: Sample size used
        - level_used: "A", "B", "C", or "D"
    """
    # Use level_a_min_n for Level A threshold
    level_a_threshold = level_a_min_n
    
    # Level A: (team, is_home, rest_bucket, opp_bucket, strength_diff_bucket)
    level_a = tables.get("level_a", pd.DataFrame())
    if not level_a.empty and opp_bucket is not None and strength_diff_bucket is not None:
        mask = (
            (level_a["team"] == team)
            & (level_a["is_home"] == is_home)
            & (level_a["rest_bucket"] == rest_bucket)
            & (level_a["opp_bucket"] == opp_bucket)
            & (level_a["strength_diff_bucket"] == strength_diff_bucket)
        )
        matches = level_a[mask]
        if not matches.empty:
            row = matches.iloc[0]
            if row["n"] >= level_a_threshold:
                return float(row["mean"]), float(row["std"]), int(row["n"]), "A"
    
    # Level B: (team, is_home)
    level_b = tables.get("level_b", pd.DataFrame())
    if not level_b.empty:
        mask = (level_b["team"] == team) & (level_b["is_home"] == is_home)
        matches = level_b[mask]
        if not matches.empty:
            row = matches.iloc[0]
            if int(row["n"]) >= min_n:
                return float(row["mean"]), float(row["std"]), int(row["n"]), "B"
    
    # Level C: (team)
    level_c = tables.get("level_c", pd.DataFrame())
    if not level_c.empty:
        mask = level_c["team"] == team
        matches = level_c[mask]
        if not matches.empty:
            row = matches.iloc[0]
            if int(row["n"]) >= min_n:
                return float(row["mean"]), float(row["std"]), int(row["n"]), "C"
    
    # Level D: (league, is_home) - always use if reached
    level_d = tables.get("level_d", pd.DataFrame())
    if not level_d.empty:
        mask = level_d["is_home"] == is_home
        matches = level_d[mask]
        if not matches.empty:
            row = matches.iloc[0]
            return float(row["mean"]), float(row["std"]), int(row["n"]), "D"
    
    # Fallback: return defaults if nothing found (shouldn't happen with proper data)
    return 0.5, 0.0, 0, "D"

