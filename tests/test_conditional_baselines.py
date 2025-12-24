"""
Tests for conditional baseline computation.

Tests rest bucket calculation and baseline lookup hierarchy.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import pytest

from src.features import build_team_game_rows, add_rest_features, get_today_rest_bucket
from src.baselines import compute_baseline_tables, lookup_baseline


def test_rest_bucket_calculation():
    """Test that rest_bucket is calculated correctly from date sequences."""
    # Create synthetic results with known date sequences
    dates = []
    base_date = datetime(2025, 10, 1)
    
    # Team A plays every 2 days (1 rest day)
    for i in range(5):
        dates.append((base_date + timedelta(days=i*2)).strftime("%Y-%m-%d"))
    
    # Team B plays with varying rest: 0, 1, 2, 3+ days
    dates.extend([
        (base_date + timedelta(days=0)).strftime("%Y-%m-%d"),  # Day 0
        (base_date + timedelta(days=1)).strftime("%Y-%m-%d"),  # Day 1 (0 rest)
        (base_date + timedelta(days=3)).strftime("%Y-%m-%d"),  # Day 3 (1 rest)
        (base_date + timedelta(days=6)).strftime("%Y-%m-%d"),  # Day 6 (2 rest)
        (base_date + timedelta(days=10)).strftime("%Y-%m-%d"),  # Day 10 (3+ rest)
    ])
    
    results_data = []
    for i, date in enumerate(dates):
        if i < 5:
            # Team A games
            results_data.append({
                "Date": date,
                "Home Team": "Team A",
                "Away Team": "Team B",
                "Home Goals": 3,
                "Away Goals": 2,
                "NHL Game ID": f"game_{i}",
            })
        else:
            # Team B games (as home team)
            results_data.append({
                "Date": date,
                "Home Team": "Team B",
                "Away Team": "Team C",
                "Home Goals": 2,
                "Away Goals": 1,
                "NHL Game ID": f"game_{i}",
            })
    
    results_df = pd.DataFrame(results_data)
    
    # Build team game rows
    team_games_df = build_team_game_rows(results_df)
    team_games_df = add_rest_features(team_games_df)
    
    # Check Team A: should have 1 rest day between games (except first)
    team_a = team_games_df[team_games_df["team"] == "Team A"].sort_values("date")
    assert len(team_a) == 5
    assert team_a.iloc[0]["rest_days"] == 0  # First game
    assert team_a.iloc[1]["rest_days"] == 1  # 2 days later = 1 rest day
    assert team_a.iloc[2]["rest_days"] == 1
    assert team_a.iloc[3]["rest_days"] == 1
    assert team_a.iloc[4]["rest_days"] == 1
    
    # Check rest_bucket mapping
    assert team_a.iloc[0]["rest_bucket"] == 0
    assert team_a.iloc[1]["rest_bucket"] == 1  # 1 rest day -> bucket 1
    
    # Check Team B: should have varying rest buckets
    # Note: Team B plays as away in games 0-4, then as home in games 5-9
    # Rest calculation is done per team overall (not per is_home)
    team_b = team_games_df[team_games_df["team"] == "Team B"].sort_values("date")
    
    # Team B's overall game sequence (including away games):
    # Day 0: away (game 0), Day 0: home (game 5), Day 1: home (game 6), Day 3: home (game 7), ...
    # So when looking at just home games, they start on day 0 (game 5), then day 1, day 3, etc.
    # But the rest calculation includes all games (away + home) for the team.
    
    # Verify Team B has the expected number of games (5 away + 5 home = 10 total)
    assert len(team_b) == 10
    
    # Check that rest_bucket values are valid (0-3)
    assert all(team_b["rest_bucket"].between(0, 3))


def test_get_today_rest_bucket():
    """Test get_today_rest_bucket function."""
    # Create historical results
    base_date = datetime(2025, 10, 1)
    results_data = [
        {
            "Date": (base_date + timedelta(days=0)).strftime("%Y-%m-%d"),
            "Home Team": "Team A",
            "Away Team": "Team B",
            "Home Goals": 3,
            "Away Goals": 2,
        },
        {
            "Date": (base_date + timedelta(days=2)).strftime("%Y-%m-%d"),
            "Home Team": "Team A",
            "Away Team": "Team C",
            "Home Goals": 2,
            "Away Goals": 1,
        },
    ]
    results_df = pd.DataFrame(results_data)
    
    # Test: Team A on day 5 (3 rest days since last game on day 2)
    today_date = (base_date + timedelta(days=5)).strftime("%Y-%m-%d")
    rest_bucket = get_today_rest_bucket("Team A", today_date, results_df)
    # Day 2 to Day 5: (5-2)-1 = 2 rest days -> bucket 2
    assert rest_bucket == 2
    
    # Test: Team A on day 1 (0 rest days since last game on day 0)
    today_date = (base_date + timedelta(days=1)).strftime("%Y-%m-%d")
    rest_bucket = get_today_rest_bucket("Team A", today_date, results_df)
    # Day 0 to Day 1: (1-0)-1 = 0 rest days -> bucket 0
    assert rest_bucket == 0
    
    # Test: Team with no previous games (should return 3)
    rest_bucket = get_today_rest_bucket("Team Z", today_date, results_df)
    assert rest_bucket == 3


def test_baseline_lookup_hierarchy():
    """Test that lookup_baseline falls back correctly when N < min_n."""
    # Create synthetic data with varying sample sizes
    rows = []
    
    # Level A: Team A, home, rest_bucket 1, n=10 (< min_n=30)
    for i in range(10):
        rows.append({
            "team": "Team A",
            "is_home": True,
            "rest_bucket": 1,
            "team_win": 1 if i < 6 else 0,  # 60% win rate
        })
    
    # Level B: Team A, home, n=50 (>= min_n=30)
    for i in range(50):
        rows.append({
            "team": "Team A",
            "is_home": True,
            "rest_bucket": 0,  # Different bucket, but should use Level B
            "team_win": 1 if i < 30 else 0,  # 60% win rate
        })
    
    # Level C: Team B, n=40 (>= min_n=30)
    # Note: Use is_home=True (different from lookup which is away) so Level B won't match
    for i in range(40):
        rows.append({
            "team": "Team B",
            "is_home": True,  # Home - different from lookup (away) so Level B won't match
            "rest_bucket": 0,
            "team_win": 1 if i < 20 else 0,  # 50% win rate
        })
    
    # Level D: League-wide, away (for Team B away lookup)
    for i in range(100):
        rows.append({
            "team": f"Team {i % 10}",  # Various teams
            "is_home": False,  # Away
            "rest_bucket": 0,
            "team_win": 1 if i < 45 else 0,  # 45% win rate
        })
    
    team_games_df = pd.DataFrame(rows)
    tables = compute_baseline_tables(team_games_df)
    
    # Test 1: Team A, home, rest_bucket 1
    # Should use Level B (because Level A has n=10 < 30)
    mean, std, n, level = lookup_baseline("Team A", True, 1, tables, min_n=30)
    assert level == "B"
    assert n >= 30  # Should use Level B which has n=50
    
    # Test 2: Team B, away, rest_bucket 2
    # Should use Level C (Team B overall) because:
    # - Level A: no match (rest_bucket differs: 0 vs 2)
    # - Level B: no match (is_home differs: True vs False)
    # - Level C: matches (team="Team B") and has n=40 >= 30
    mean, std, n, level = lookup_baseline("Team B", False, 2, tables, min_n=30)
    assert level == "C"
    assert n >= 40  # Should use Level C which has n=40 (all Team B games)


def test_baseline_lookup_uses_most_specific():
    """Test that lookup_baseline uses the most specific level that meets min_n."""
    rows = []
    
    # Level A: Team A, home, rest_bucket 1, n=50 (>= min_n=30) - should use this
    for i in range(50):
        rows.append({
            "team": "Team A",
            "is_home": True,
            "rest_bucket": 1,
            "team_win": 1 if i < 30 else 0,  # 60% win rate
        })
    
    # Level B: Team A, home (all buckets), n=100 - should NOT use if Level A available
    for i in range(50):
        rows.append({
            "team": "Team A",
            "is_home": True,
            "rest_bucket": 0,  # Different bucket
            "team_win": 1 if i < 25 else 0,  # 50% win rate
        })
    
    team_games_df = pd.DataFrame(rows)
    tables = compute_baseline_tables(team_games_df)
    
    # Should use Level A (most specific) because it has n=50 >= 30
    mean, std, n, level = lookup_baseline("Team A", True, 1, tables, min_n=30)
    assert level == "A"
    assert n == 50  # Should use Level A which has n=50
