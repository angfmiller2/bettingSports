"""Tests for Stage 3 model edge detection."""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.stage3_model import (
    compute_baselines_moneyline,
    compute_baselines_total,
    process_today_edges,
)


@pytest.fixture
def temp_dir(tmp_path):
    """Create temporary directory for test outputs."""
    return tmp_path


@pytest.fixture
def historical_results_csv(temp_dir):
    """Create a minimal historical results CSV with moneyline and total data."""
    # Add more rows to get baseline_n >= 5 for at least one team
    data = {
        "Date": ["2025-12-20", "2025-12-21", "2025-12-22", "2025-12-23", "2025-12-24", "2025-12-25"],
        "Home Team": ["Team A", "Team B", "Team A", "Team A", "Team A", "Team A"],
        "Away Team": ["Team B", "Team C", "Team C", "Team B", "Team C", "Team B"],
        "Moneyline Home": [2.0, 1.5, 2.2, 2.1, 1.9, 2.0],  # Team A Home: 5 samples
        "Moneyline Away": [1.8, 2.5, 1.7, 1.9, 2.1, 1.8],
        "Total Line": [5.5, 6.0, 5.5, 5.5, 5.5, 5.5],
        "Total Over": [1.9, 2.0, 1.95, 1.9, 1.95, 1.9],  # Total 5.5 Over: 5 samples
        "Total Under": [1.9, 2.0, 1.95, 1.9, 1.95, 1.9],
    }
    df = pd.DataFrame(data)
    csv_path = temp_dir / "historical_results.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def today_stage2_csv(temp_dir):
    """Create a minimal today's stage2 CSV with 2 rows (moneyline and total)."""
    data = {
        "Date": ["2025-12-23", "2025-12-23"],
        "Home Team": ["Team A", "Team B"],
        "Away Team": ["Team B", "Team C"],
        "Moneyline Home": [2.1, None],  # First row has moneyline, second doesn't
        "Moneyline Away": [1.9, None],
        "Total Line": [None, 6.0],
        "Total Over": [None, 1.85],  # Second row has total
        "Total Under": [None, 1.95],
    }
    df = pd.DataFrame(data)
    csv_path = temp_dir / "today_stage2.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def test_compute_baselines_moneyline(historical_results_csv):
    """Test that moneyline baselines are computed correctly."""
    hist_df = pd.read_csv(historical_results_csv)
    baselines = compute_baselines_moneyline(hist_df)
    
    # Team A Home should have 5 historical values (updated test data)
    team_a_home = baselines[
        (baselines["team"] == "Team A") & (baselines["side"] == "Home")
    ]
    assert not team_a_home.empty, "Team A Home baseline should exist"
    assert team_a_home.iloc[0]["baseline_n"] == 5, "Team A Home should have 5 samples"
    
    # Should have a valid baseline mean
    assert pd.notna(team_a_home.iloc[0]["baseline_mean"]), "Baseline mean should be computed"


def test_compute_baselines_total(historical_results_csv):
    """Test that total baselines are computed correctly."""
    hist_df = pd.read_csv(historical_results_csv)
    baselines = compute_baselines_total(hist_df)
    
    # Total Line 5.5 Over should have 5 historical values (updated test data)
    total_55_over = baselines[
        (baselines["side"] == "Over") & (baselines["line"] == 5.5)
    ]
    assert not total_55_over.empty, "Total 5.5 Over baseline should exist"
    assert total_55_over.iloc[0]["baseline_n"] == 5, "Total 5.5 Over should have 5 samples"
    
    # Should have a valid baseline mean
    assert pd.notna(total_55_over.iloc[0]["baseline_mean"]), "Baseline mean should be computed"


def test_edge_calculation(historical_results_csv, today_stage2_csv):
    """Test that edge calculations are correct."""
    hist_df = pd.read_csv(historical_results_csv)
    today_df = pd.read_csv(today_stage2_csv)
    
    ml_baselines = compute_baselines_moneyline(hist_df)
    total_baselines = compute_baselines_total(hist_df)
    
    # Empty spread baselines since we don't have spread data
    spread_baselines = pd.DataFrame(
        columns=["team", "side", "line", "baseline_mean", "baseline_std", "baseline_n"]
    )
    
    edges_df = process_today_edges(today_df, ml_baselines, spread_baselines, total_baselines, 0.03)
    
    # Should have at least one row for moneyline (Team A Home)
    assert len(edges_df) >= 1, "Should compute at least one edge"
    
    # Find Team A Home moneyline edge
    team_a_home_edge = edges_df[
        (edges_df["Game"].str.contains("Team A", na=False))
        & (edges_df["Market"] == "Moneyline")
        & (edges_df["Side"] == "Home")
    ]
    
    if not team_a_home_edge.empty:
        row = team_a_home_edge.iloc[0]
        # With baseline_n = 5 (>= 5), should compute edge normally (not INSUFFICIENT_HISTORY)
        assert row["Baseline N"] == 5, "Baseline N should be 5"
        assert row["Flag"] != "INSUFFICIENT_HISTORY", "Should not flag insufficient history when n >= 5"
        # Edge should be computed (not blank)
        from src.odds import decimal_to_implied_prob
        today_prob = decimal_to_implied_prob(2.1)
        baseline_mean = row["Baseline Mean Prob"]
        if pd.notna(baseline_mean) and baseline_mean != "":
            expected_edge = today_prob - float(baseline_mean)
            # Allow some tolerance for rounding
            assert abs(float(row["Edge"]) - expected_edge) < 0.0002, "Edge calculation should be correct"


def test_output_file_creation(historical_results_csv, today_stage2_csv, temp_dir):
    """Test that output CSV can be created and written with expected columns."""
    from src.stage3_model import main
    import sys
    from io import StringIO
    from contextlib import redirect_stdout, redirect_stderr
    
    # Save original sys.argv
    original_argv = sys.argv.copy()
    original_cwd = Path.cwd()
    
    try:
        # Change to temp_dir and create outputs subdirectory
        outputs_dir = temp_dir / "outputs"
        outputs_dir.mkdir(exist_ok=True)
        
        # Temporarily change directory
        import os
        os.chdir(temp_dir)
        
        # Set up sys.argv for the main function
        sys.argv = [
            "stage3_model",
            "--results_csv",
            str(historical_results_csv),
            "--today_stage2_csv",
            str(today_stage2_csv),
            "--edge_threshold",
            "0.03",
        ]
        
        # Run main function
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            main()
        
        # Check that output file exists
        output_file = outputs_dir / "stage3_edges.csv"
        assert output_file.exists(), "Output file should be created"
        
        # Check columns
        df = pd.read_csv(output_file)
        expected_columns = [
            "Date",
            "NHL Game ID",
            "Game",
            "Market",
            "Side",
            "Line",
            "Today Odds",
            "Today Implied Prob",
            "Baseline Mean Prob",
            "Baseline Std",
            "Baseline N",
            "Edge",
            "Flag",
            "Sort Key",
        ]
        assert all(col in df.columns for col in expected_columns), (
            f"Missing columns. Expected: {expected_columns}, Got: {list(df.columns)}"
        )
        
    finally:
        # Restore original state
        os.chdir(original_cwd)
        sys.argv = original_argv


def test_output_file_columns_direct(historical_results_csv, today_stage2_csv):
    """Test output columns by calling the functions directly."""
    hist_df = pd.read_csv(historical_results_csv)
    today_df = pd.read_csv(today_stage2_csv)
    
    ml_baselines = compute_baselines_moneyline(hist_df)
    total_baselines = compute_baselines_total(hist_df)
    spread_baselines = pd.DataFrame(
        columns=["team", "side", "line", "baseline_mean", "baseline_std", "baseline_n"]
    )
    
    edges_df = process_today_edges(today_df, ml_baselines, spread_baselines, total_baselines, 0.03)
    
    expected_columns = [
        "Date",
        "NHL Game ID",
        "Game",
        "Market",
        "Side",
        "Line",
        "Today Odds",
        "Today Implied Prob",
        "Baseline Mean Prob",
        "Baseline Std",
        "Baseline N",
        "Edge",
        "Flag",
        "Sort Key",
    ]
    
    assert all(col in edges_df.columns for col in expected_columns), (
        f"Missing columns. Expected: {expected_columns}, Got: {list(edges_df.columns)}"
    )

