"""Backfill historical NHL odds from The Odds API historical endpoint."""

from __future__ import annotations

from pathlib import Path
from dotenv import load_dotenv

# Load environment variables at the very top
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

import argparse
import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from src.nhl_api import get_games_for_date

# Read environment variables with default for base URL
ODDS_API_BASE = os.getenv("ODDS_API_BASE", "https://api.the-odds-api.com")
ODDS_API_KEY = os.getenv("ODDS_API_KEY")

# Validate that API key is set (base URL has a default)
if not ODDS_API_KEY:
    raise ValueError("ODDS_API_KEY must be set in .env file. Copy .env.example to .env and add your API key.")

# Validate API key length
if len(ODDS_API_KEY) < 30:
    raise ValueError(
        "ODDS_API_KEY looks too short to be a valid The Odds API v4 key. "
        "Re-copy the full key from the dashboard (do not use subscription/account IDs)."
    )

SPORT_KEY = "icehockey_nhl"


def require_dict(x, name: str) -> dict:
    """Require that x is a dict, raise ValueError if not."""
    if not isinstance(x, dict):
        raise ValueError(f"{name} must be a dict, got {type(x).__name__}: {x}")
    return x


def require_list(x, name: str) -> list:
    """Require that x is a list, raise ValueError if not."""
    if not isinstance(x, list):
        raise ValueError(f"{name} must be a list, got {type(x).__name__}: {x}")
    return x


def daterange(start: str, end: str):
    """Generate date range from start to end (inclusive)."""
    s = datetime.strptime(start, "%Y-%m-%d").date()
    e = datetime.strptime(end, "%Y-%m-%d").date()
    d = s
    while d <= e:
        yield d.strftime("%Y-%m-%d")
        d += timedelta(days=1)


def normalize_team_name(name: str) -> str:
    """
    Normalize team name for matching.
    
    Steps:
    - lowercase, strip
    - remove punctuation
    - replace accented chars with ascii
    - collapse whitespace
    - apply mapping for common NHL naming variants
    """
    if not name:
        return ""
    
    # Lowercase and strip
    normalized = name.lower().strip()
    
    # Remove punctuation (keep spaces and alphanumeric)
    import string
    normalized = ''.join(c if c.isalnum() or c.isspace() else ' ' for c in normalized)
    
    # Collapse whitespace
    normalized = ' '.join(normalized.split())
    
    # Apply common NHL naming variant mappings
    variant_map = {
        "st louis": "st. louis",
        "ny rangers": "new york rangers",
        "ny islanders": "new york islanders",
        "nj devils": "new jersey devils",
        # Add more variants as needed
    }
    
    for variant, canonical in variant_map.items():
        if normalized == variant:
            normalized = canonical
    
    return normalized


def compute_snapshot_timestamp(game_data: dict, snapshot_mode: str, daily_hour: int = 16) -> str | None:
    """
    Compute target snapshot timestamp for a game.
    
    Args:
        game_data: Game data from NHL schedule API
        snapshot_mode: 'closing' or 'daily'
        daily_hour: Hour for daily mode (default 16 = 4 PM)
    
    Returns:
        ISO8601 timestamp string (Z format) or None if cannot compute
    """
    if snapshot_mode == "closing":
        # Closing mode: commence_time - 5 minutes
        # The NHL schedule API uses 'startTimeUTC' field
        commence_time_str = game_data.get("startTimeUTC")
        if not commence_time_str:
            return None
        
        try:
            # Parse ISO8601 timestamp (may or may not have Z suffix)
            if commence_time_str.endswith("Z"):
                commence_time = datetime.fromisoformat(commence_time_str.replace("Z", "+00:00"))
            elif "+" in commence_time_str or commence_time_str.count("-") > 2:
                # Has timezone offset
                commence_time = datetime.fromisoformat(commence_time_str)
            else:
                # Assume UTC if no timezone
                commence_time = datetime.fromisoformat(commence_time_str + "+00:00")
            
            snapshot_time = commence_time - timedelta(minutes=5)
            # Ensure UTC timezone
            if snapshot_time.tzinfo is None:
                snapshot_time = snapshot_time.replace(tzinfo=timezone.utc)
            # Convert to UTC if needed
            snapshot_time_utc = snapshot_time.astimezone(timezone.utc)
            return snapshot_time_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        except (ValueError, AttributeError, TypeError) as e:
            print(f"  WARNING: Could not parse startTimeUTC '{commence_time_str}': {e}")
            return None
    
    elif snapshot_mode == "daily":
        # Daily mode: specified hour (default 16:00) on game date in UTC
        # Try to get date from startTimeUTC first
        commence_time_str = game_data.get("startTimeUTC")
        if commence_time_str:
            date_str = commence_time_str[:10]  # Extract date portion
        else:
            # Fallback: use game date if available
            date_str = game_data.get("gameDate", "")[:10]
            if not date_str:
                return None
        
        try:
            game_date = datetime.strptime(date_str, "%Y-%m-%d")
            # Use UTC timezone for daily snapshot
            snapshot_time = game_date.replace(hour=daily_hour, minute=0, second=0, tzinfo=timezone.utc)
            return snapshot_time.strftime("%Y-%m-%dT%H:%M:%SZ")
        except (ValueError, AttributeError, TypeError):
            return None
    
    else:
        raise ValueError(f"Unknown snapshot_mode: {snapshot_mode}")


def fetch_historical_odds(
    sport: str,
    regions: str,
    markets: str,
    date: str,
    api_key: str,
    api_base: str,
    debug: bool = False,
) -> list[dict]:
    """
    Fetch historical odds for a specific date.
    
    Args:
        sport: Sport key (e.g., 'icehockey_nhl')
        regions: Comma-separated regions (e.g., 'us')
        markets: Comma-separated markets (e.g., 'h2h,spreads,totals')
        date: ISO8601 timestamp (Z format)
        api_key: The Odds API key
        api_base: Base URL for The Odds API
    
    Returns:
        List of game objects with odds data
    """
    # Construct URL with /v4 prefix (api_base should not include /v4)
    url = f"{api_base.rstrip('/')}/v4/historical/sports/{sport}/odds"
    params = {
        "apiKey": api_key,
        "regions": regions,
        "markets": markets,
        "date": date,
        "oddsFormat": "decimal",
        "dateFormat": "iso",
    }
    
    # Create a redacted URL for error messages (hide apiKey parameter)
    def redact_url(url_str: str, params_dict: dict) -> str:
        """Redact apiKey from URL for error messages."""
        # Replace apiKey in params if present
        redacted_params = params_dict.copy()
        if "apiKey" in redacted_params:
            redacted_params["apiKey"] = "***"
        # Build query string with redacted key
        redacted_query = urlencode(redacted_params)
        return f"{url_str}?{redacted_query}"
    
    try:
        r = requests.get(url, params=params, timeout=30)
        
        # Check for 404 - endpoint mismatch, abort immediately
        if r.status_code == 404:
            redacted_url_str = redact_url(url, params)
            print(f"ERROR: HTTP 404 - Endpoint not found: {redacted_url_str}")
            print("This may indicate an API endpoint path mismatch. Check ODDS_API_BASE configuration.")
            raise SystemExit(2)
        
        # Check for authentication errors - abort immediately
        if r.status_code == 401 or r.status_code == 403:
            error_msg = r.text.lower()
            if "invalid" in error_msg and "api" in error_msg and "key" in error_msg:
                print(f"ERROR: Invalid ODDS_API_KEY. Please check your API key in .env file.")
                raise SystemExit(2)
            else:
                print(f"ERROR: Authentication failed (HTTP {r.status_code}). Check your ODDS_API_KEY in .env file.")
                raise SystemExit(2)
        
        # Check response body for invalid key messages (before parsing JSON)
        try:
            response_text = r.text.lower()
            if "invalid" in response_text and "api" in response_text and "key" in response_text:
                print(f"ERROR: Invalid ODDS_API_KEY detected in API response. Check your .env file.")
                raise SystemExit(2)
        except Exception:
            pass  # If we can't check response text, continue
        
        r.raise_for_status()
        
        # Check rate limit headers
        remaining = r.headers.get("x-requests-remaining")
        used = r.headers.get("x-requests-used")
        if remaining:
            print(f"  API quota: {remaining} remaining (used: {used})")
        
        # Parse JSON response
        response_data = r.json()
        
        # Enforce structure: response should be a dict with "data" key containing events list
        if debug:
            print(f"  DEBUG: Response type: {type(response_data).__name__}")
            if isinstance(response_data, dict):
                print(f"  DEBUG: Top-level keys: {list(response_data.keys())}")
        
        if not isinstance(response_data, dict):
            # Some APIs return a list directly - handle that case
            if isinstance(response_data, list):
                events = response_data
            else:
                raise ValueError(f"Expected dict or list, got {type(response_data).__name__}")
        else:
            # Standard case: dict with "data" key
            data = response_data.get("data")
            if data is None:
                events = []
            elif isinstance(data, list):
                events = data
            else:
                # If "data" exists but isn't a list, wrap it
                events = [data] if data is not None else []
        
        # Validate events is a list
        events = require_list(events, "events")
        
        if debug:
            print(f"  DEBUG: Number of events: {len(events)}")
            if events and isinstance(events[0], dict):
                print(f"  DEBUG: First event keys: {list(events[0].keys())[:10]}")
        
        return events
    except SystemExit:
        raise  # Re-raise SystemExit as-is
    except requests.exceptions.HTTPError as e:
        # This shouldn't be reached for 401/403/404 (handled above), but handle other HTTP errors
        if r.status_code == 429:
            raise RuntimeError("API rate limit exceeded. Please try again later.")
        else:
            redacted_url_str = redact_url(url, params)
            raise RuntimeError(f"Failed to fetch historical odds: HTTP {r.status_code} - {redacted_url_str}")
    except requests.exceptions.RequestException as e:
        # Redact apiKey from any URL in the error message
        error_str = str(e)
        if "apiKey" in error_str:
            # Try to redact apiKey value from error string
            error_str = re.sub(r'apiKey=[^&\s]+', 'apiKey=***', error_str)
        raise RuntimeError(f"Failed to fetch historical odds: {error_str}")




def extract_odds_from_event(
    event: dict | any,
    home_team_name: str,
    away_team_name: str,
    snapshot_timestamp: str,
    bookmaker_strategy: str = "fanduel",
    debug: bool = False,
    swap_teams: bool = False,
) -> dict | None:
    """
    Extract odds from an odds API event object.
    
    Args:
        event: Event object from odds API response (must be a dict)
        home_team_name: Home team name from NHL schedule
        away_team_name: Away team name from NHL schedule
        snapshot_timestamp: Snapshot timestamp used for this query
        bookmaker_strategy: 'fanduel' to use FanDuel, 'best' for best odds, 'average' for average
        debug: If True, print debug information
    
    Returns:
        Dictionary with extracted odds data or None if no matching bookmaker found
    """
    # Require event to be a dict
    event = require_dict(event, "event")
    
    # Get event team names for matching outcomes
    event_home_team = event.get("home_team", "")
    event_away_team = event.get("away_team", "")
    
    # If teams are swapped, we need to swap how we interpret outcomes
    # The event still has home_team and away_team, but they correspond to
    # schedule's away and home respectively
    
    # Get bookmakers - must be a list
    bookmakers_raw = event.get("bookmakers", [])
    bookmakers = require_list(bookmakers_raw, "bookmakers")
    
    if debug and bookmakers:
        first_bm = bookmakers[0]
        if isinstance(first_bm, dict):
            print(f"  DEBUG: First bookmaker keys: {list(first_bm.keys())[:10]}")
    
    # Filter bookmakers to only dicts
    bookmakers = [b for b in bookmakers if isinstance(b, dict)]
    
    if not bookmakers:
        if debug:
            print(f"  DEBUG: No valid bookmaker dicts found in event")
        return None
    
    # Determine which bookmaker to use based on strategy
    selected_bookmaker = None
    
    if bookmaker_strategy == "fanduel":
        # Robustly find FanDuel bookmaker
        selected_bookmaker = next(
            (b for b in bookmakers if isinstance(b, dict) and b.get("key") == "fanduel"),
            None
        )
        if not selected_bookmaker:
            if debug:
                available_keys = [b.get("key") for b in bookmakers[:5] if isinstance(b, dict)]
                print(f"  DEBUG: FanDuel not found, available bookmakers: {available_keys}")
                print(f"  DEBUG: Falling back to first bookmaker with required markets")
            # Fall back to first bookmaker that has the required markets
            for bm in bookmakers:
                if isinstance(bm, dict):
                    bm_markets = bm.get("markets", [])
                    if isinstance(bm_markets, list) and len(bm_markets) > 0:
                        selected_bookmaker = bm
                        break
            # If still no bookmaker, use first one
            if not selected_bookmaker:
                selected_bookmaker = bookmakers[0] if bookmakers else None
    elif bookmaker_strategy == "best":
        # For best odds, we'd need to compare prices across bookmakers
        # For now, just use the first one
        selected_bookmaker = bookmakers[0] if bookmakers else None
    elif bookmaker_strategy == "average":
        # For average, we'd need to aggregate across bookmakers
        # For now, just use the first one
        selected_bookmaker = bookmakers[0] if bookmakers else None
    else:
        selected_bookmaker = bookmakers[0] if bookmakers else None
    
    if not selected_bookmaker or not isinstance(selected_bookmaker, dict):
        if debug:
            print(f"  DEBUG: No valid bookmaker selected")
        return None
    
    # Extract markets - must be a list
    markets_raw = selected_bookmaker.get("markets", [])
    markets = require_list(markets_raw, "markets")
    
    # Filter markets to only dicts
    markets = [m for m in markets if isinstance(m, dict)]
    
    if debug:
        print(f"  DEBUG: Number of markets: {len(markets)}")
        if markets:
            print(f"  DEBUG: Market keys: {[m.get('key') for m in markets[:5] if isinstance(m, dict)]}")
    
    moneyline_home = None
    moneyline_away = None
    spread_line = None
    spread_home = None
    spread_away = None
    total_line = None
    total_over = None
    total_under = None
    
    # Use event team names for matching outcomes in market data
    # Note: If swap_teams=True, event.home_team corresponds to schedule.away_team
    
    for market in markets:
        if not isinstance(market, dict):
            continue
        
        market_key = market.get("key")
        
        # Get outcomes - must be a list
        outcomes_raw = market.get("outcomes", [])
        outcomes = require_list(outcomes_raw, "outcomes")
        
        # Filter outcomes to only dicts
        outcomes = [o for o in outcomes if isinstance(o, dict)]
        
        if market_key == "h2h":  # Moneyline
            for outcome in outcomes:
                if not isinstance(outcome, dict):
                    continue
                outcome_name = outcome.get("name", "")
                price = outcome.get("price")
                # Match by team name (handle swapped teams)
                if outcome_name == event_home_team:
                    if swap_teams:
                        moneyline_away = price  # event home -> schedule away
                    else:
                        moneyline_home = price  # event home -> schedule home
                elif outcome_name == event_away_team:
                    if swap_teams:
                        moneyline_home = price  # event away -> schedule home
                    else:
                        moneyline_away = price  # event away -> schedule away
        
        elif market_key == "spreads":
            for outcome in outcomes:
                if not isinstance(outcome, dict):
                    continue
                point = outcome.get("point")
                price = outcome.get("price")
                outcome_name = outcome.get("name", "")
                
                # Match by team name (handle swapped teams)
                if outcome_name == event_home_team:
                    if swap_teams:
                        spread_away = price  # event home -> schedule away
                    else:
                        spread_home = price  # event home -> schedule home
                        # Set spread_line from schedule home team (first non-null point)
                        if point is not None and spread_line is None:
                            spread_line = point
                elif outcome_name == event_away_team:
                    if swap_teams:
                        spread_home = price  # event away -> schedule home
                        # Set spread_line from schedule home team (first non-null point)
                        if point is not None and spread_line is None:
                            spread_line = point
                    else:
                        spread_away = price  # event away -> schedule away
        
        elif market_key == "totals":
            for outcome in outcomes:
                if not isinstance(outcome, dict):
                    continue
                point = outcome.get("point")
                price = outcome.get("price")
                outcome_name = outcome.get("name", "")
                
                # Set total_line once (first non-null point) and do not overwrite
                if total_line is None and point is not None:
                    total_line = point
                
                if outcome_name == "Over":
                    total_over = price
                elif outcome_name == "Under":
                    total_under = price
    
    # Return odds data (use schedule team names for consistency)
    return {
        "Date": snapshot_timestamp[:10],  # Extract date portion
        "NHL Game ID": None,  # Will be filled from schedule if available
        "Home Team": home_team_name,
        "Away Team": away_team_name,
        "Moneyline Home": float(moneyline_home) if moneyline_home is not None else None,
        "Moneyline Away": float(moneyline_away) if moneyline_away is not None else None,
        "Spread Line": spread_line,
        "Spread Home": float(spread_home) if spread_home is not None else None,
        "Spread Away": float(spread_away) if spread_away is not None else None,
        "Total Line": total_line,
        "Total Over": float(total_over) if total_over is not None else None,
        "Total Under": float(total_under) if total_under is not None else None,
        "Snapshot Timestamp": snapshot_timestamp,
        "Bookmaker": selected_bookmaker.get("key", ""),
        "Event ID": event.get("id", ""),
    }


def compute_snapshot_timestamp_for_date(
    game_infos: list[dict],
    date_str: str,
    snapshot_mode: str,
    snapshot_strategy: str,
    daily_hour: int = 16,
) -> tuple[list[tuple[str, list[dict]]], dict]:
    """
    Compute snapshot timestamp(s) for a date based on game commence times.
    
    Args:
        game_infos: List of game info dicts with commence_time
        date_str: Date being processed (YYYY-MM-DD)
        snapshot_mode: 'closing' or 'daily'
        snapshot_strategy: 'single' (one snapshot per date) or 'bucketed' (grouped by hour)
        daily_hour: Hour for daily mode (default 16)
    
    Returns:
        Tuple of:
        - List of (snapshot_timestamp, list of game_infos for that snapshot) tuples
        - Dict with logging info: min_commence, max_commence, snapshot_ts(s)
    """
    target_date = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    
    # Parse commence times
    commence_times = []
    for game_info in game_infos:
        commence_time_str = game_info.get("commence_time")
        if commence_time_str:
            try:
                if commence_time_str.endswith("Z"):
                    commence_dt = datetime.fromisoformat(commence_time_str.replace("Z", "+00:00"))
                elif "+" in commence_time_str or commence_time_str.count("-") > 2:
                    commence_dt = datetime.fromisoformat(commence_time_str)
                else:
                    commence_dt = datetime.fromisoformat(commence_time_str + "+00:00")
                commence_times.append((commence_dt, game_info))
            except (ValueError, AttributeError):
                continue
    
    snapshots = []
    log_info = {
        "min_commence": None,
        "max_commence": None,
        "snapshot_timestamps": [],
    }
    
    if snapshot_mode == "daily":
        # Daily mode: fixed hour on the date
        snapshot_time = target_date.replace(hour=daily_hour, minute=0, second=0)
        snapshot_timestamp = snapshot_time.strftime("%Y-%m-%dT%H:%M:%SZ")
        
        # Guardrail: ensure snapshot is within 24 hours of target date
        time_diff = abs((snapshot_time - target_date).total_seconds() / 3600)
        if time_diff > 24:
            raise ValueError(
                f"Snapshot timestamp {snapshot_timestamp} is {time_diff:.1f} hours from target date {date_str}. "
                f"This suggests an error in date calculation."
            )
        
        snapshots = [(snapshot_timestamp, game_infos)]
        log_info["snapshot_timestamps"] = [snapshot_timestamp]
        
    elif snapshot_mode == "closing":
        if not commence_times:
            # No commence times available - use fallback
            snapshot_time = target_date.replace(hour=23, minute=0, second=0)
            snapshot_timestamp = snapshot_time.strftime("%Y-%m-%dT%H:%M:%SZ")
            snapshots = [(snapshot_timestamp, game_infos)]
            log_info["snapshot_timestamps"] = [snapshot_timestamp]
        else:
            # Extract just the datetime objects for statistics
            commence_dts = [dt for dt, _ in commence_times]
            log_info["min_commence"] = min(commence_dts)
            log_info["max_commence"] = max(commence_dts)
            
            if snapshot_strategy == "single":
                # Use median commence_time - 5 minutes
                sorted_dts = sorted(commence_dts)
                median_idx = len(sorted_dts) // 2
                median_commence = sorted_dts[median_idx]
                snapshot_time = median_commence - timedelta(minutes=5)
                snapshot_timestamp = snapshot_time.strftime("%Y-%m-%dT%H:%M:%SZ")
                
                # Guardrail: ensure snapshot date matches target date (within 24 hours)
                snapshot_date = snapshot_time.date()
                target_date_only = target_date.date()
                days_diff = abs((snapshot_date - target_date_only).days)
                if days_diff > 1:  # Allow 1 day difference for late games (e.g., Oct 1 games ending Oct 2)
                    raise ValueError(
                        f"Snapshot timestamp {snapshot_timestamp} (date: {snapshot_date}) is {days_diff} days from "
                        f"target date {date_str}. Median commence_time: {median_commence.strftime('%Y-%m-%dT%H:%M:%SZ')}. "
                        f"This suggests incorrect commence_time data or date mismatch."
                    )
                
                snapshots = [(snapshot_timestamp, game_infos)]
                log_info["snapshot_timestamps"] = [snapshot_timestamp]
                
            elif snapshot_strategy == "bucketed":
                # Group games by commence_time hour (UTC)
                buckets = {}
                for commence_dt, game_info in commence_times:
                    hour_key = commence_dt.replace(minute=0, second=0, microsecond=0)
                    if hour_key not in buckets:
                        buckets[hour_key] = []
                    buckets[hour_key].append(game_info)
                
                # Create snapshot for each bucket (commence_time - 5 minutes)
                for hour_key, bucket_games in sorted(buckets.items()):
                    # Use median commence_time for this bucket - 5 minutes
                    bucket_commence_times = sorted([
                        dt for dt, gi in commence_times 
                        if gi in bucket_games
                    ])
                    median_idx = len(bucket_commence_times) // 2
                    bucket_median = bucket_commence_times[median_idx]
                    snapshot_time = bucket_median - timedelta(minutes=5)
                    snapshot_timestamp = snapshot_time.strftime("%Y-%m-%dT%H:%M:%SZ")
                    
                    # Guardrail: ensure snapshot date matches target date
                    snapshot_date = snapshot_time.date()
                    target_date_only = target_date.date()
                    days_diff = abs((snapshot_date - target_date_only).days)
                    if days_diff > 1:
                        raise ValueError(
                            f"Bucket snapshot timestamp {snapshot_timestamp} (date: {snapshot_date}) is {days_diff} days "
                            f"from target date {date_str}. Bucket commence_time: {bucket_median.strftime('%Y-%m-%dT%H:%M:%SZ')}. "
                            f"This suggests incorrect commence_time data."
                        )
                    
                    snapshots.append((snapshot_timestamp, bucket_games))
                    log_info["snapshot_timestamps"].append(snapshot_timestamp)
            else:
                raise ValueError(f"Unknown snapshot_strategy: {snapshot_strategy}")
    else:
        raise ValueError(f"Unknown snapshot_mode: {snapshot_mode}")
    
    return snapshots, log_info


def get_sport_key_for_date(date_str: str, base_sport: str, auto_season_key: bool) -> str:
    """
    Determine the sport key to use for a given date.
    
    Args:
        date_str: Date in YYYY-MM-DD format
        base_sport: Base sport key (e.g., 'icehockey_nhl')
        auto_season_key: If True, automatically switch between preseason and regular season
    
    Returns:
        Sport key to use for this date
    """
    if auto_season_key and base_sport == "icehockey_nhl":
        # 2025-26 NHL regular season starts Oct 7, 2025
        regular_season_start = datetime(2025, 10, 7).date()
        try:
            date_obj = datetime.strptime(date_str, "%Y-%m-%d").date()
            if date_obj < regular_season_start:
                return "icehockey_nhl_preseason"
            else:
                return "icehockey_nhl"
        except ValueError:
            # Invalid date format, use base sport
            return base_sport
    else:
        return base_sport


def backfill_odds_history(
    sport: str,
    regions: str,
    markets: str,
    start_date: str,
    end_date: str,
    snapshot_mode: str,
    out_csv: str,
    bookmaker_strategy: str = "fanduel",
    daily_hour: int = 16,
    sleep_seconds: float = 1.0,
    verbose: bool = False,
    debug: bool = False,
    snapshot_strategy: str = "single",
    auto_season_key: bool = False,
):
    """
    Backfill historical odds for a date range.
    
    Args:
        sport: Sport key
        regions: Comma-separated regions
        markets: Comma-separated markets
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        snapshot_mode: 'closing' or 'daily'
        out_csv: Output CSV path
        bookmaker_strategy: 'fanduel', 'best', or 'average'
        daily_hour: Hour for daily mode
        sleep_seconds: Sleep between API requests
        verbose: If True, print additional debug information
        debug: If True, print detailed JSON structure information
        snapshot_strategy: 'single' (one snapshot per date) or 'bucketed' (grouped by hour)
        auto_season_key: If True, automatically switch between preseason and regular season keys
    """
    # Use environment variables validated at module load
    api_base = ODDS_API_BASE.rstrip("/")
    api_key = ODDS_API_KEY
    
    # Print key length in verbose mode (not the actual key)
    if verbose:
        print(f"ODDS_API_KEY length: {len(api_key)} characters")
    
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Load existing data if present
    existing_df = pd.DataFrame()
    if out_path.exists() and out_path.stat().st_size > 0:
        try:
            existing_df = pd.read_csv(out_path)
        except Exception:
            pass
    
    all_rows = []
    games_processed = 0
    games_matched = 0
    games_no_odds = 0
    
    print(f"Backfilling odds history from {start_date} to {end_date}")
    print(f"Snapshot mode: {snapshot_mode}")
    print(f"Snapshot strategy: {snapshot_strategy}")
    print(f"Bookmaker strategy: {bookmaker_strategy}")
    
    for date_str in daterange(start_date, end_date):
        print(f"\nProcessing {date_str}...")
        
        # Determine sport key for this date
        sport_key = get_sport_key_for_date(date_str, sport, auto_season_key)
        print(f"  Sport key: {sport_key}")
        
        # Warn if using icehockey_nhl before regular season starts
        if sport == "icehockey_nhl" and not auto_season_key:
            try:
                date_obj = datetime.strptime(date_str, "%Y-%m-%d").date()
                regular_season_start = datetime(2025, 10, 7).date()
                if date_obj < regular_season_start:
                    print(f"  WARNING: Date {date_str} is before 2025-26 NHL regular season start (Oct 7, 2025).")
                    print(f"  Consider using --auto_season_key to automatically switch to icehockey_nhl_preseason.")
            except ValueError:
                pass  # Invalid date format, skip warning
        
        # Get games for this date
        try:
            games_list = get_games_for_date(date_str)
        except Exception as e:
            print(f"  ERROR: Failed to fetch games: {e}")
            if debug:
                import traceback
                traceback.print_exc()
            continue
        
        if not games_list:
            print(f"  No games found for {date_str}")
            continue
        
        print(f"  Found {len(games_list)} games")
        
        # Debug: Print first 3 games
        if debug and games_list:
            print(f"  First {min(3, len(games_list))} games:")
            for i, game in enumerate(games_list[:3]):
                print(f"    {i+1}. Game ID: {game['nhl_game_id']}, "
                      f"{game['away_team']} @ {game['home_team']}, "
                      f"commence: {game['commence_time_utc']}")
        
        # Convert to game_infos format (matching existing code structure)
        game_infos = []
        for game in games_list:
            game_infos.append({
                "home_team": game["home_team"],
                "away_team": game["away_team"],
                "nhl_game_id": game["nhl_game_id"],
                "commence_time": game["commence_time_utc"],
            })
        
        # Initialize matched/unmatched tracking for this date
        matched_count = 0
        unmatched_games = []
        
        # Compute snapshot timestamp(s) for this date
        try:
            snapshots_with_games, log_info = compute_snapshot_timestamp_for_date(
                game_infos,
                date_str,
                snapshot_mode,
                snapshot_strategy,
                daily_hour,
            )
        except ValueError as e:
            print(f"  ERROR: {e}")
            games_no_odds += len(game_infos)
            continue
        
        # Log snapshot information
        if log_info["min_commence"] and log_info["max_commence"]:
            print(f"  Commence times: {log_info['min_commence'].strftime('%Y-%m-%dT%H:%M:%SZ')} to "
                  f"{log_info['max_commence'].strftime('%Y-%m-%dT%H:%M:%SZ')}")
        print(f"  Snapshot timestamp(s): {', '.join(log_info['snapshot_timestamps'])}")
        
        # Compute target window from schedule games
        if not game_infos:
            print(f"  No game infos available, skipping")
            continue
        
        commence_times_utc = []
        for game_info in game_infos:
            commence_str = game_info.get("commence_time")
            if commence_str:
                try:
                    if commence_str.endswith("Z"):
                        commence_dt = datetime.fromisoformat(commence_str.replace("Z", "+00:00"))
                    elif "+" in commence_str:
                        commence_dt = datetime.fromisoformat(commence_str)
                    else:
                        commence_dt = datetime.fromisoformat(commence_str + "+00:00")
                    commence_times_utc.append(commence_dt)
                except (ValueError, AttributeError):
                    continue
        
        if not commence_times_utc:
            print(f"  WARNING: No valid commence times found, skipping window-based filtering")
            window_start = None
            window_end = None
        else:
            min_commence = min(commence_times_utc)
            max_commence = max(commence_times_utc)
            window_start = min_commence - timedelta(hours=6)
            window_end = max_commence + timedelta(hours=6)
            print(f"  Target window: {window_start.strftime('%Y-%m-%dT%H:%M:%SZ')} to {window_end.strftime('%Y-%m-%dT%H:%M:%SZ')}")
        
        # Process each snapshot with target-slate window filtering
        for snapshot_timestamp, snapshot_game_infos in snapshots_with_games:
            # For closing mode, start with initial snapshot (max_commence - 5 minutes)
            # For daily mode, use the snapshot timestamp as-is
            if snapshot_mode == "closing" and commence_times_utc:
                initial_snapshot_time = max(commence_times_utc) - timedelta(minutes=5)
                initial_snapshot = initial_snapshot_time.strftime("%Y-%m-%dT%H:%M:%SZ")
            else:
                initial_snapshot = snapshot_timestamp
            
            # Try multiple snapshot times to find events within the target window
            filtered_events = []
            current_snapshot = initial_snapshot
            
            for attempt in range(6):
                print(f"  Attempt {attempt + 1}: requesting snapshot {current_snapshot}")
                
                # Fetch historical odds for this snapshot
                try:
                    api_events_raw = fetch_historical_odds(
                        sport=sport,
                        regions=regions,
                        markets=markets,
                        date=current_snapshot,
                        api_key=api_key,
                        api_base=api_base,
                        debug=debug,
                    )
                    print(f"    Total events returned: {len(api_events_raw)}")
                    time.sleep(sleep_seconds)  # Rate limiting
                except Exception as e:
                    print(f"    ERROR: Failed to fetch odds: {e}")
                    if debug:
                        import traceback
                        traceback.print_exc()
                    # Try next snapshot time
                    if attempt < 5:
                        try:
                            current_snapshot_dt = datetime.fromisoformat(current_snapshot.replace("Z", "+00:00"))
                            current_snapshot_dt = current_snapshot_dt - timedelta(hours=6)
                            current_snapshot = current_snapshot_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                        except (ValueError, AttributeError):
                            break
                    continue
                
                # Extract commence times from all returned events (for logging)
                all_event_commence_times = []
                for event in api_events_raw:
                    if not isinstance(event, dict):
                        continue
                    event_commence_str = event.get("commence_time") or event.get("commenceTime")
                    if not event_commence_str:
                        continue
                    try:
                        if event_commence_str.endswith("Z"):
                            event_commence_dt = datetime.fromisoformat(event_commence_str.replace("Z", "+00:00"))
                        elif "+" in event_commence_str:
                            event_commence_dt = datetime.fromisoformat(event_commence_str)
                        else:
                            event_commence_dt = datetime.fromisoformat(event_commence_str + "+00:00")
                        all_event_commence_times.append(event_commence_dt)
                    except (ValueError, AttributeError):
                        continue
                
                # Log commence range of all returned events
                if all_event_commence_times:
                    print(f"    Returned events commence range: {min(all_event_commence_times).strftime('%Y-%m-%dT%H:%M:%SZ')} to {max(all_event_commence_times).strftime('%Y-%m-%dT%H:%M:%SZ')}")
                else:
                    print(f"    No events with valid commence_time found in response")
                
                # Filter events to only those within the target window
                if window_start is not None and window_end is not None:
                    filtered_events = []
                    
                    for event in api_events_raw:
                        if not isinstance(event, dict):
                            continue
                        # Extract commence_time from event
                        event_commence_str = event.get("commence_time") or event.get("commenceTime")
                        if not event_commence_str:
                            continue
                        
                        try:
                            if event_commence_str.endswith("Z"):
                                event_commence_dt = datetime.fromisoformat(event_commence_str.replace("Z", "+00:00"))
                            elif "+" in event_commence_str:
                                event_commence_dt = datetime.fromisoformat(event_commence_str)
                            else:
                                event_commence_dt = datetime.fromisoformat(event_commence_str + "+00:00")
                            
                            # Check if event is within window
                            if window_start <= event_commence_dt <= window_end:
                                filtered_events.append(event)
                        except (ValueError, AttributeError):
                            continue
                    
                    print(f"    Events within window: {len(filtered_events)}")
                    
                    if filtered_events:
                        # Found events within window, use them
                        break
                    else:
                        # No events in window, try earlier snapshot
                        if attempt < 5:
                            try:
                                current_snapshot_dt = datetime.fromisoformat(current_snapshot.replace("Z", "+00:00"))
                                current_snapshot_dt = current_snapshot_dt - timedelta(hours=6)
                                current_snapshot = current_snapshot_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                            except (ValueError, AttributeError):
                                break
                        else:
                            print(f"  WARNING: No events within window after {attempt + 1} attempts")
                else:
                    # No window filtering, use all events
                    filtered_events = api_events_raw
                    break
            
            if not filtered_events:
                print(f"  ERROR: No events found within target window after all attempts, skipping snapshot")
                games_no_odds += len(snapshot_game_infos)
                continue
            
            # Use filtered_events for matching
            api_events = filtered_events
            print(f"  Using {len(api_events)} events within target window for matching")
            
            # Build lookup map by normalized team names for this snapshot's events
            odds_event_lookup = {}
            for event in api_events:
                if not isinstance(event, dict):
                    continue
                event_home_raw = event.get("home_team", "")
                event_away_raw = event.get("away_team", "")
                event_home = normalize_team_name(event_home_raw)
                event_away = normalize_team_name(event_away_raw)
                if not event_home or not event_away:
                    continue
                
                # Create lookup key (direct order)
                lookup_key = (event_home, event_away)
                
                # Store event with direct key only (we'll try both orders when matching)
                odds_event_lookup[lookup_key] = event
            
            # Match each NHL game in this snapshot to an API event
            matched_count_snapshot = 0
            unmatched_games_snapshot = []
            
            for game_info in snapshot_game_infos:
                games_processed += 1
                home = game_info["home_team"]
                away = game_info["away_team"]
                nhl_game_id = game_info["nhl_game_id"]
                
                # Normalize team names
                norm_home = normalize_team_name(home)
                norm_away = normalize_team_name(away)
                
                if not norm_home or not norm_away:
                    unmatched_games_snapshot.append((game_info, "Missing team names"))
                    continue
                
                # Try direct key first: (norm_home, norm_away)
                direct_key = (norm_home, norm_away)
                event = odds_event_lookup.get(direct_key)
                swapped = False
                
                # If not found, try swapped key: (norm_away, norm_home)
                if not event:
                    swapped_key = (norm_away, norm_home)
                    event = odds_event_lookup.get(swapped_key)
                    swapped = True
                
                # If multiple candidates exist (unlikely with current map, but handle it)
                # Choose the one whose commence_time is closest
                if event:
                    # Extract odds from the matched event
                    try:
                        odds_row = extract_odds_from_event(
                            event,
                            home,
                            away,
                            snapshot_timestamp,
                            bookmaker_strategy,
                            debug=debug,
                            swap_teams=swapped,
                        )
                        if odds_row:
                            odds_row["NHL Game ID"] = nhl_game_id
                            odds_row["Home Team"] = home  # Use original team names
                            odds_row["Away Team"] = away
                            all_rows.append(odds_row)
                            matched_count_snapshot += 1
                            continue
                    except Exception as e:
                        if debug:
                            print(f"  DEBUG: Error extracting odds from matched event: {e}")
                
                # No match found
                unmatched_games_snapshot.append((game_info, (norm_home, norm_away)))
            
            # Accumulate results for this snapshot
            matched_count += matched_count_snapshot
            unmatched_games.extend(unmatched_games_snapshot)
        
        games_matched += matched_count
        games_no_odds += len(unmatched_games)
        
        print(f"  Schedule games: {len(game_infos)}")
        print(f"  Matched: {matched_count}, Unmatched: {len(unmatched_games)}")
        
        # Debug unmatched games
        if unmatched_games and (debug or len(unmatched_games) <= 5):
            print(f"  First {min(5, len(unmatched_games))} unmatched games:")
            for i, (game_info, key) in enumerate(unmatched_games[:5]):
                print(f"    {i+1}. {game_info['away_team']} @ {game_info['home_team']}")
                print(f"       Normalized key: {key}")
            
            # Print API event team pairs for debugging
            if api_events:
                print(f"  First 10 API event team pairs (normalized):")
                team_pairs = []
                for event in api_events[:10]:
                    if isinstance(event, dict):
                        event_home = normalize_team_name(event.get("home_team", ""))
                        event_away = normalize_team_name(event.get("away_team", ""))
                        team_pairs.append((event_home, event_away))
                
                for j, (eh, ea) in enumerate(team_pairs[:10]):
                    print(f"    {j+1}. ({eh}, {ea})")
                
                # Also print raw first 3 events (home_team, away_team, commence_time)
                print(f"  First 3 API events (raw):")
                for k, event in enumerate(api_events[:3]):
                    if isinstance(event, dict):
                        raw_home = event.get("home_team", "N/A")
                        raw_away = event.get("away_team", "N/A")
                        raw_commence = event.get("commence_time", event.get("commenceTime", "N/A"))
                        print(f"    {k+1}. {raw_away} @ {raw_home}, commence: {raw_commence}")
    
    if not all_rows:
        print("\nNo odds data extracted. Exiting.")
        return
    
    # Create DataFrame from new rows
    new_df = pd.DataFrame(all_rows)
    
    # Combine with existing data
    if not existing_df.empty:
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined_df = new_df
    
    # Deduplicate by (Date, Home Team, Away Team, Snapshot Timestamp)
    dedup_cols = ["Date", "Home Team", "Away Team", "Snapshot Timestamp"]
    before_dedup = len(combined_df)
    combined_df = combined_df.drop_duplicates(subset=dedup_cols, keep="last")
    after_dedup = len(combined_df)
    
    # Write to CSV
    combined_df.to_csv(out_path, index=False)
    
    # Print summary
    print(f"\n=== Summary ===")
    print(f"Games processed: {games_processed}")
    print(f"Games matched with odds: {games_matched}")
    print(f"Games without odds: {games_no_odds}")
    print(f"New rows extracted: {len(new_df)}")
    print(f"Rows before deduplication: {before_dedup}")
    print(f"Rows after deduplication: {after_dedup}")
    print(f"Output: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Backfill historical NHL odds using The Odds API historical endpoint"
    )
    parser.add_argument("--sport", default="icehockey_nhl", help="Sport key (default: icehockey_nhl)")
    parser.add_argument("--regions", default="us", help="Comma-separated regions (default: us)")
    parser.add_argument(
        "--markets",
        default="h2h,spreads,totals",
        help="Comma-separated markets (default: h2h,spreads,totals)",
    )
    parser.add_argument("--start_date", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end_date", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--snapshot_mode",
        choices=["closing", "daily"],
        default="closing",
        help="Snapshot mode: closing (commence_time - 5min) or daily (fixed hour)",
    )
    parser.add_argument(
        "--out_csv",
        default="data/history/odds_history.csv",
        help="Output CSV path (default: data/history/odds_history.csv)",
    )
    parser.add_argument(
        "--bookmaker_strategy",
        choices=["fanduel", "best", "average"],
        default="fanduel",
        help="Bookmaker selection strategy (default: fanduel)",
    )
    parser.add_argument(
        "--daily_hour",
        type=int,
        default=16,
        help="Hour for daily snapshot mode (default: 16)",
    )
    parser.add_argument(
        "--sleep_seconds",
        type=float,
        default=1.0,
        help="Sleep between API requests in seconds (default: 1.0)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print verbose output including API key length",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print detailed debug information including JSON structure",
    )
    parser.add_argument(
        "--snapshot_strategy",
        choices=["single", "bucketed"],
        default="single",
        help="Snapshot strategy: 'single' (one snapshot per date using median commence_time) or 'bucketed' (grouped by hour)",
    )
    parser.add_argument(
        "--auto_season_key",
        action="store_true",
        help="Automatically switch between icehockey_nhl_preseason (before Oct 7, 2025) and icehockey_nhl (on/after Oct 7, 2025)",
    )
    
    args = parser.parse_args()
    
    try:
        backfill_odds_history(
            sport=args.sport,
            regions=args.regions,
            markets=args.markets,
            start_date=args.start_date,
            end_date=args.end_date,
            snapshot_mode=args.snapshot_mode,
            out_csv=args.out_csv,
            bookmaker_strategy=args.bookmaker_strategy,
            daily_hour=args.daily_hour,
            sleep_seconds=args.sleep_seconds,
            verbose=args.verbose,
            debug=args.debug,
            snapshot_strategy=args.snapshot_strategy,
            auto_season_key=args.auto_season_key,
        )
    except Exception as e:
        print(f"ERROR: {e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
