import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

import requests
import numpy as np
from datetime import datetime

from .nhl_api import get_schedule, get_player_season_stats
from .odds_api import fetch_nhl_game_odds, get_fanduel_odds_for_game
from .odds import decimal_to_implied_prob, remove_vig_two_way, vig_overround_two_way
from .export_excel import export_to_excel
import pandas as pd

FLAG_THRESHOLD = 0.5  # adjust: 0.5 shots/saves difference


def season_from_date(dt: datetime) -> str:
    y = dt.year
    if dt.month >= 7:
        return f"{y}{y+1}"
    return f"{y-1}{y}"


def run(date_str: str):
    # 1) Get schedule for date
    try:
        sched = get_schedule(date_str)
    except requests.exceptions.ConnectionError as e:
        print(f"ERROR: Cannot connect to NHL API.")
        print(f"This usually means:")
        print(f"  - Your internet connection is down")
        print(f"  - DNS server issues (try: ping 8.8.8.8 to test)")
        print(f"  - Firewall/VPN blocking the connection")
        print(f"\nError details: {e}")
        return
    except Exception as e:
        print(f"ERROR fetching schedule: {e}")
        import traceback
        traceback.print_exc()
        return

    weeks = sched.get("gameWeek", [])
    if not weeks:
        print(f"No games found for {date_str}")
        return

    season = season_from_date(datetime.strptime(date_str, "%Y-%m-%d"))

    # Check odds API configuration at startup
    test_base = os.getenv("ODDS_API_BASE", "").rstrip("/")
    test_key = os.getenv("ODDS_API_KEY", "")
    if not test_base or not test_key or "replace_with" in test_base.lower() or "replace_with" in test_key.lower():
        print("ERROR: ODDS_API_BASE or ODDS_API_KEY is missing or contains placeholder values.")
        print("Please set valid values in .env file.")
        return

    # 2) Fetch odds data once before iterating games
    odds_data = []
    try:
        odds_data = fetch_nhl_game_odds()
        print(f"Fetched odds for {len(odds_data)} games from The Odds API")
    except RuntimeError as e:
        print(f"ERROR: {e}")
        print("Continuing without odds data.")
    except Exception as e:
        print(f"ERROR: Failed to fetch odds: {e}")
        print("Continuing without odds data.")

    full = []
    flagged = []

    # 3) Iterate games and match with odds
    for week in weeks:
        for g in week.get("games", []):
            nhl_game_id = g.get("id")
            # Extract team names from schedule structure: {placeName} {commonName}
            home_team_obj = g.get("homeTeam", {})
            away_team_obj = g.get("awayTeam", {})
            home_place = (home_team_obj.get("placeName", {}) or {}).get("default", "")
            home_common = (home_team_obj.get("commonName", {}) or {}).get("default", "")
            away_place = (away_team_obj.get("placeName", {}) or {}).get("default", "")
            away_common = (away_team_obj.get("commonName", {}) or {}).get("default", "")
            home = f"{home_place} {home_common}".strip() if home_place and home_common else home_common or home_place
            away = f"{away_place} {away_common}".strip() if away_place and away_common else away_common or away_place

            # Match odds for this game
            fanduel_odds = None
            if odds_data:
                try:
                    fanduel_odds = get_fanduel_odds_for_game(odds_data, home, away)
                except Exception as e:
                    print(f"Odds fetch failed or not available for game {nhl_game_id} ({away} @ {home}): {e}")

            # Extract odds data from FanDuel
            moneyline_home = None
            moneyline_away = None
            spread_home = None
            spread_away = None
            spread_line = None
            total_over = None
            total_under = None
            total_line = None

            if fanduel_odds:
                markets = fanduel_odds.get("markets", [])
                for market in markets:
                    market_key = market.get("key")
                    outcomes = market.get("outcomes", [])
                    
                    if market_key == "h2h":  # Moneyline
                        for outcome in outcomes:
                            if outcome.get("name") == fanduel_odds.get("home_team"):
                                moneyline_home = outcome.get("price")
                            elif outcome.get("name") == fanduel_odds.get("away_team"):
                                moneyline_away = outcome.get("price")
                    
                    elif market_key == "spreads":  # Point spread
                        for outcome in outcomes:
                            point = outcome.get("point")
                            if point is not None:
                                spread_line = point
                            if outcome.get("name") == fanduel_odds.get("home_team"):
                                spread_home = outcome.get("price")
                            elif outcome.get("name") == fanduel_odds.get("away_team"):
                                spread_away = outcome.get("price")
                    
                    elif market_key == "totals":  # Over/Under
                        for outcome in outcomes:
                            point = outcome.get("point")
                            if point is not None:
                                total_line = point
                            if outcome.get("name") == "Over":
                                total_over = outcome.get("price")
                            elif outcome.get("name") == "Under":
                                total_under = outcome.get("price")

            # Convert odds to float (ensure numeric)
            moneyline_home = float(moneyline_home) if moneyline_home is not None else None
            moneyline_away = float(moneyline_away) if moneyline_away is not None else None
            spread_home = float(spread_home) if spread_home is not None else None
            spread_away = float(spread_away) if spread_away is not None else None
            total_over = float(total_over) if total_over is not None else None
            total_under = float(total_under) if total_under is not None else None
            
            # Calculate implied probabilities (vig-included) from decimal odds
            ml_p_home = decimal_to_implied_prob(moneyline_home) if moneyline_home is not None else None
            ml_p_away = decimal_to_implied_prob(moneyline_away) if moneyline_away is not None else None
            spread_p_home = decimal_to_implied_prob(spread_home) if spread_home is not None else None
            spread_p_away = decimal_to_implied_prob(spread_away) if spread_away is not None else None
            total_p_over = decimal_to_implied_prob(total_over) if total_over is not None else None
            total_p_under = decimal_to_implied_prob(total_under) if total_under is not None else None
            
            # Calculate no-vig probabilities for each two-way market
            ml_p_home_novig, ml_p_away_novig = remove_vig_two_way(
                ml_p_home if ml_p_home is not None else float('nan'),
                ml_p_away if ml_p_away is not None else float('nan')
            )
            spread_p_home_novig, spread_p_away_novig = remove_vig_two_way(
                spread_p_home if spread_p_home is not None else float('nan'),
                spread_p_away if spread_p_away is not None else float('nan')
            )
            total_p_over_novig, total_p_under_novig = remove_vig_two_way(
                total_p_over if total_p_over is not None else float('nan'),
                total_p_under if total_p_under is not None else float('nan')
            )
            
            # Calculate vig/overround columns
            ml_vig = vig_overround_two_way(
                ml_p_home if ml_p_home is not None else float('nan'),
                ml_p_away if ml_p_away is not None else float('nan')
            )
            spread_vig = vig_overround_two_way(
                spread_p_home if spread_p_home is not None else float('nan'),
                spread_p_away if spread_p_away is not None else float('nan')
            )
            total_vig = vig_overround_two_way(
                total_p_over if total_p_over is not None else float('nan'),
                total_p_under if total_p_under is not None else float('nan')
            )
            
            # Create row with game odds data
            row = {
                "Date": date_str,
                "Game": f"{away} @ {home}",
                "NHL Game ID": nhl_game_id,
                "Home Team": home,
                "Away Team": away,
                "Moneyline Home": moneyline_home,
                "Moneyline Away": moneyline_away,
                "Spread Line": spread_line,
                "Spread Home": spread_home,
                "Spread Away": spread_away,
                "Total Line": total_line,
                "Total Over": total_over,
                "Total Under": total_under,
                "FanDuel Available": "YES" if fanduel_odds else "NO",
                # Implied probabilities (vig-included)
                "ml_p_home": ml_p_home,
                "ml_p_away": ml_p_away,
                "spread_p_home": spread_p_home,
                "spread_p_away": spread_p_away,
                "total_p_over": total_p_over,
                "total_p_under": total_p_under,
                # No-vig probabilities
                "ml_p_home_novig": ml_p_home_novig,
                "ml_p_away_novig": ml_p_away_novig,
                "spread_p_home_novig": spread_p_home_novig,
                "spread_p_away_novig": spread_p_away_novig,
                "total_p_over_novig": total_p_over_novig,
                "total_p_under_novig": total_p_under_novig,
                # Vig/overround
                "ml_vig": ml_vig,
                "spread_vig": spread_vig,
                "total_vig": total_vig,
            }
            full.append(row)
            
            # Flag games with odds available (can be customized based on criteria)
            if fanduel_odds:
                flagged.append(row)

    # 4) Set probability and vig columns to np.nan for rows without FanDuel odds (using mask)
    if full:
        # Convert to DataFrame for vectorized operations
        df = pd.DataFrame(full)
        
        # Create mask for rows where FanDuel Available is not "YES"
        mask = df["FanDuel Available"] != "YES"
        
        # List of all probability and vig columns
        prob_vig_columns = [
            "ml_p_home", "ml_p_away", "spread_p_home", "spread_p_away", 
            "total_p_over", "total_p_under",
            "ml_p_home_novig", "ml_p_away_novig", 
            "spread_p_home_novig", "spread_p_away_novig",
            "total_p_over_novig", "total_p_under_novig",
            "ml_vig", "spread_vig", "total_vig"
        ]
        
        # Set all probability/vig columns to np.nan where mask is True
        df.loc[mask, prob_vig_columns] = np.nan
        
        # Convert back to list of dictionaries
        full = df.to_dict("records")
        
        # Update flagged list as well (in case it references the same objects)
        if flagged:
            flagged_df = pd.DataFrame(flagged)
            flagged_df.loc[flagged_df["FanDuel Available"] != "YES", prob_vig_columns] = np.nan
            flagged = flagged_df.to_dict("records")

    # 5) Validation: Print and assert no-vig probability sums
    print("\n=== Validation: No-Vig Probability Checks ===")
    validation_count = 0
    for row in full:
        if validation_count >= 5:
            break
        
        game = row.get("Game", "Unknown")
        ml_home = row.get("Moneyline Home")
        ml_away = row.get("Moneyline Away")
        ml_p_home = row.get("ml_p_home")
        ml_p_away = row.get("ml_p_away")
        ml_vig = row.get("ml_vig")
        ml_p_home_novig = row.get("ml_p_home_novig")
        ml_p_away_novig = row.get("ml_p_away_novig")
        
        # Skip rows without both moneyline odds
        if ml_home is None or ml_away is None:
            continue
        
        print(f"\nGame: {game}")
        print(f"  Moneyline Home: {ml_home}, Away: {ml_away}")
        print(f"  ml_p_home: {ml_p_home:.6f}, ml_p_away: {ml_p_away:.6f}, ml_vig: {ml_vig:.6f}")
        print(f"  ml_p_home_novig: {ml_p_home_novig:.6f}, ml_p_away_novig: {ml_p_away_novig:.6f}")
        
        if ml_p_home_novig is not None and ml_p_away_novig is not None:
            novig_sum = ml_p_home_novig + ml_p_away_novig
            print(f"  Check: ml_p_home_novig + ml_p_away_novig = {novig_sum:.6f} (should be ~1.0)")
        
        validation_count += 1
    
    # Assert all rows have valid no-vig sums
    for row in full:
        ml_p_home_novig = row.get("ml_p_home_novig")
        ml_p_away_novig = row.get("ml_p_away_novig")
        spread_p_home_novig = row.get("spread_p_home_novig")
        spread_p_away_novig = row.get("spread_p_away_novig")
        total_p_over_novig = row.get("total_p_over_novig")
        total_p_under_novig = row.get("total_p_under_novig")
        
        # Check moneyline no-vig sum
        if ml_p_home_novig is not None and ml_p_away_novig is not None and not (np.isnan(ml_p_home_novig) or np.isnan(ml_p_away_novig)):
            ml_novig_sum = ml_p_home_novig + ml_p_away_novig
            assert 0.999 <= ml_novig_sum <= 1.001, f"Moneyline no-vig sum {ml_novig_sum:.6f} not in [0.999, 1.001] for game {row.get('Game')}"
        
        # Check spread no-vig sum
        if spread_p_home_novig is not None and spread_p_away_novig is not None and not (np.isnan(spread_p_home_novig) or np.isnan(spread_p_away_novig)):
            spread_novig_sum = spread_p_home_novig + spread_p_away_novig
            assert 0.999 <= spread_novig_sum <= 1.001, f"Spread no-vig sum {spread_novig_sum:.6f} not in [0.999, 1.001] for game {row.get('Game')}"
        
        # Check total no-vig sum
        if total_p_over_novig is not None and total_p_under_novig is not None and not (np.isnan(total_p_over_novig) or np.isnan(total_p_under_novig)):
            total_novig_sum = total_p_over_novig + total_p_under_novig
            assert 0.999 <= total_novig_sum <= 1.001, f"Total no-vig sum {total_novig_sum:.6f} not in [0.999, 1.001] for game {row.get('Game')}"
    
    print("\n=== All no-vig probability sums validated (within [0.999, 1.001]) ===\n")

    # 6) Export Excel
    os.makedirs("outputs", exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_path = f"outputs/nhl_props_{date_str}_{stamp}.xlsx"
    export_to_excel(full, flagged, out_path)
    print(f"Wrote {out_path} (full={len(full)}, flagged={len(flagged)})")


if __name__ == "__main__":
    today = datetime.now().strftime("%Y-%m-%d")
    run(today)
