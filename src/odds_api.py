import os
import requests

SPORT_KEY = "icehockey_nhl"


def fetch_nhl_game_odds():
    """
    Fetch NHL game odds from The Odds API.
    
    Returns: List of game objects with odds data from various bookmakers.
    Each game object contains home_team, away_team, and bookmakers (including FanDuel).
    """
    ODDS_BASE = os.getenv("ODDS_API_BASE", "").rstrip("/")
    ODDS_KEY = os.getenv("ODDS_API_KEY", "")
    
    if not ODDS_BASE or not ODDS_KEY:
        raise RuntimeError("ODDS_API_BASE and ODDS_API_KEY must be set in .env")
    
    url = f"{ODDS_BASE}/sports/{SPORT_KEY}/odds"
    params = {
        "apiKey": ODDS_KEY,
        "regions": "us",
        "markets": "h2h,spreads,totals",
    }
    
    try:
        r = requests.get(url, params=params, timeout=20)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.HTTPError as e:
        if r.status_code == 401:
            raise RuntimeError("Invalid ODDS_API_KEY. Please check your API key in .env file.")
        elif r.status_code == 429:
            raise RuntimeError("API rate limit exceeded. Please try again later.")
        else:
            raise RuntimeError(f"Failed to fetch odds from The Odds API: HTTP {r.status_code} - {e}")
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Failed to fetch odds from The Odds API: {e}")


def get_fanduel_odds_for_game(odds_data, home_team_name, away_team_name):
    """
    Extract FanDuel odds for a specific game by matching team names.
    
    Args:
        odds_data: List of game objects from fetch_nhl_game_odds()
        home_team_name: Home team name from NHL schedule
        away_team_name: Away team name from NHL schedule
    
    Returns: Dictionary with FanDuel odds (moneyline, spreads, totals) or None if not found
    """
    # Normalize team names for matching (case-insensitive, remove extra spaces)
    def normalize_name(name):
        return name.lower().strip() if name else ""
    
    home_normalized = normalize_name(home_team_name)
    away_normalized = normalize_name(away_team_name)
    
    for game in odds_data:
        game_home = normalize_name(game.get("home_team", ""))
        game_away = normalize_name(game.get("away_team", ""))
        
        # Match if team names align (either direction, in case API has them swapped)
        if ((game_home == home_normalized and game_away == away_normalized) or
            (game_home == away_normalized and game_away == home_normalized)):
            
            # Find FanDuel bookmaker
            bookmakers = game.get("bookmakers", [])
            for bookmaker in bookmakers:
                if bookmaker.get("key") == "fanduel":
                    return {
                        "game_id": game.get("id"),
                        "home_team": game.get("home_team"),
                        "away_team": game.get("away_team"),
                        "bookmaker": bookmaker,
                        "markets": bookmaker.get("markets", []),
                    }
    
    return None
