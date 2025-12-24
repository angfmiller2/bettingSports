import requests
from datetime import datetime

BASE = "https://api-web.nhle.com/v1"


def get_schedule(date_str: str):
    """
    Fetch NHL schedule for a specific date.
    
    Args:
        date_str: Date in YYYY-MM-DD format
    
    Returns:
        Raw schedule response as dict (includes 'gameWeek', 'nextStartDate', etc.)
        This is the raw API response structure.
    """
    url = f"{BASE}/schedule/{date_str}"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    return r.json()


def get_games_for_date(date_str: str) -> list[dict]:
    """
    Get list of games for a specific date.
    
    Args:
        date_str: Date in YYYY-MM-DD format
    
    Returns:
        List of game dicts, each with:
        - nhl_game_id (int)
        - home_team (string): Full team name (e.g., "Tampa Bay Lightning")
        - away_team (string): Full team name (e.g., "Toronto Maple Leafs")
        - commence_time_utc (string): ISO 8601 UTC timestamp (e.g., "2025-10-01T23:00:00Z")
    
    Raises:
        requests.RequestException: If API request fails
        ValueError: If date format is invalid or response structure is unexpected
    """
    schedule = get_schedule(date_str)
    
    # Parse games from the schedule response
    if not isinstance(schedule, dict):
        raise ValueError(f"Expected schedule response to be dict, got {type(schedule)}")
    
    game_weeks = schedule.get("gameWeek", [])
    if not isinstance(game_weeks, list):
        raise ValueError(f"Expected gameWeek to be list, got {type(game_weeks)}")
    
    # Find the day entry matching date_str
    # The schedule response has gameWeek list where each entry has a "date" field
    target_day = None
    for week in game_weeks:
        if not isinstance(week, dict):
            continue
        week_date = week.get("date")
        if week_date == date_str:
            target_day = week
            break
    
    if target_day is None:
        # No matching day found in the schedule
        return []
    
    # Extract games from the matching day
    week_games = target_day.get("games", [])
    if not isinstance(week_games, list):
        raise ValueError(f"Expected games to be list for date {date_str}, got {type(week_games)}")
    
    # Unit-style check: if day exists but games list is empty, raise
    if len(week_games) == 0:
        raise ValueError(f"Schedule contains day {date_str} but games list is empty. This may indicate a data issue.")
    
    games = []
    
    # Return ALL games from this day entry (don't filter by commence_time date,
    # as late-night games may have commence times on the next day UTC)
    for game in week_games:
        if not isinstance(game, dict):
            continue
        
        # Extract game ID
        game_id = game.get("id") or game.get("gameId")
        if game_id is None:
            continue
        
        # Extract team names
        home_team_obj = game.get("homeTeam", {})
        away_team_obj = game.get("awayTeam", {})
        
        if not isinstance(home_team_obj, dict) or not isinstance(away_team_obj, dict):
            continue
        
        # Extract team names: placeName + commonName
        home_place = (home_team_obj.get("placeName", {}) or {}).get("default", "") if isinstance(home_team_obj.get("placeName"), dict) else ""
        home_common = (home_team_obj.get("commonName", {}) or {}).get("default", "") if isinstance(home_team_obj.get("commonName"), dict) else ""
        away_place = (away_team_obj.get("placeName", {}) or {}).get("default", "") if isinstance(away_team_obj.get("placeName"), dict) else ""
        away_common = (away_team_obj.get("commonName", {}) or {}).get("default", "") if isinstance(away_team_obj.get("commonName"), dict) else ""
        
        home_team = f"{home_place} {home_common}".strip() if home_place and home_common else home_common or home_place
        away_team = f"{away_place} {away_common}".strip() if away_place and away_common else away_common or away_place
        
        if not home_team or not away_team:
            continue
        
        # Extract commence time
        commence_time_str = game.get("startTimeUTC") or game.get("startTime")
        if not commence_time_str:
            # Try to derive from gameDate if available
            game_date_str = game.get("gameDate")
            if game_date_str:
                # Use a default time if only date is available
                commence_time_str = f"{game_date_str}T00:00:00Z"
            else:
                continue
        
        # Ensure ISO format with Z suffix
        if not commence_time_str.endswith("Z") and "+" not in commence_time_str:
            if "T" in commence_time_str:
                commence_time_str = commence_time_str + "Z"
            else:
                # If it's just a date, add time
                commence_time_str = f"{commence_time_str}T00:00:00Z"
        
        # Don't filter by commence_time date - return all games from the day entry
        # (late-night games may have commence times on the next day UTC)
        games.append({
            "nhl_game_id": int(game_id),
            "home_team": home_team,
            "away_team": away_team,
            "commence_time_utc": commence_time_str,
        })
    
    return games


def get_team_roster(team_id: int):
    url = f"https://statsapi.web.nhl.com/api/v1/teams/{team_id}/roster"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    return r.json()


def get_player_season_stats(player_id: int, season: str):
    """
    season: '20232024'
    Returns the 'stat' dict for statsSingleSeason.
    """
    url = f"https://statsapi.web.nhl.com/api/v1/people/{player_id}/stats"
    params = {"stats": "statsSingleSeason", "season": season}
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()
    splits = data.get("stats", [{}])[0].get("splits", [])
    if not splits:
        return {}
    return splits[0].get("stat", {})
