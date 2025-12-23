import requests


def get_schedule(date_str: str):
    """
    date_str: 'YYYY-MM-DD'
    Returns schedule JSON for that date.
    """
    url = f"https://api-web.nhle.com/v1/schedule/{date_str}"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    return r.json()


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
