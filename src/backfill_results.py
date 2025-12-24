from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
import requests

DATA_DIR = Path("data/history")
BASE = "https://api-web.nhle.com/v1"


def daterange(start: str, end: str):
    s = datetime.strptime(start, "%Y-%m-%d").date()
    e = datetime.strptime(end, "%Y-%m-%d").date()
    d = s
    while d <= e:
        yield d.strftime("%Y-%m-%d")
        d += timedelta(days=1)


def get_schedule(day: str) -> dict:
    # NHL schedule endpoint used by api-web.nhle.com
    url = f"{BASE}/schedule/{day}"
    return requests.get(url, timeout=20).json()


def extract_games(day: str, sched: dict):
    rows = []
    for blk in sched.get("gameWeek", []):
        for g in blk.get("games", []):
            # only completed games with scores
            home_team_obj = g.get("homeTeam", {})
            away_team_obj = g.get("awayTeam", {})
            hs = home_team_obj.get("score")
            as_ = away_team_obj.get("score")
            if hs is None or as_ is None:
                continue
            
            # Extract team names from schedule structure: {placeName} {commonName}
            home_place = (home_team_obj.get("placeName", {}) or {}).get("default", "")
            home_common = (home_team_obj.get("commonName", {}) or {}).get("default", "")
            away_place = (away_team_obj.get("placeName", {}) or {}).get("default", "")
            away_common = (away_team_obj.get("commonName", {}) or {}).get("default", "")
            home = f"{home_place} {home_common}".strip() if home_place and home_common else home_common or home_place
            away = f"{away_place} {away_common}".strip() if away_place and away_common else away_common or away_place
            
            rows.append({
                "Date": day,
                "NHL Game ID": g.get("id"),
                "Home Team": home,
                "Away Team": away,
                "Home Goals": hs,
                "Away Goals": as_,
                "Home SOG": home_team_obj.get("sog"),
                "Away SOG": away_team_obj.get("sog"),
                "Game State": g.get("gameState"),
            })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    args = p.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for day in daterange(args.start, args.end):
        try:
            sched = get_schedule(day)
            all_rows.extend(extract_games(day, sched))
        except Exception:
            continue

    df = pd.DataFrame(all_rows)
    out = DATA_DIR / f"results_{args.start}_to_{args.end}.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows -> {out}")


if __name__ == "__main__":
    main()

