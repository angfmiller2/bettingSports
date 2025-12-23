from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def elo_expected(r_a: float, r_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((r_b - r_a) / 400.0))


def fit_elo(
    results: pd.DataFrame,
    k: float = 20.0,
    home_adv: float = 60.0,
) -> dict[str, float]:
    # team list
    teams = pd.unique(results[["Home Team", "Away Team"]].values.ravel("K"))
    elo: dict[str, float] = {t: 1500.0 for t in teams if isinstance(t, str) and t.strip()}

    r = results.copy()
    r["Date"] = pd.to_datetime(r["Date"], errors="coerce")
    r = r.dropna(subset=["Date", "Home Team", "Away Team", "Home Goals", "Away Goals"])
    r = r.sort_values(["Date", "NHL Game ID"], na_position="last")

    for _, row in r.iterrows():
        h = row["Home Team"]
        a = row["Away Team"]
        hg = float(row["Home Goals"])
        ag = float(row["Away Goals"])

        # init if missing
        if h not in elo:
            elo[h] = 1500.0
        if a not in elo:
            elo[a] = 1500.0

        # result (v1: treat OT/SO as win/loss)
        s_home = 1.0 if hg > ag else 0.0

        r_h = elo[h] + home_adv
        r_a = elo[a]
        e_home = elo_expected(r_h, r_a)

        elo[h] = elo[h] + k * (s_home - e_home)
        elo[a] = elo[a] + k * ((1.0 - s_home) - (1.0 - e_home))

    return elo


def score_today(
    today: pd.DataFrame,
    elo_map: dict[str, float],
    home_adv: float = 60.0,
) -> pd.DataFrame:
    df = today.copy()

    def p_home(row) -> float:
        h = row["Home Team"]
        a = row["Away Team"]
        if not isinstance(h, str) or not isinstance(a, str):
            return np.nan
        if h not in elo_map or a not in elo_map:
            return np.nan
        return float(elo_expected(elo_map[h] + home_adv, elo_map[a]))

    df["p_home_model"] = df.apply(p_home, axis=1)
    df["p_away_model"] = 1.0 - df["p_home_model"]
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_csv", required=True)
    p.add_argument("--today_stage2_csv", required=True)
    p.add_argument("--k", type=float, default=20.0)
    p.add_argument("--home_adv", type=float, default=60.0)
    p.add_argument("--edge_threshold", type=float, default=0.03)
    args = p.parse_args()

    results = pd.read_csv(args.results_csv)
    today = pd.read_csv(args.today_stage2_csv)

    # Stage2 must contain these (from your stage2 analyzer)
    needed = {"Home Team", "Away Team", "p_home_fair", "p_away_fair"}
    missing = needed - set(today.columns)
    if missing:
        raise SystemExit(f"stage2 csv missing columns: {sorted(missing)}")

    elo_map = fit_elo(results, k=args.k, home_adv=args.home_adv)
    scored = score_today(today, elo_map, home_adv=args.home_adv)

    scored["edge_home"] = scored["p_home_model"] - scored["p_home_fair"]
    scored["edge_away"] = scored["p_away_model"] - scored["p_away_fair"]

    scored["flag_edge_home"] = scored["edge_home"].abs() >= args.edge_threshold
    scored["flag_edge_away"] = scored["edge_away"].abs() >= args.edge_threshold

    out_path = Path("outputs") / "stage3_model_edges.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out_path, index=False)
    print(f"Wrote -> {out_path}")


if __name__ == "__main__":
    main()

