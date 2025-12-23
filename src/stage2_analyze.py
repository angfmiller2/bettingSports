import argparse
from pathlib import Path
import pandas as pd

from src.odds import decimal_to_implied_prob, remove_vig_two_way

DATA_DIR = Path("data/history")
OUT_DIR = Path("outputs")


def compute_probs(df):
    df = df.copy()
    df["p_home_raw"] = df["Moneyline Home"].apply(decimal_to_implied_prob)
    df["p_away_raw"] = df["Moneyline Away"].apply(decimal_to_implied_prob)
    fair = df.apply(lambda r: remove_vig_two_way(r["p_home_raw"], r["p_away_raw"]), axis=1)
    df["p_home_fair"] = [x[0] for x in fair]
    df["p_away_fair"] = [x[1] for x in fair]
    return df


def build_baselines(hist, window):
    if hist.empty:
        return pd.DataFrame(columns=["team", "p_fair_avg"])

    hist["Date"] = pd.to_datetime(hist["Date"])
    hist = hist.sort_values("Date")

    home = hist[["Date", "Home Team", "p_home_fair"]].rename(
        columns={"Home Team": "team", "p_home_fair": "p_fair"}
    )
    away = hist[["Date", "Away Team", "p_away_fair"]].rename(
        columns={"Away Team": "team", "p_away_fair": "p_fair"}
    )

    long = pd.concat([home, away], ignore_index=True)
    long["p_fair_avg"] = (
        long.groupby("team")["p_fair"]
        .rolling(window, min_periods=5)
        .mean()
        .reset_index(level=0, drop=True)
    )

    return long.dropna(subset=["p_fair_avg"]).groupby("team").tail(1)[["team", "p_fair_avg"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--today_csv", required=True)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=0.05)
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    today = compute_probs(pd.read_csv(args.today_csv))

    hist_path = DATA_DIR / "odds_history.csv"
    hist = compute_probs(pd.read_csv(hist_path)) if hist_path.exists() else pd.DataFrame()

    baselines = build_baselines(hist, args.window)
    base_map = baselines.set_index("team")["p_fair_avg"].to_dict()

    today["p_home_baseline"] = today["Home Team"].map(base_map)
    today["p_away_baseline"] = today["Away Team"].map(base_map)

    today["delta_home"] = today["p_home_fair"] - today["p_home_baseline"]
    today["delta_away"] = today["p_away_fair"] - today["p_away_baseline"]

    today["flag_home"] = today["delta_home"].abs() >= args.threshold
    today["flag_away"] = today["delta_away"].abs() >= args.threshold

    out_path = OUT_DIR / "stage2_discrepancies.csv"
    today.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")

    core = today[["Date", "Home Team", "Away Team", "Moneyline Home", "Moneyline Away"]]
    core.to_csv(hist_path, mode="a" if hist_path.exists() else "w",
                header=not hist_path.exists(), index=False)


if __name__ == "__main__":
    main()

