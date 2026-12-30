"""Step 3: walk-forward backtest of PoissonModel V1.0.

For every match day: train on earlier matches only, then predict that day.

Run with:  python src/03_backtest.py
"""

import warnings
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

# import_module is needed because the filename starts with a number.
PoissonModel = import_module("02_model_v1").PoissonModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MATCHES_FILE = PROJECT_ROOT / "data" / "processed" / "matches_clean.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "backtest_v1.csv"

EVAL_SEASONS = ["2023-24", "2024-25", "2025-26", "2026-27"]

# Every probability table uses this order: home win, draw, away win.
OUTCOMES = ["H", "D", "A"]
MODEL_PROBS = ["p_home", "p_draw", "p_away"]
MARKET_PROBS = ["market_home", "market_draw", "market_away"]

# Average odds from before the match. These are NOT closing odds, which
# football-data.co.uk stores separately as AvgCH, AvgCD and AvgCA.
MARKET_ODDS = ["AvgH", "AvgD", "AvgA"]
FALLBACK_ODDS = ["B365H", "B365D", "B365A"]


# --- Predictions -------------------------------------------------------------

def walk_forward(matches: pd.DataFrame, seasons: list[str]) -> pd.DataFrame:
    """Predict each match in `seasons` using only matches from earlier days."""
    to_predict = matches[matches["Season"].isin(seasons)]
    rows = []

    for match_date, todays_matches in to_predict.groupby("Date"):
        # The key line: strictly before today, so no result can leak in.
        history = matches[matches["Date"] < match_date]
        model = PoissonModel().fit(history, reference_date=match_date)

        for match in todays_matches.itertuples():
            result = model.predict_match(match.HomeTeam, match.AwayTeam)
            result.pop("top_scores")
            rows.append({"match_id": match.Index, **result})

    # match_id is the original row label, so predictions join the right match.
    return to_predict.join(pd.DataFrame(rows).set_index("match_id"))


def add_market_probs(df: pd.DataFrame) -> pd.DataFrame:
    """Turn bookmaker odds into probabilities that sum to 1."""
    odds = df[MARKET_ODDS].to_numpy()
    fallback = df[FALLBACK_ODDS].to_numpy()

    # Swap all three odds together, so two sources are never mixed.
    incomplete = np.isnan(odds).any(axis=1, keepdims=True)
    odds = np.where(incomplete, fallback, odds)

    # 1/odds sums to more than 1; the extra is the bookmaker's margin.
    implied = 1 / odds
    df[MARKET_PROBS] = implied / implied.sum(axis=1, keepdims=True)
    return df


# --- Scoring -----------------------------------------------------------------

def add_scores(df: pd.DataFrame, prob_columns: list[str], name: str) -> pd.DataFrame:
    """Add pick, correct, Brier Score and Log Loss columns for one predictor."""
    probs = df[prob_columns].to_numpy()

    # One-hot results: a home win becomes [1, 0, 0], a draw [0, 1, 0]...
    actual = (df["FTR"].to_numpy()[:, None] == np.array(OUTCOMES)).astype(float)

    df[f"{name}_pick"] = np.array(OUTCOMES)[probs.argmax(axis=1)]
    df[f"{name}_correct"] = df[f"{name}_pick"] == df["FTR"]

    # Mean squared error over the three outcomes. Some sources use the sum
    # instead, so multiply by 3 before comparing with their numbers.
    df[f"{name}_brier"] = ((probs - actual) ** 2).mean(axis=1)

    # Only the probability given to what really happened matters here.
    prob_of_result = (probs * actual).sum(axis=1)
    df[f"{name}_log_loss"] = -np.log(prob_of_result.clip(min=1e-15))
    return df


def score_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Score V1.0, the market and the dummy on exactly the same matches."""
    has_market = df[MARKET_PROBS].notna().all(axis=1)
    if not has_market.all():
        print(f"Skipping {(~has_market).sum()} matches without any odds.")
    df = df[has_market].copy()

    df = add_scores(df, MODEL_PROBS, "v1")
    df = add_scores(df, MARKET_PROBS, "market")
    df["dummy_correct"] = df["FTR"] == "H"
    return df


# --- Reporting ---------------------------------------------------------------

def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Average every metric per season, plus an overall row."""
    metrics = {
        "v1_correct": "Acc V1",
        "market_correct": "Acc Market",
        "dummy_correct": "Acc Dummy",
        "v1_brier": "Brier V1",
        "market_brier": "Brier Market",
        "v1_log_loss": "LogLoss V1",
        "market_log_loss": "LogLoss Market",
    }
    table = df.groupby("Season")[list(metrics)].mean()
    table.loc["Overall"] = df[list(metrics)].mean()
    table = table.rename(columns=metrics)

    matches = df["Season"].value_counts()
    matches["Overall"] = len(df)
    table.insert(0, "Matches", matches)
    return table


def print_summary(table: pd.DataFrame) -> None:
    formats = {
        col: "{:.1%}".format if col.startswith("Acc") else "{:.4f}".format
        for col in table.columns.drop("Matches")
    }
    print("\nAccuracy: higher is better. Brier and LogLoss: lower is better.\n")
    print(table.rename_axis(None).to_string(formatters=formats))


def print_biggest_misses(df: pd.DataFrame, n: int = 5) -> None:
    """Print the results V1.0 thought were least likely."""
    print(f"\n{n} biggest misses of V1.0:")
    for match in df.nlargest(n, "v1_log_loss").itertuples():
        # exp(-log loss) gives back the probability of the actual result.
        print(
            f"  {match.Date:%Y-%m-%d}  {match.HomeTeam} {match.FTHG}-{match.FTAG} "
            f"{match.AwayTeam}  |  chance given: V1 {np.exp(-match.v1_log_loss):.1%}, "
            f"market {np.exp(-match.market_log_loss):.1%}  "
            f"|  V1 log loss {match.v1_log_loss:.2f}"
        )


def save_backtest(df: pd.DataFrame, path: Path) -> None:
    columns = [
        "Date", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
        "lambda_home", "lambda_away", *MODEL_PROBS, *MARKET_PROBS,
        "v1_pick", "market_pick", "v1_correct", "market_correct", "dummy_correct",
        "v1_brier", "market_brier", "v1_log_loss", "market_log_loss",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    df[columns].to_csv(path, index=False)
    print(f"\nSaved {len(df)} predictions to {path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    matches = pd.read_csv(MATCHES_FILE, parse_dates=["Date"])

    print(f"Backtesting {', '.join(EVAL_SEASONS)}...")
    with warnings.catch_warnings():
        # Newly promoted teams are expected here, so hide that one warning.
        warnings.filterwarnings("ignore", message=".*not in the training data.*")
        predictions = walk_forward(matches, EVAL_SEASONS)

    scored = score_predictions(add_market_probs(predictions))
    print_summary(summarise(scored))
    print_biggest_misses(scored)
    save_backtest(scored, OUTPUT_FILE)


if __name__ == "__main__":
    main()
