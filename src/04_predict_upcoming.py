"""Step 4: predict upcoming Liga Portugal matches and log them in the ledger.

Run with:  python src/04_predict_upcoming.py             (next matchday)
           python src/04_predict_upcoming.py --days 10   (next 10 days)

Needs a .env file in the project folder with this line:
    FOOTBALL_DATA_API_TOKEN=your_token_here
"""

import argparse
import os
from importlib import import_module
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

PoissonModel = import_module("02_model_v1").PoissonModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MATCHES_FILE = PROJECT_ROOT / "data" / "processed" / "matches_clean.csv"
LEDGER_FILE = PROJECT_ROOT / "predictions" / "2026_27_ledger.csv"

API_URL = "https://api.football-data.org/v4/competitions/PPL/matches"
MODEL_VERSION = "v1.0"
LOCAL_TIMEZONE = "Europe/Lisbon"

# football-data.org name -> name in matches_clean.csv.
# Some teams have two spellings, in case the API uses the other one.
API_TO_CSV_TEAM = {
    "FC Porto": "Porto",
    "Sport Lisboa e Benfica": "Benfica",
    "SL Benfica": "Benfica",
    "Sporting Clube de Portugal": "Sporting",
    "Sporting CP": "Sporting",
    "Sporting Clube de Braga": "Sp Braga",
    "SC Braga": "Sp Braga",
    "Vitória SC": "Guimaraes",
    "Vitória Guimarães": "Guimaraes",
    "FC Famalicão": "Famalicao",
    "CF Estrela da Amadora": "Estrela",
    "Estrela da Amadora": "Estrela",
    "Académico de Viseu FC": "Academico Viseu",
    "Académico de Viseu": "Academico Viseu",
    "Académico Viseu FC": "Academico Viseu",
    "CS Marítimo": "Maritimo",
    "CD Nacional": "Nacional",
    "CD Santa Clara": "Santa Clara",
    "Gil Vicente FC": "Gil Vicente",
    "FC Arouca": "Arouca",
    "FC Alverca": "Alverca",
    "Moreirense FC": "Moreirense",
    "Rio Ave FC": "Rio Ave",
    "Casa Pia AC": "Casa Pia",
    "GD Estoril Praia": "Estoril",
}


# --- Fixtures ----------------------------------------------------------------

def fetch_season() -> list[dict]:
    """Download every match of the current season (one API request)."""
    load_dotenv(PROJECT_ROOT / ".env")
    token = os.getenv("FOOTBALL_DATA_API_TOKEN")
    if not token:
        raise SystemExit(
            "No token found. Add this line to the .env file in the project folder:\n"
            "FOOTBALL_DATA_API_TOKEN=your_token_here"
        )

    response = requests.get(API_URL, headers={"X-Auth-Token": token}, timeout=30)
    if response.status_code in (400, 401, 403):
        raise SystemExit(f"The API refused the token (HTTP {response.status_code}).")
    if response.status_code == 429:
        raise SystemExit("Too many API requests. Wait a minute and try again.")
    response.raise_for_status()
    return response.json()["matches"]


def build_fixtures(api_matches: list[dict], known_teams: set[str]) -> pd.DataFrame:
    """Turn the API's nested JSON into a flat table with our team names."""
    fixtures = pd.DataFrame({
        "match_id": match["id"],
        "matchday": match["matchday"],
        "status": match["status"],
        "kickoff_utc": match["utcDate"],
        "api_home": match["homeTeam"]["name"],
        "api_away": match["awayTeam"]["name"],
        "home_goals": match.get("score", {}).get("fullTime", {}).get("home"),
        "away_goals": match.get("score", {}).get("fullTime", {}).get("away"),
    } for match in api_matches)

    # Check the whole season, so one run reveals every missing name.
    api_names = set(fixtures["api_home"]) | set(fixtures["api_away"])
    unmapped = sorted(str(name) for name in api_names if name not in API_TO_CSV_TEAM)
    if unmapped:
        lines = "\n".join(f'    "{name}": "???",' for name in unmapped)
        raise SystemExit(
            "These teams are missing from API_TO_CSV_TEAM. Add them with their "
            f"name from matches_clean.csv:\n{lines}"
        )

    # A typo on the right-hand side would silently get average ratings.
    unknown = {API_TO_CSV_TEAM[name] for name in api_names} - known_teams
    if unknown:
        raise SystemExit(f"Not found in matches_clean.csv: {sorted(unknown)}")

    fixtures["home_team"] = fixtures["api_home"].map(API_TO_CSV_TEAM)
    fixtures["away_team"] = fixtures["api_away"].map(API_TO_CSV_TEAM)
    fixtures["kickoff_utc"] = pd.to_datetime(fixtures["kickoff_utc"], utc=True)

    # The model works with Portuguese calendar days, without a clock time.
    local = fixtures["kickoff_utc"].dt.tz_convert(LOCAL_TIMEZONE)
    fixtures["date"] = local.dt.tz_localize(None).dt.normalize()
    return fixtures


def patch_recent_results(
    matches: pd.DataFrame, fixtures: pd.DataFrame
) -> pd.DataFrame:
    """Append finished API matches missing from matches_clean.csv (in memory only)."""
    current_season = matches["Season"].iloc[-1]
    this_season = matches[matches["Season"] == current_season]
    in_csv = set(zip(this_season["HomeTeam"], this_season["AwayTeam"]))

    finished = fixtures[
        (fixtures["status"] == "FINISHED")
        & fixtures["home_goals"].notna()
        & fixtures["away_goals"].notna()
    ]

    extra_rows = []
    for m in finished.itertuples():
        if (m.home_team, m.away_team) not in in_csv:
            extra_rows.append({
                "Season": current_season,
                "Date": m.date,
                "HomeTeam": m.home_team,
                "AwayTeam": m.away_team,
                "FTHG": int(m.home_goals),
                "FTAG": int(m.away_goals),
            })

    if not extra_rows:
        return matches

    print(f"\nPatched {len(extra_rows)} recent finished match(es) from the API:")
    for row in extra_rows:
        print(
            f"  {row['Date']:%Y-%m-%d}  {row['HomeTeam']} "
            f"{row['FTHG']}-{row['FTAG']} {row['AwayTeam']}"
        )

    patched = pd.concat([matches, pd.DataFrame(extra_rows)], ignore_index=True)
    patched["Date"] = pd.to_datetime(patched["Date"])
    return patched.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)


def select_upcoming(
    fixtures: pd.DataFrame, now: pd.Timestamp, days: int | None
) -> pd.DataFrame:
    """Keep matches that haven't kicked off: next matchday, or next N days."""
    # Checking the clock too means a prediction never changes after kick-off.
    is_open = fixtures["status"].isin(["SCHEDULED", "TIMED"])
    upcoming = fixtures[is_open & (fixtures["kickoff_utc"] > now)]
    upcoming = upcoming.sort_values(["kickoff_utc", "match_id"])
    if upcoming.empty:
        return upcoming

    if days is not None:
        return upcoming[upcoming["kickoff_utc"] <= now + pd.Timedelta(days=days)]
    return upcoming[upcoming["matchday"] == upcoming["matchday"].iloc[0]]


# --- Predictions -------------------------------------------------------------

def predict_fixtures(upcoming: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Predict each fixture with the same recipe as the backtest."""
    predicted_at = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []

    for match_date, todays_fixtures in upcoming.groupby("date"):
        history = matches[matches["Date"] < match_date]
        model = PoissonModel().fit(history, reference_date=match_date)

        for fixture in todays_fixtures.itertuples():
            result = model.predict_match(fixture.home_team, fixture.away_team)
            row = {
                "match_id": fixture.match_id,
                "model_version": MODEL_VERSION,
                "predicted_at_utc": predicted_at,
                "matchday": fixture.matchday,
                "kickoff_utc": fixture.kickoff_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "status": fixture.status,
                "home_team": fixture.home_team,
                "away_team": fixture.away_team,
            }
            for key in ["lambda_home", "lambda_away", "p_home", "p_draw", "p_away"]:
                row[key] = round(result[key], 4)

            # Goals get separate columns because Excel turns "2-1" into a date.
            for rank, (home, away, prob) in enumerate(result["top_scores"], start=1):
                row[f"score{rank}_home"] = home
                row[f"score{rank}_away"] = away
                row[f"score{rank}_prob"] = round(prob, 4)
            rows.append(row)

    return pd.DataFrame(rows)


def update_ledger(new: pd.DataFrame, path: Path) -> None:
    """Add new predictions, replacing earlier ones for the same match."""
    new = new.astype(str)
    if path.exists():
        # Reading as text keeps old rows exactly as they were written.
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        ledger = pd.concat([old, new], ignore_index=True)
    else:
        ledger = new

    # Same match and model version: keep only the newest prediction.
    ledger = ledger.drop_duplicates(["match_id", "model_version"], keep="last")
    ledger = ledger.sort_values(["kickoff_utc", "match_id", "model_version"])

    path.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(path, index=False)
    print(f"\nLedger: {len(new)} predictions saved, {len(ledger)} in total")
    print(f"  {path.relative_to(PROJECT_ROOT)}")


def print_predictions(predictions: pd.DataFrame) -> None:
    kickoff = pd.to_datetime(predictions["kickoff_utc"], utc=True)
    table = pd.DataFrame({
        "Date": kickoff.dt.tz_convert(LOCAL_TIMEZONE).dt.strftime("%a %d %b %H:%M"),
        "Matchup": predictions["home_team"] + " vs " + predictions["away_team"],
        "Exp. goals": [
            f"{home:.2f} - {away:.2f}"
            for home, away in zip(predictions["lambda_home"], predictions["lambda_away"])
        ],
        "Home": predictions["p_home"].map("{:.1%}".format),
        "Draw": predictions["p_draw"].map("{:.1%}".format),
        "Away": predictions["p_away"].map("{:.1%}".format),
        "Top score": [
            f"{home}-{away} ({prob:.1%})"
            for home, away, prob in zip(
                predictions["score1_home"],
                predictions["score1_away"],
                predictions["score1_prob"],
            )
        ],
    })
    print("\n" + table.to_string(index=False))


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict upcoming Liga Portugal matches.")
    parser.add_argument(
        "--days", type=positive_int, help="predict the next N days, not the next matchday"
    )
    args = parser.parse_args()

    matches = pd.read_csv(MATCHES_FILE, parse_dates=["Date"])
    known_teams = set(matches["HomeTeam"]) | set(matches["AwayTeam"])

    fixtures = build_fixtures(fetch_season(), known_teams)
    matches = patch_recent_results(matches, fixtures)

    upcoming = select_upcoming(fixtures, pd.Timestamp.now(tz="UTC"), args.days)
    if upcoming.empty:
        print("\nNo upcoming matches found. Try a longer period, e.g. --days 30.")
        return

    predictions = predict_fixtures(upcoming, matches)
    print_predictions(predictions)
    update_ledger(predictions, LEDGER_FILE)


if __name__ == "__main__":
    main()