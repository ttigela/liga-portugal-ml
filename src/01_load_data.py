"""Step 1: turn the raw Liga Portugal CSVs into one clean dataset.

Run from anywhere with:  python src/01_load_data.py
"""

from pathlib import Path

import pandas as pd

# This file is in src/, so its parent's parent is the project folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "Stats 10 seasons"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "matches_clean.csv"

CORE_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
SHOT_COLUMNS = ["HS", "AS", "HST", "AST"]
ODDS_COLUMNS = [
    "B365H", "B365D", "B365A",
    "AvgH", "AvgD", "AvgA",        # market average, 2019-20 onwards
    "BbAvH", "BbAvD", "BbAvA",     # market average, up to 2018-19
]
WANTED_COLUMNS = CORE_COLUMNS + SHOT_COLUMNS + ODDS_COLUMNS

# Name in the CSVs -> name we want. Add a line here to rename another team.
# AVS and Aves stay separate: AVS is a different club, founded in 2023.
TEAM_NAMES = {
    "Sp Lisbon": "Sporting",
}


def season_label(dates: pd.Series) -> str:
    """Name a season from its first match, e.g. 2016-08-12 -> '2016-17'."""
    start_year = dates.min().year
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def load_season(path: Path) -> pd.DataFrame:
    """Read one CSV, keep the columns we want and add its season."""
    # Some files start with an invisible marker (BOM); utf-8-sig removes it.
    raw = pd.read_csv(path, encoding="utf-8-sig")

    # Older files lack some columns, so select only those that exist.
    available = [col for col in WANTED_COLUMNS if col in raw.columns]
    df = raw[available].copy()

    # 'mixed' works out the format of each date separately (16 or 2016).
    # dayfirst=True makes 08/09 mean 8 September, not 9 August.
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")

    # Filenames like 'P1 (3).csv' don't name the season, so use the dates.
    df.insert(0, "Season", season_label(df["Date"]))
    return df


def load_all_seasons(folder: Path) -> pd.DataFrame:
    """Load every CSV in the folder and stack them into one table."""
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {folder}")

    seasons = []
    for path in files:
        df = load_season(path)
        print(f"  {path.name:<12} -> {df['Season'].iloc[0]}  ({len(df)} rows)")
        seasons.append(df)

    # concat matches columns by name. If a season lacks one, it gets NaN.
    return pd.concat(seasons, ignore_index=True)


def rename_teams(df: pd.DataFrame) -> pd.DataFrame:
    """Apply TEAM_NAMES to both team columns."""
    # replace() changes only exact matches and leaves other names alone.
    teams = ["HomeTeam", "AwayTeam"]
    df[teams] = df[teams].replace(TEAM_NAMES)
    return df


def clean_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Drop unusable rows, then put matches in time order."""
    return (
        df.dropna(subset=["HomeTeam", "FTHG"])
        # HomeTeam breaks ties, so the order is the same on every run.
        .sort_values(["Date", "HomeTeam"])
        # Renumber the rows 0, 1, 2... after dropping and sorting.
        .reset_index(drop=True)
        # Goals are whole numbers: 2, not 2.0.
        .astype({"FTHG": int, "FTAG": int})
        # Fixed column order, whichever file was read first.
        [["Season"] + WANTED_COLUMNS]
    )


def print_summary(df: pd.DataFrame) -> None:
    """Print the checks to read before trusting the data."""
    print(f"\nTotal matches: {len(df)}")
    print(f"Date range:    {df['Date'].min():%Y-%m-%d} to {df['Date'].max():%Y-%m-%d}")

    print("\nMatches per season:")
    print(df["Season"].value_counts().sort_index().to_string())

    # isna() marks each cell True/False; sum() counts the Trues per column.
    print("\nMissing values in core columns:")
    print(df[CORE_COLUMNS].isna().sum().to_string())

    # Check both columns, in case a name is misspelled in only one of them.
    teams = sorted(set(df["HomeTeam"]) | set(df["AwayTeam"]))
    print(f"\nUnique teams ({len(teams)}):")
    for team in teams:
        print(f"  {team}")


def save_matches(df: pd.DataFrame, path: Path) -> None:
    """Save the table, creating data/processed/ if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # index=False leaves out the row numbers.
    df.to_csv(path, index=False)
    print(f"\nSaved to {path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    print("Loading seasons:")
    matches = clean_matches(rename_teams(load_all_seasons(RAW_DIR)))
    print_summary(matches)
    save_matches(matches, OUTPUT_FILE)


if __name__ == "__main__":
    main()
