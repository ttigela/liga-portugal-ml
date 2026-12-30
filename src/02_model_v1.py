"""Step 2: Poisson goal model (V1.0).

Run the demo with:  python src/02_model_v1.py

Python can't `import` a filename that starts with a number, so in
03_backtest.py load the class like this:

    from importlib import import_module
    PoissonModel = import_module("02_model_v1").PoissonModel
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MATCHES_FILE = PROJECT_ROOT / "data" / "processed" / "matches_clean.csv"

# The only columns the model may look at: no shots, odds or FTR.
MODEL_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]

# A rating of 1.0 means "exactly league average".
AVERAGE_RATING = 1.0


def time_weights(
    dates: pd.Series, reference_date: pd.Timestamp, half_life_days: float
) -> pd.Series:
    """Weight each match by age: 1.0 today, 0.5 after one half-life."""
    age_in_days = (reference_date - dates).dt.days
    return 0.5 ** (age_in_days / half_life_days)


def shrunk_ratings(
    teams: pd.Series,
    relative_goals: pd.Series,
    weights: pd.Series,
    prior_matches: float,
) -> pd.Series:
    """Weighted average of relative_goals per team, pulled towards 1.0.

    relative_goals is goals / league average, so 1.5 means 50% more.
    """
    goals = (weights * relative_goals).groupby(teams).sum()
    games = weights.groupby(teams).sum()
    # Add `prior_matches` imaginary games in which the team was average.
    return (goals + prior_matches * AVERAGE_RATING) / (games + prior_matches)


class PoissonModel:
    """Predicts football matches from attack and defense ratings.

    Attack:  above 1.0 is good (scores more than average).
    Defense: below 1.0 is good (concedes less than average).
    """

    def fit(
        self,
        train_df: pd.DataFrame,
        reference_date=None,
        half_life_days: float = 365,
        prior_matches: float = 5,
    ) -> "PoissonModel":
        """Learn league averages and team ratings from train_df only.

        reference_date is the day being predicted, so every training match
        must be from before it. If None, use the last date in train_df.
        """
        matches = train_df[MODEL_COLUMNS]
        if matches.empty:
            raise ValueError("train_df has no matches to learn from.")

        last_match = matches["Date"].max()
        if reference_date is None:
            reference_date = last_match
        else:
            reference_date = pd.Timestamp(reference_date)
            if last_match >= reference_date:
                raise ValueError(
                    f"Data leakage: train_df goes up to {last_match:%Y-%m-%d}, "
                    f"but reference_date is {reference_date:%Y-%m-%d}."
                )

        weights = time_weights(matches["Date"], reference_date, half_life_days)

        # Recent matches count more in the league averages too.
        self.avg_home_goals = np.average(matches["FTHG"], weights=weights)
        self.avg_away_goals = np.average(matches["FTAG"], weights=weights)

        # Goals compared with what an average team gets in the same situation.
        home_relative = matches["FTHG"] / self.avg_home_goals
        away_relative = matches["FTAG"] / self.avg_away_goals

        home, away = matches["HomeTeam"], matches["AwayTeam"]
        self.ratings = pd.DataFrame({
            "attack_home": shrunk_ratings(home, home_relative, weights, prior_matches),
            "defense_home": shrunk_ratings(home, away_relative, weights, prior_matches),
            "attack_away": shrunk_ratings(away, away_relative, weights, prior_matches),
            "defense_away": shrunk_ratings(away, home_relative, weights, prior_matches),
        }).fillna(AVERAGE_RATING)  # e.g. a team with no away games yet

        self.reference_date = reference_date
        return self

    def team_ratings(self, team: str) -> pd.Series:
        """Return a team's four ratings, or league average if it's unknown."""
        if team in self.ratings.index:
            return self.ratings.loc[team]
        warnings.warn(f"'{team}' is not in the training data: using league average.")
        return pd.Series(AVERAGE_RATING, index=self.ratings.columns)

    def predict_match(
        self, home_team: str, away_team: str, max_goals: int = 8
    ) -> dict:
        """Return expected goals, win/draw/loss chances and likely scores."""
        home = self.team_ratings(home_team)
        away = self.team_ratings(away_team)

        # league average x scoring team's attack x other team's defense
        lambda_home = self.avg_home_goals * home["attack_home"] * away["defense_away"]
        lambda_away = self.avg_away_goals * away["attack_away"] * home["defense_home"]

        # Chance of each team scoring 0, 1, ..., max_goals.
        goals = np.arange(max_goals + 1)
        home_probs = poisson.pmf(goals, lambda_home)
        away_probs = poisson.pmf(goals, lambda_away)

        # score_probs[i, j] = chance the match ends i-j.
        score_probs = np.outer(home_probs, away_probs)
        # Share out the tiny chance of more than max_goals, so it sums to 1.
        score_probs /= score_probs.sum()

        # The three highest cells in the grid, best first.
        best = np.argsort(score_probs, axis=None)[::-1][:3]
        rows, cols = np.unravel_index(best, score_probs.shape)

        return {
            "lambda_home": float(lambda_home),
            "lambda_away": float(lambda_away),
            "p_home": float(np.tril(score_probs, k=-1).sum()),  # i > j
            "p_draw": float(np.trace(score_probs)),             # i = j
            "p_away": float(np.triu(score_probs, k=1).sum()),   # i < j
            "top_scores": [
                (int(i), int(j), float(score_probs[i, j])) for i, j in zip(rows, cols)
            ],
        }


def print_prediction(model: PoissonModel, home_team: str, away_team: str) -> None:
    result = model.predict_match(home_team, away_team)
    scores = ", ".join(f"{i}-{j} ({p:.1%})" for i, j, p in result["top_scores"])
    print(f"\n{home_team} vs {away_team}")
    print(f"  Expected goals: {result['lambda_home']:.2f} - {result['lambda_away']:.2f}")
    print(
        f"  Home {result['p_home']:.1%} | Draw {result['p_draw']:.1%} "
        f"| Away {result['p_away']:.1%}"
    )
    print(f"  Likely scores:  {scores}")


def print_top_ratings(model: PoissonModel, n: int = 5) -> None:
    """Print the best teams, averaging their home and away ratings."""
    ratings = model.ratings
    attack = ratings[["attack_home", "attack_away"]].mean(axis=1)
    defense = ratings[["defense_home", "defense_away"]].mean(axis=1)

    print(f"\nTop {n} attacks (higher is better):")
    print(attack.nlargest(n).round(2).to_string(header=False))
    print(f"\nTop {n} defenses (lower is better):")
    print(defense.nsmallest(n).round(2).to_string(header=False))


def main() -> None:
    matches = pd.read_csv(MATCHES_FILE, parse_dates=["Date"])
    model = PoissonModel().fit(matches)

    print(f"Trained on {len(matches)} matches up to {model.reference_date:%Y-%m-%d}")
    print(
        f"League average goals: {model.avg_home_goals:.2f} home, "
        f"{model.avg_away_goals:.2f} away"
    )

    print_prediction(model, "Porto", "Benfica")
    print_prediction(model, "Sporting", "Sp Braga")
    print_prediction(model, "Arouca", "Academico Viseu")
    print_top_ratings(model)


if __name__ == "__main__":
    main()
