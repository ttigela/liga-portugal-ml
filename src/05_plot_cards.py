"""Step 5: turn upcoming predictions into 1080x1920 cards for Reels/TikTok/Shorts.

Run with:  python src/05_plot_cards.py   (after 04_predict_upcoming.py)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files, without opening windows

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

# --- Edit these --------------------------------------------------------------

FOOTER_TAG = "@tiago.py"

BACKGROUND = "#0E0E11"
TEXT = "#F4F4F5"
MUTED = "#71717A"
ACCENT = "#10B981"
TRACK = "#1C1C21"      # empty part of the bars
BAR_OTHER = "#3F3F46"  # bars of the outcomes that aren't the favourite

# The first font installed on this computer is used.
FONTS = ["Inter", "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]

# Names as Portuguese fans write them. Teams not listed keep their CSV name.
DISPLAY_NAMES = {
    "Sp Braga": "SC Braga",
    "Guimaraes": "Vitória SC",
    "Famalicao": "Famalicão",
    "Maritimo": "Marítimo",
    "Academico Viseu": "Académico de Viseu",
    "Estrela": "Estrela da Amadora",
}

# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEDGER_FILE = PROJECT_ROOT / "predictions" / "2026_27_ledger.csv"
CHARTS_DIR = PROJECT_ROOT / "charts"
LOCAL_TIMEZONE = "Europe/Lisbon"

WIDTH, HEIGHT, DPI = 1080, 1920, 100
LEFT, RIGHT = 100, 980  # side margins, in pixels

WEEKDAYS = ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"]
MONTHS = ["jan", "fev", "mar", "abr", "mai", "jun",
          "jul", "ago", "set", "out", "nov", "dez"]


# --- Data --------------------------------------------------------------------

def load_upcoming(path: Path) -> pd.DataFrame:
    """Read the ledger and keep the newest prediction of each future match."""
    if not path.exists():
        raise SystemExit("No ledger yet. Run 04_predict_upcoming.py first.")
    ledger = pd.read_csv(path)
    ledger["kickoff_utc"] = pd.to_datetime(ledger["kickoff_utc"], utc=True)

    upcoming = ledger[ledger["kickoff_utc"] > pd.Timestamp.now(tz="UTC")]
    newest = upcoming.sort_values("predicted_at_utc").drop_duplicates(
        "match_id", keep="last"
    )
    return newest.sort_values(["kickoff_utc", "match_id"])


def percent(value: float) -> str:
    """0.424 -> '42,4%', with a Portuguese decimal comma."""
    return f"{value:.1%}".replace(".", ",")


def decimal(value: float) -> str:
    return f"{value:.2f}".replace(".", ",")


def match_info(match) -> str:
    """Build a line such as 'Jornada 17  •  sáb, 3 jan  •  20:30'."""
    local = match.kickoff_utc.tz_convert(LOCAL_TIMEZONE)
    day = f"{WEEKDAYS[local.weekday()]}, {local.day} {MONTHS[local.month - 1]}"
    parts = [f"Jornada {match.matchday}", day]
    if match.status == "TIMED":  # SCHEDULED means the time isn't confirmed
        parts.append(f"{local:%H:%M}")
    return "  •  ".join(parts)


# --- Drawing -----------------------------------------------------------------

def pick_font() -> str:
    installed = {font.name for font in font_manager.fontManager.ttflist}
    return next(font for font in FONTS if font in installed)


def new_canvas():
    """Create a canvas where 1 unit = 1 pixel and y grows downwards."""
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=BACKGROUND)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(HEIGHT, 0)
    ax.axis("off")
    return fig, ax


def draw_text(ax, x, y, text, size, color=TEXT, weight="normal", align="left",
              max_width=None):
    """Write text with its size in pixels, shrinking it to fit max_width."""
    # Fonts use points: 72 per inch, while our canvas has DPI pixels per inch.
    label = ax.text(x, y, text, fontsize=size * 72 / DPI, color=color,
                    weight=weight, ha=align, va="center", parse_math=False)
    if max_width:
        width = label.get_window_extent(ax.figure.canvas.get_renderer()).width
        if width > max_width:
            label.set_fontsize(label.get_fontsize() * max_width / width)


def draw_bar(ax, y, share, color, height=26):
    """Draw a rounded bar filled up to `share` (0 to 1)."""
    for width, fill in [(RIGHT - LEFT, TRACK), ((RIGHT - LEFT) * share, color)]:
        width = max(width, height)  # keeps the rounded ends intact
        ax.add_patch(FancyBboxPatch(
            (LEFT, y), width, height,
            boxstyle=f"round,pad=0,rounding_size={height / 2}",
            facecolor=fill, edgecolor="none",
        ))


def draw_card(match):
    fig, ax = new_canvas()
    full_width = RIGHT - LEFT
    home = DISPLAY_NAMES.get(match.home_team, match.home_team)
    away = DISPLAY_NAMES.get(match.away_team, match.away_team)

    # Everything stays between y=250 and y=1500, clear of most app buttons.
    draw_text(ax, LEFT, 270, f"LIGA PORTUGAL • MODELO {match.model_version}", 34,
              MUTED, "bold")
    draw_text(ax, LEFT, 325, match_info(match), 32, MUTED)

    draw_text(ax, LEFT, 460, home, 112, weight="bold", max_width=full_width)
    draw_text(ax, LEFT, 555, "vs", 44, MUTED)
    draw_text(ax, LEFT, 655, away, 112, weight="bold", max_width=full_width)

    # Probability bars. Only the most likely outcome gets the accent colour.
    outcomes = [("Casa", match.p_home), ("Empate", match.p_draw), ("Fora", match.p_away)]
    favourite = max(prob for _, prob in outcomes)
    for i, (label, prob) in enumerate(outcomes):
        y = 830 + i * 135
        is_top = prob == favourite
        draw_text(ax, LEFT, y, label, 40, TEXT if is_top else MUTED,
                  "bold" if is_top else "normal")
        draw_text(ax, RIGHT, y, percent(prob), 52, ACCENT if is_top else TEXT,
                  "bold", align="right")
        draw_bar(ax, y + 38, prob, ACCENT if is_top else BAR_OTHER)

    # Bottom row: expected goals on the left, likely scores on the right.
    middle = 560
    draw_text(ax, LEFT, 1270, "GOLOS ESPERADOS", 27, MUTED, "bold")
    draw_text(ax, LEFT, 1340,
              f"{decimal(match.lambda_home)} – {decimal(match.lambda_away)}", 60,
              weight="bold", max_width=middle - LEFT - 40)
    draw_text(ax, LEFT, 1402, "xG Poisson", 28, MUTED)

    draw_text(ax, middle, 1270, "RESULTADOS PROVÁVEIS", 27, MUTED, "bold",
              max_width=RIGHT - middle)
    scores = [
        (match.score1_home, match.score1_away, match.score1_prob),
        (match.score2_home, match.score2_away, match.score2_prob),
    ]
    for i, (home_goals, away_goals, prob) in enumerate(scores):
        y = 1335 + i * 66
        draw_text(ax, middle, y, f"{home_goals}–{away_goals}", 50, weight="bold")
        draw_text(ax, RIGHT, y, percent(prob), 40, MUTED, align="right")

    draw_text(ax, LEFT, 1495, FOOTER_TAG, 30, MUTED)
    return fig


def save_card(match) -> Path:
    local = match.kickoff_utc.tz_convert(LOCAL_TIMEZONE)
    name = f"{local:%Y-%m-%d}_{match.home_team}_vs_{match.away_team}.png"
    path = CHARTS_DIR / name.replace(" ", "_")
    fig = draw_card(match)
    fig.savefig(path, dpi=DPI, facecolor=BACKGROUND)
    plt.close(fig)  # free the memory before the next card
    return path


def main() -> None:
    upcoming = load_upcoming(LEDGER_FILE)
    if upcoming.empty:
        raise SystemExit("No upcoming predictions. Run 04_predict_upcoming.py first.")

    plt.rcParams["font.family"] = pick_font()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    for match in upcoming.itertuples():
        print(f"Saved {save_card(match).relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
