"""Step 6: render episode 1 as a vertical video for Reels, TikTok and Shorts.

Install:  pip install moviepy==2.2.1 pillow==11.3.0
Run with: python src/06_make_episode1.py

The voice comes only from the 7 recordings in AUDIO_DIR. Nothing here can
generate speech: if a recording is missing, the script stops.

Every number comes from the project files. If a sentence in the script stops
being true, for example after a new backtest, the render stops and says why.
"""

import math
import re
import subprocess
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pandas as pd
from matplotlib import font_manager
from moviepy import AudioArrayClip, VideoClip, concatenate_videoclips
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# =============================================================================
# EDIT THESE
# =============================================================================

HANDLE = "@tiago.py"

# One recording per scene. Only the number in each filename matters, so
# "1.mp3", "scene 1.mp3" and "cena_01.wav" all mean Scene 1.
AUDIO_DIR = PROJECT_ROOT / "Audios IA" / "video_1"
PAUSE = 0.20  # seconds of silence after each scene

# Optional music. If the file doesn't exist, it is skipped.
BG_MUSIC_PATH = PROJECT_ROOT / "audio" / "bg_music.mp3"
MUSIC_VOLUME = 0.12
SFX_VOLUME = 0.17  # compared with the voice

# What the recordings say, one entry per scene, used for the captions. If you
# record a scene again with different words, change its text here too.
# "|" splits the captions, and {names} are filled with real numbers.
NARRATION = [
    "Criei um modelo em Python|com {seasons} épocas|da Liga Portugal.|"
    "O maior erro dele|em {eval_seasons} épocas?|Deu apenas {miss}|"
    "ao Santa Clara|em Alvalade.",

    "Este sábado,|eles voltam a jogar.",

    "Esta é a versão {v10}:|uma distribuição de {poisson}|testada em mais|"
    "de mil jogos reais.|Acertou {v1_acc}|dos resultados —|a menos de dois|"
    "pontos percentuais|da média do mercado.",

    "Para a Jornada {matchday},|o código continua teimoso:|"
    "dá {sporting_home} ao Sporting|e apenas {sporting_away}|ao Santa Clara.",

    "No jogo grande em Braga,|o algoritmo mete o Porto|como favorito fora|"
    "com {porto_away},|contra {braga_home} do Braga —|"
    "mesmo apontando o {braga_porto_top_score}|como resultado exato|mais provável.",

    "E a previsão|mais arriscada?|No dérbi do Minho,|dá {fama_home} ao Famalicão|"
    "contra apenas {fama_away}|do Vitória.|Os {games} jogos|já estão no GitHub|"
    "com hora registada|antes do apito inicial.",

    "Onde é que o código|vai falhar primeiro?|Deixa nos comentários.|"
    "No fim da jornada|volto para mostrar|a precisão real|"
    "e lançar a versão {v11}.",
]

# When each caption above starts, measured in the current recordings.
# Scene number: (recording's length without silence, [start of each caption]).
# If you replace a recording, its length changes, so its line here is ignored
# and the times are estimated from the new audio instead.
MEASURED_STARTS = {
    1: (7.96, [0, 1.52, 2.49, 3.31, 3.98, 4.96, 6.51, 7.23]),
    2: (2.22, [0, 0.85]),
    3: (12.61, [0, 2.35, 3.69, 4.84, 6.49, 8.97, 9.95, 10.64, 11.48]),
    4: (6.85, [0, 1.05, 2.32, 4.74, 6.03]),
    5: (12.33, [0, 1.34, 3.13, 4.08, 6.31, 8.63, 10.13, 11.48]),
    6: (12.89, [0, 0.95, 2.04, 2.93, 5.61, 7.75, 8.44, 9.20, 10.17, 11.37]),
    7: (7.53, [0, 0.57, 1.44, 2.58, 3.25, 4.05, 5.39]),
}


# =============================================================================
# SETTINGS
# =============================================================================

LEDGER_FILE = PROJECT_ROOT / "predictions" / "2026_27_ledger.csv"
BACKTEST_FILE = PROJECT_ROOT / "data" / "processed" / "backtest_v1.csv"
MATCHES_FILE = PROJECT_ROOT / "data" / "processed" / "matches_clean.csv"
MODEL_FILE = PROJECT_ROOT / "src" / "02_model_v1.py"
CHARTS_DIR = PROJECT_ROOT / "charts"
OUTPUT_FILE = PROJECT_ROOT / "videos" / "episodio_01.mp4"

WIDTH, HEIGHT, FPS = 1080, 1920, 30
SAMPLE_RATE = 44100
AUDIO_TYPES = {".mp3", ".wav", ".m4a"}
LOCAL_TIMEZONE = "Europe/Lisbon"

# Same colours as 05_plot_cards.py.
BACKGROUND = "#0E0E11"
TEXT = "#F4F4F5"
MUTED = "#71717A"
ACCENT = "#10B981"
ALERT = "#EF4444"
TRACK = "#1C1C21"
PANEL = "#141418"  # boxes, slightly lighter than the background

FONTS = ["Inter", "Segoe UI", "Arial", "DejaVu Sans"]
MONO_FONTS = ["Cascadia Mono", "Consolas", "DejaVu Sans Mono"]

# Safe zone: app buttons never cover this area.
LEFT, RIGHT, TOP, BOTTOM = 80, 930, 220, 1500
CENTER_X = (LEFT + RIGHT) / 2
CENTER_Y = (TOP + BOTTOM) / 2
CAPTION_Y = 1580

# Panels start a little narrower, so they stay in the safe zone while zooming.
PANEL_LEFT, PANEL_RIGHT = LEFT + 18, RIGHT - 18

MONTHS = ["JAN", "FEV", "MAR", "ABR", "MAI", "JUN",
          "JUL", "AGO", "SET", "OUT", "NOV", "DEZ"]
WEEKDAYS = ["SEG", "TER", "QUA", "QUI", "SEX", "SÁB", "DOM"]
NUMBER_WORDS = ["zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete",
                "oito", "nove", "dez", "onze", "doze", "treze", "catorze", "quinze",
                "dezasseis", "dezassete", "dezoito", "dezanove"]
TENS = ["", "", "vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta",
        "oitenta", "noventa"]


# =============================================================================
# 1. DATA
# =============================================================================

def percent(value: float) -> str:
    """0.6543 -> '65,4%', rounded exactly like the cards."""
    return f"{value:.1%}".replace(".", ",")


def in_words(number: int) -> str:
    """54 -> 'cinquenta e quatro' (0 to 99)"""
    if number < 20:
        return NUMBER_WORDS[number]
    tens, units = divmod(number, 10)
    return TENS[tens] + (f" e {NUMBER_WORDS[units]}" if units else "")


def percent_in_words(value: float) -> str:
    """0.545 -> 'cinquenta e quatro vírgula cinco por cento'"""
    whole, decimal = percent(value).rstrip("%").split(",")
    words = in_words(int(whole))
    if decimal != "0":
        words += f" vírgula {in_words(int(decimal))}"
    return f"{words} por cento"


def thousands(value: float) -> str:
    """1056 -> '1.056'"""
    return f"{value:,.0f}".replace(",", ".")


def get_prediction(ledger: pd.DataFrame, home: str, away: str) -> pd.Series:
    found = ledger[(ledger["home_team"] == home) & (ledger["away_team"] == away)]
    if found.empty:
        raise SystemExit(f"{home} vs {away} is not in the ledger. Run 04 first.")
    return found.iloc[-1]


def load_card(match: pd.Series) -> Image.Image:
    local = match["kickoff_utc"].tz_convert(LOCAL_TIMEZONE)
    name = f"{local:%Y-%m-%d}_{match['home_team']}_vs_{match['away_team']}.png"
    path = CHARTS_DIR / name.replace(" ", "_")
    if not path.exists():
        raise SystemExit(f"Card not found: {path.name}. Run 05_plot_cards.py first.")
    if path.stat().st_mtime < LEDGER_FILE.stat().st_mtime:
        print(f"  WARNING: {path.name} is older than the ledger. Run 05 again.")
    return Image.open(path).convert("RGB")


def run_git(*args: str) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, encoding="utf-8")
    except FileNotFoundError:
        return None


def ledger_commit() -> dict | None:
    """Find the pushed commit that holds the ledger, so Scene 6 shows real proof.

    @{upstream} is GitHub's copy of the branch, as of the last push or fetch.
    """
    path = LEDGER_FILE.relative_to(PROJECT_ROOT).as_posix()
    log = run_git("log", "-1", "--format=%h|%cI", "@{upstream}", "--", path)
    if log is None or log.returncode != 0 or not log.stdout.strip():
        return None

    if run_git("diff", "--quiet", "@{upstream}", "--", path).returncode != 0:
        raise SystemExit(
            "Scene 6 says these predictions are on GitHub, but the ledger has changed "
            "since your last push. Commit and push it, then run this again."
        )
    commit_hash, date = log.stdout.strip().split("|")
    return {"hash": commit_hash, "time": pd.Timestamp(date).tz_convert("UTC")}


def load_data() -> dict:
    """Read every number and image that the video shows."""
    ledger = pd.read_csv(LEDGER_FILE)
    ledger["kickoff_utc"] = pd.to_datetime(ledger["kickoff_utc"], utc=True)
    ledger = ledger.sort_values("predicted_at_utc").drop_duplicates(
        "match_id", keep="last"
    )
    backtest = pd.read_csv(BACKTEST_FILE)
    miss = backtest.loc[backtest["v1_log_loss"].idxmax()]
    sporting = get_prediction(ledger, "Sporting", "Santa Clara")
    braga = get_prediction(ledger, "Sp Braga", "Porto")
    fama = get_prediction(ledger, "Famalicao", "Guimaraes")

    return {
        "sporting": sporting,
        "braga": braga,
        "fama": fama,
        "sporting_card": load_card(sporting),
        "braga_card": load_card(braga),
        "fama_card": load_card(fama),
        "matchday": int(sporting["matchday"]),
        "round": ledger[ledger["matchday"] == sporting["matchday"]],
        "seasons": pd.read_csv(MATCHES_FILE)["Season"].nunique(),
        "eval_seasons": sorted(backtest["Season"].unique()),
        "tested": len(backtest),
        "v1_acc": backtest["v1_correct"].mean(),
        "market_acc": backtest["market_correct"].mean(),
        "miss": miss,
        "miss_prob": miss[{"H": "p_home", "D": "p_draw", "A": "p_away"}[miss["FTR"]]],
        "commit": ledger_commit(),
    }


def check_claims(data: dict) -> None:
    """Stop if a fixed sentence in NARRATION no longer matches the data."""
    miss, braga, fama = data["miss"], data["braga"], data["fama"]
    first_kickoff = data["round"]["kickoff_utc"].min()
    commit = data["commit"]

    claims = {
        "the worst miss is Santa Clara winning at Sporting":
            (miss["HomeTeam"], miss["AwayTeam"], miss["FTR"])
            == ("Sporting", "Santa Clara", "A"),
        "more than a thousand matches were tested": data["tested"] > 1000,
        "V1.0 is less than 2 points below the market":
            0 <= data["market_acc"] - data["v1_acc"] < 0.02,
        "Porto are favourites in Braga":
            braga["p_away"] > max(braga["p_home"], braga["p_draw"]),
        "Famalicao are favourites":
            fama["p_home"] > max(fama["p_away"], fama["p_draw"]),
        "Sporting play on a Saturday":
            data["sporting"]["kickoff_utc"].tz_convert(LOCAL_TIMEZONE).weekday() == 5,
        "the ledger was committed before the first kick-off":
            commit is None or commit["time"] < first_kickoff,
    }
    wrong = [claim for claim, is_true in claims.items() if not is_true]
    if wrong:
        raise SystemExit("The script is no longer true. Check that:\n  - "
                         + "\n  - ".join(wrong))

    if commit is None:
        print("  WARNING: couldn't confirm the ledger is on GitHub. Check it yourself,"
              " because Scene 6 says it is.")
    if pd.Timestamp.now(tz="UTC") > first_kickoff:
        print("  WARNING: the matchday has already started.")


def narration_values(data: dict) -> tuple[dict, dict]:
    """Return the values as shown in captions, and as spoken.

    The spoken version is only used for timing: "54,5%" is short to read but
    takes a long time to say.
    """
    sporting, braga, fama = data["sporting"], data["braga"], data["fama"]
    goals = int(braga["score1_home"]), int(braga["score1_away"])

    percents = {
        "miss": data["miss_prob"],
        "v1_acc": data["v1_acc"],
        "sporting_home": sporting["p_home"],
        "sporting_away": sporting["p_away"],
        "porto_away": braga["p_away"],
        "braga_home": braga["p_home"],
        "fama_home": fama["p_home"],
        "fama_away": fama["p_away"],
    }
    same_in_both = {
        "seasons": in_words(data["seasons"]),
        "eval_seasons": in_words(len(data["eval_seasons"])),
        "games": in_words(len(data["round"])),
    }
    captions = same_in_both | {key: percent(p) for key, p in percents.items()} | {
        "poisson": "Poisson",
        "matchday": data["matchday"],
        "v10": "1.0",
        "v11": "1.1",
        "braga_porto_top_score": f"{goals[0]}–{goals[1]}",
    }
    spoken = same_in_both | {key: percent_in_words(p) for key, p in percents.items()} | {
        "poisson": "Poisson",
        "matchday": in_words(data["matchday"]),
        "v10": "um ponto zero",
        "v11": "um ponto um",
        "braga_porto_top_score": f"{in_words(goals[0])} a {in_words(goals[1])}",
    }
    return captions, spoken


# =============================================================================
# 2. VOICE AND SOUND
# =============================================================================

def find_folder(folder: Path) -> Path | None:
    """Find a folder inside the project, ignoring upper and lower case."""
    current = PROJECT_ROOT
    for name in folder.relative_to(PROJECT_ROOT).parts:
        current = next((item for item in current.iterdir()
                        if item.is_dir() and item.name.casefold() == name.casefold()),
                       None)
        if current is None:
            return None
    return current


def find_recordings() -> list[Path]:
    """Return the recordings in scene order, or stop with a clear error."""
    folder = find_folder(AUDIO_DIR)
    if folder is None:
        raise SystemExit(f"Audio folder not found:\n  {AUDIO_DIR}")

    everything = sorted(item.name for item in folder.iterdir())
    recordings = [item for item in folder.iterdir()
                  if item.is_file() and item.suffix.lower() in AUDIO_TYPES]
    found = (f"\nFolder checked:\n  {folder}\nFiles found:\n  "
             + ("\n  ".join(everything) or "(none)"))
    expected = len(NARRATION)
    if len(recordings) != expected:
        raise SystemExit(f"Expected exactly {expected} audio files (.mp3, .wav or .m4a), "
                         f"but found {len(recordings)}.{found}")

    # Use the last number in each name: "video1_scene 3.mp3" is Scene 3.
    # Sorting whole names would put "scene 3" (with a space) before "scene1".
    by_scene = {}
    for path in recordings:
        numbers = re.findall(r"\d+", path.stem)
        by_scene[int(numbers[-1]) if numbers else None] = path
    if set(by_scene) != set(range(1, expected + 1)):
        raise SystemExit(f"Each filename must end in its scene number, from 1 to "
                         f"{expected}, with none repeated or missing.{found}")
    return [by_scene[number] for number in range(1, expected + 1)]


def read_audio(path: Path) -> np.ndarray:
    """Decode any audio file to mono samples between -1 and 1."""
    # rematrix_maxval=1 stops ffmpeg from making stereo files louder.
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
               "-af", "aresample=rematrix_maxval=1",
               "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0:
        raise SystemExit(f"Couldn't read {path}: {result.stderr.decode(errors='replace')}")
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


def trim_silence(voice: np.ndarray) -> np.ndarray:
    """Cut silence at both ends, so every pause between scenes is the same."""
    loud = np.flatnonzero(np.abs(voice) > 0.02 * np.abs(voice).max())
    start = max(loud[0] - int(0.03 * SAMPLE_RATE), 0)
    end = loud[-1] + int(0.08 * SAMPLE_RATE)
    return voice[start:end]


def find_pauses(voice: np.ndarray, shortest: float = 0.09) -> list[tuple[float, float]]:
    """Return the (start, end) seconds of each quiet moment in a recording."""
    step = SAMPLE_RATE // 100  # measure loudness every 10 ms
    blocks = voice[:len(voice) // step * step].reshape(-1, step)
    loudness = np.sqrt((blocks ** 2).mean(axis=1))
    quiet = loudness < 0.06 * np.percentile(loudness, 95)

    # A pause starts where quiet turns on and ends where it turns off.
    edges = np.flatnonzero(np.diff(np.r_[0, quiet.astype(int), 0]))
    return [(start / 100, end / 100) for start, end in zip(edges[::2], edges[1::2])
            if (end - start) / 100 >= shortest]


def estimate_starts(chunks: list[str], voice: np.ndarray) -> list[float]:
    """Estimate when each caption chunk starts being spoken.

    First find the pauses where sentences end. Good candidates are long and
    leave a similar speaking speed in every sentence. Inside a sentence, time
    is shared out by text length.
    """
    duration = len(voice) / SAMPLE_RATE
    positions = np.cumsum([0] + [len(chunk) + 1 for chunk in chunks]).tolist()
    sentence_starts = [position for chunk, position in zip(chunks[:-1], positions[1:])
                       if chunk[-1] in ".?!"]
    lengths = np.diff([0, *sentence_starts, positions[-1]])
    average_speed = positions[-1] / duration

    best_score, best_times = math.inf, None
    for pauses in combinations(find_pauses(voice), len(sentence_starts)):
        starts = np.array([0, *(end for _, end in pauses)])
        ends = np.array([*(start for start, _ in pauses), duration])
        spoken = ends - starts
        if spoken.min() < 0.1:
            continue
        uneven = (spoken * np.log(lengths / spoken / average_speed) ** 2).sum()
        score = uneven - 15 * sum(end - start for start, end in pauses)
        if score < best_score:
            best_score, best_times = score, [*starts, duration]

    if best_times is None:  # not enough pauses, so use text length alone
        best_times, sentence_starts = [0, duration], []
    return np.interp(positions[:-1], [0, *sentence_starts, positions[-1]],
                     best_times).tolist()


def caption_starts(number: int, chunks: list[str], voice: np.ndarray) -> list[float]:
    """Use the measured times if they belong to this recording, else estimate."""
    length, starts = MEASURED_STARTS.get(number, (0, []))
    is_same_audio = abs(length - len(voice) / SAMPLE_RATE) < 0.02
    if is_same_audio and len(starts) == len(chunks):
        return starts
    print(f"  Scene {number}: new recording or text, so caption times are estimated")
    return estimate_starts(chunks, voice)


def envelope(length: int, power: float) -> np.ndarray:
    """A curve that falls from 1 to 0. A higher power falls faster."""
    return np.linspace(1, 0, length) ** power


def make_click() -> np.ndarray:
    noise = np.random.default_rng(1).normal(size=int(0.012 * SAMPLE_RATE))
    return normalise(np.convolve(noise, np.ones(6) / 6, "same") * envelope(len(noise), 3))


def make_thump() -> np.ndarray:
    length = int(0.45 * SAMPLE_RATE)
    pitch = np.linspace(95, 42, length)  # Hz, falling
    return normalise(np.sin(2 * np.pi * np.cumsum(pitch) / SAMPLE_RATE)
                     * envelope(length, 2.5))


def make_whoosh() -> np.ndarray:
    length = int(0.45 * SAMPLE_RATE)
    spectrum = np.fft.rfft(np.random.default_rng(2).normal(size=length))
    frequency = np.fft.rfftfreq(length, 1 / SAMPLE_RATE)
    # Keep mostly 300-2000 Hz, so it sounds like air instead of static.
    spectrum *= np.exp(-(np.log((frequency + 1) / 800) ** 2) / 0.8)
    return normalise(np.fft.irfft(spectrum, length) * np.hanning(length))


def normalise(sound: np.ndarray, peak: float = 1.0) -> np.ndarray:
    return sound * (peak / np.abs(sound).max())


# =============================================================================
# 3. DRAWING TOOLS
# =============================================================================

def rgb(color: str) -> tuple[int, int, int]:
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def mix(color: str, other: str, amount: float) -> str:
    """Blend two colours: amount=0 gives `color`, amount=1 gives `other`."""
    parts = zip(rgb(color), rgb(other))
    return "#" + "".join(f"{round(a + (b - a) * amount):02x}" for a, b in parts)


def ease_out(progress: float) -> float:
    """Start fast and slow down. Values outside 0-1 are clamped."""
    return 1 - (1 - min(max(progress, 0), 1)) ** 3


@lru_cache(maxsize=None)
def get_font(size: int, bold: bool = False, mono: bool = False):
    installed = {font.name for font in font_manager.fontManager.ttflist}
    family = next(f for f in (MONO_FONTS if mono else FONTS) if f in installed)
    properties = font_manager.FontProperties(family=family,
                                             weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(properties), size)


def new_frame() -> Image.Image:
    return Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)


def draw_text(img, x, y, text, size, color=TEXT, bold=False, mono=False,
              anchor="lm", max_width=None):
    """Write text, shrinking it to fit max_width. Returns the width used."""
    font = get_font(size, bold, mono)
    if max_width and font.getlength(text) > max_width:
        font = get_font(int(size * max_width / font.getlength(text)), bold, mono)
    ImageDraw.Draw(img).text((x, y), text, font=font, fill=color, anchor=anchor)
    return font.getlength(text)


@lru_cache(maxsize=512)
def rounded_mask(width: int, height: int, radius: int) -> Image.Image:
    """Draw 4x larger and shrink, because Pillow's own corners are jagged."""
    big = Image.new("L", (width * 4, height * 4))
    ImageDraw.Draw(big).rounded_rectangle(
        (0, 0, width * 4 - 1, height * 4 - 1), radius * 4, fill=255)
    return big.resize((width, height), Image.Resampling.LANCZOS)


def draw_box(img, x, y, width, height, radius, color, opacity=1.0):
    mask = rounded_mask(round(width), round(height), radius)
    if opacity < 1:
        mask = mask.point(lambda value: int(value * opacity))
    img.paste(color, (round(x), round(y)), mask)


def draw_panel(img, top, height):
    """Draw a dark box with a thin border, as wide as the panel area."""
    width = PANEL_RIGHT - PANEL_LEFT
    draw_box(img, PANEL_LEFT, top, width, height, 28, TRACK)
    draw_box(img, PANEL_LEFT + 2, top + 2, width - 4, height - 4, 26, PANEL)


def draw_pill(img, center_x, y, text, size, text_color, color):
    width = get_font(size, True).getlength(text) + size * 1.8
    height = size * 2.1
    draw_box(img, center_x - width / 2, y - height / 2, width, height,
             round(height / 2), color)
    draw_text(img, center_x, y, text, size, text_color, bold=True, anchor="mm")


def draw_bar(img, x, y, width, share, color, height=26):
    draw_box(img, x, y, width, height, height // 2, TRACK)
    if share > 0:
        draw_box(img, x, y, max(width * share, height), height, height // 2, color)


def place(img, scale, source=(CENTER_X, CENTER_Y), target=None) -> Image.Image:
    """Zoom an image so that its point `source` lands on `target`.

    Works in fractions of a pixel, which keeps slow zooms from shaking.
    """
    target = target or source
    shift_x = source[0] - target[0] / scale
    shift_y = source[1] - target[1] / scale
    return img.transform(
        (WIDTH, HEIGHT), Image.Transform.AFFINE,
        (1 / scale, 0, shift_x, 0, 1 / scale, shift_y),
        resample=Image.Resampling.BICUBIC, fillcolor=BACKGROUND)


def push(old, new, progress, direction) -> Image.Image:
    """Slide `new` in while it pushes `old` out, 'up' or 'left'."""
    if progress >= 1:
        return new
    frame = new_frame()
    if direction == "up":
        offset = round(HEIGHT * (1 - ease_out(progress)))
        frame.paste(old, (0, offset - HEIGHT))
        frame.paste(new, (0, offset))
    else:
        offset = round(WIDTH * (1 - ease_out(progress)))
        frame.paste(old, (offset - WIDTH, 0))
        frame.paste(new, (offset, 0))
    return frame


# =============================================================================
# 4. SCENES
# =============================================================================

@dataclass
class Scene:
    captions: list[str]
    starts: list[float]     # when each caption appears, in seconds
    voice: np.ndarray
    duration: float         # voice plus pause
    draw: Callable = None   # draw(t) returns the frame at t seconds
    sounds: list = field(default_factory=list)  # (seconds, sound, loudness)

    def cue(self, text: str) -> float:
        """When the caption containing `text` appears."""
        for caption, start in zip(self.captions, self.starts):
            if text in caption:
                return start
        raise SystemExit(f"NARRATION has no caption with '{text}', which times a visual.")


SLIDE = 0.35  # seconds
TYPING_SPEED = 45  # characters per second

# The cards' content spans x=100..980 and y=254..1510. Starting at this size,
# it still fits the safe zone after the full 1.07 zoom.
CARD_SCALE = (RIGHT - LEFT) / 880 / 1.07


def terminal_scene(scene: Scene, data: dict) -> None:
    """Scene 1: the worst miss, typed into a terminal."""
    miss = data["miss"]
    result = (f"{miss['Date']}  {miss['HomeTeam']} "
              f"{miss['FTHG']}–{miss['FTAG']} {miss['AwayTeam']}")
    reveal = scene.cue("%")
    lines = [  # (start, y, text, colour, bold)
        (0.1, 560, "> python src/03_backtest.py", TEXT, False),
        (scene.cue("O maior erro"), 730, result, TEXT, True),
        (reveal - 0.7, 800, "Probabilidade prevista (v1.0):", MUTED, False),
    ]
    inner, inner_right = PANEL_LEFT + 40, PANEL_RIGHT - 40

    def draw(t):
        img = new_frame()
        draw_pill(img, CENTER_X, 330, f"MAIOR ERRO EM {len(data['eval_seasons'])} ÉPOCAS",
                  34, ALERT, mix(BACKGROUND, ALERT, 0.16))

        draw_panel(img, 420, 760)
        for i in range(3):
            draw_box(img, inner + i * 32, 455, 16, 16, 8, "#3F3F46")
        draw_text(img, inner_right, 463, "Terminal", 24, MUTED, anchor="rm")

        cursor = None
        for start, y, text, color, bold in lines:
            typed = text[:max(int((t - start) * TYPING_SPEED), 0)]
            if t >= start:
                # Size by the full line, so it doesn't shrink while typing.
                full_width = get_font(36, bold, True).getlength(text)
                font_size = min(36, int(36 * (inner_right - inner) / full_width))
                width = draw_text(img, inner, y, typed, font_size, color, bold, True)
                cursor = inner + width + 6, y
        if t > 1.1:
            count = data["tested"] * ease_out((t - 1.1) / 1.6)
            draw_text(img, inner, 630, f"Jogos testados: {thousands(count)}", 36,
                      MUTED, mono=True)

        if t >= reveal:
            pulse = math.exp(-3 * (t - reveal)) * abs(math.cos(6 * (t - reveal)))
            draw_box(img, inner, 865, 480, 240, 28, mix(PANEL, ALERT, 0.08 + 0.35 * pulse))
            draw_text(img, inner + 240, 985, percent(data["miss_prob"]),
                      round(160 * (1 + 0.08 * pulse)), ALERT, bold=True, anchor="mm")
        elif cursor and t % 0.8 < 0.5:
            ImageDraw.Draw(img).rectangle(
                (cursor[0], cursor[1] - 20, cursor[0] + 16, cursor[1] + 18), fill=TEXT)
        return place(img, 1 + 0.04 * t / scene.duration)

    scene.draw = draw
    click = make_click()
    scene.sounds = [
        (start + i / TYPING_SPEED, click, 0.8)
        for start, _, text, _, _ in lines for i in range(0, len(text), 2)
    ]


def date_scene(scene: Scene, data: dict) -> None:
    """Scene 2: the date of the rematch."""
    local = data["sporting"]["kickoff_utc"].tz_convert(LOCAL_TIMEZONE)
    date = (f"{WEEKDAYS[local.weekday()]} • {local.day} {MONTHS[local.month - 1]} "
            f"• {local:%H:%M}")
    still = new_frame()
    draw_text(still, CENTER_X, 820, date, 96, ACCENT, True, anchor="mm", max_width=820)
    draw_text(still, CENTER_X, 925, "ESTÁDIO JOSÉ ALVALADE", 44, MUTED, True, anchor="mm")

    scene.draw = lambda t: place(still, 0.92 + 0.10 * ease_out(t / 0.4))
    scene.sounds = [(0, make_thump(), 1.0)]


def backtest_scene(scene: Scene, data: dict) -> None:
    """Scene 3: backtest counters over the model's real code."""
    code = MODEL_FILE.read_text(encoding="utf-8")
    code = code[code.index("def time_weights"):].splitlines()
    line_height = 42
    backdrop = Image.new("RGB", (WIDTH, len(code) * line_height), BACKGROUND)
    for i, line in enumerate(code):
        draw_text(backdrop, 40, i * line_height + 20, line, 27, MUTED, mono=True)
    backdrop = backdrop.filter(ImageFilter.GaussianBlur(1.6))
    backdrop = Image.blend(Image.new("RGB", backdrop.size, BACKGROUND), backdrop, 0.38)

    seasons = data["eval_seasons"]
    years = f"{seasons[0][:4]}–20{seasons[-1][-2:]}"
    bars = [("MODELO v1.0", data["v1_acc"], ACCENT, scene.cue("Acertou")),
            ("MÉDIA DO MERCADO", data["market_acc"], MUTED, scene.cue("a menos de"))]
    inner, inner_right = PANEL_LEFT + 50, PANEL_RIGHT - 50

    def draw(t):
        img = new_frame()
        img.paste(backdrop, (0, -round(t * FPS)))  # exactly 1 pixel per frame
        draw_panel(img, 440, 800)

        count = data["tested"] * ease_out((t - 0.2) / 1.6)
        draw_text(img, inner, 580, thousands(count), 170, bold=True)
        draw_text(img, inner, 705, f"JOGOS TESTADOS ({years})", 36, MUTED, True)

        for i, (label, value, color, start) in enumerate(bars):
            y = 850 + i * 175
            draw_text(img, inner, y, label, 38, TEXT if i == 0 else MUTED, True)
            shown = value * ease_out((t - start) / 1.2)
            draw_bar(img, inner, y + 50, inner_right - inner, shown, color)
            if shown > 0:  # no "0,0%" before the voice gets there
                draw_text(img, inner_right, y, percent(shown), 64,
                          ACCENT if i == 0 else TEXT, True, anchor="rm")
        return img

    scene.draw = draw


def card_scene(scene, previous, card, direction, source, target) -> None:
    """Scenes 4 to 6: slide a prediction card in, then zoom slowly."""
    last_frame = previous.draw(previous.duration)

    def draw(t):
        zoom = 1 + 0.07 * min(t / scene.duration, 1)
        frame = place(card, CARD_SCALE * zoom, source, target)
        return push(last_frame, frame, t / SLIDE, direction)

    scene.draw = draw
    scene.sounds = [(0, make_whoosh(), 0.9)]


def add_commit_card(scene: Scene, data: dict) -> None:
    """End of Scene 6: cut from the card to the proof that it's on GitHub."""
    draw_prediction = scene.draw
    cut = scene.cue(f"Os {in_words(len(data['round']))} jogos")
    badge = scene.cue("antes do apito")
    commit = data["commit"]
    inner, inner_right = PANEL_LEFT + 45, PANEL_RIGHT - 45

    def draw(t):
        if t < cut:
            return draw_prediction(t)
        img = new_frame()
        draw_panel(img, 560, 590)
        draw_text(img, inner, 625, "COMMIT NO GITHUB", 30, MUTED, True)
        if commit:
            local = commit["time"].tz_convert(LOCAL_TIMEZONE)
            draw_text(img, inner_right, 625, commit["hash"], 32, ACCENT, mono=True,
                      anchor="rm")
            date = f"{local.day} {MONTHS[local.month - 1]} {local.year} • {local:%H:%M}"
            draw_text(img, inner, 905, date, 40, MUTED)
        ImageDraw.Draw(img).line((inner, 675, inner_right, 675), fill="#2A2A30", width=2)
        draw_text(img, inner, 740, LEDGER_FILE.relative_to(PROJECT_ROOT).as_posix(), 38,
                  mono=True, max_width=inner_right - inner)
        draw_text(img, inner, 830, f"{len(data['round'])} JOGOS • JORNADA "
                  f"{data['matchday']}", 62, bold=True, max_width=inner_right - inner)
        if t >= badge:
            size = round(34 * (0.85 + 0.15 * ease_out((t - badge) / 0.25)))
            draw_pill(img, CENTER_X, 1040, "REGISTADO ANTES DO APITO INICIAL", size,
                      BACKGROUND, ACCENT)
        return place(img, 1 + 0.03 * (t - cut) / (scene.duration - cut),
                     (CENTER_X, 855), (CENTER_X, CENTER_Y))

    scene.draw = draw
    scene.sounds.append((cut, make_click(), 1.0))


def outro_scene(scene: Scene, data: dict) -> None:
    """Scene 7: the question and the road to v1.1."""
    title = new_frame()
    draw_text(title, CENTER_X, 760, "ONDE VAI FALHAR?", 110, bold=True, anchor="mm",
              max_width=820)

    def draw(t):
        img = place(title, 0.94 + 0.06 * ease_out(t / 0.4), (CENTER_X, 760))
        draw_bar(img, LEFT + 40, 930, RIGHT - LEFT - 80,
                 ease_out((t - 0.4) / (scene.duration - 0.8)), ACCENT)
        draw_text(img, LEFT + 40, 1005, "v1.0", 40, MUTED, True)
        draw_text(img, RIGHT - 40, 1005, "v1.1", 40, ACCENT, True, anchor="rm")
        draw_text(img, CENTER_X, 1430, HANDLE, 36, MUTED, anchor="mm")
        return img

    scene.draw = draw


def draw_caption(img: Image.Image, scene: Scene, t: float) -> None:
    """Burn in the current caption, with percentages in green."""
    caption = scene.captions[max(bisect_right(scene.starts, t) - 1, 0)]
    size = min(50, int(50 * 800 / get_font(50, True).getlength(caption)))
    font = get_font(size, True)
    width = font.getlength(caption)
    x = WIDTH / 2 - width / 2
    draw_box(img, x - 28, CAPTION_Y - 46, width + 56, 92, 22, "#000000", 0.55)

    pen = ImageDraw.Draw(img)
    pen.text((x + 2, CAPTION_Y + 3), caption, font=font, fill="#000000", anchor="lm")
    for part in re.split(r"(\d+,\d+%)", caption):
        color = ACCENT if part.endswith("%") else TEXT
        pen.text((x, CAPTION_Y), part, font=font, fill=color, anchor="lm")
        x += font.getlength(part)


# =============================================================================
# 5. PUT IT TOGETHER
# =============================================================================

def load_voices() -> list[np.ndarray]:
    """Load the recordings and show which file goes with which scene."""
    voices = []
    for number, path in enumerate(find_recordings(), start=1):
        voice = read_audio(path)
        print(f"  Scene {number} -> {path.name} ({len(voice) / SAMPLE_RATE:.2f}s)")
        voices.append(voice)
    return voices


def build_scenes(voices: list[np.ndarray], data: dict) -> list[Scene]:
    """Create each scene. Its recording sets its length and all its timing."""
    caption_values, spoken_values = narration_values(data)
    scenes = []
    for number, (voice, script) in enumerate(zip(voices, NARRATION), start=1):
        captions = script.format(**caption_values).split("|")
        spoken = script.format(**spoken_values).split("|")
        voice = trim_silence(voice)

        # Whole frames only, so sound and picture can't drift apart.
        duration = math.ceil((len(voice) / SAMPLE_RATE + PAUSE) * FPS) / FPS
        scenes.append(Scene(
            captions=[caption.removesuffix(" —") for caption in captions],
            starts=caption_starts(number, spoken, voice),
            voice=normalise(voice, 0.85),
            duration=duration,
        ))
    return scenes


def add_visuals(scenes: list[Scene], data: dict) -> None:
    s1, s2, s3, s4, s5, s6, s7 = scenes
    card_center = (540, 882)
    screen_center = (CENTER_X, CENTER_Y)

    terminal_scene(s1, data)
    date_scene(s2, data)
    backtest_scene(s3, data)
    card_scene(s4, s3, data["sporting_card"], "up", card_center, screen_center)
    # Pinning the bottom-right corner makes the zoom lean towards the numbers.
    card_scene(s5, s4, data["braga_card"], "left", (980, 1510), (RIGHT, BOTTOM - 10))
    card_scene(s6, s5, data["fama_card"], "left", card_center, screen_center)
    add_commit_card(s6, data)
    outro_scene(s7, data)


def mix_audio(scenes: list[Scene]) -> np.ndarray:
    """Combine voice, effects and optional music into one stereo track."""
    total = round(sum(scene.duration for scene in scenes) * SAMPLE_RATE)
    track = np.zeros(total)

    def add(sound, seconds):
        start = round(seconds * SAMPLE_RATE)
        end = min(start + len(sound), total)
        track[start:end] += sound[:end - start]

    scene_start = 0.0
    for scene in scenes:
        add(scene.voice, scene_start)
        for seconds, sound, loudness in scene.sounds:
            add(sound * loudness * SFX_VOLUME * 0.85, scene_start + seconds)
        scene_start += scene.duration

    if BG_MUSIC_PATH.exists():
        print(f"  Adding music: {BG_MUSIC_PATH.name}")
        music = np.resize(read_audio(BG_MUSIC_PATH), total)  # repeats if too short
        fade_in = np.linspace(0, 1, SAMPLE_RATE)
        fade_out = np.linspace(1, 0, 2 * SAMPLE_RATE)
        music[:len(fade_in)] *= fade_in
        music[-len(fade_out):] *= fade_out
        track += music * MUSIC_VOLUME

    track *= min(1, 0.95 / np.abs(track).max())  # never distort
    return np.column_stack([track, track])


def make_clip(scene: Scene) -> VideoClip:
    def frame(t):
        img = scene.draw(t).copy()
        draw_caption(img, scene, t)
        return np.asarray(img)

    return VideoClip(frame, duration=scene.duration)


def export(scenes: list[Scene], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Render under another name, so a stopped render never looks finished.
    unfinished = path.with_name(f"{path.stem}_a_renderizar.mp4")

    video = concatenate_videoclips([make_clip(scene) for scene in scenes])
    video = video.with_audio(AudioArrayClip(mix_audio(scenes), fps=SAMPLE_RATE))
    video.write_videofile(
        str(unfinished), fps=FPS, codec="libx264", audio_codec="aac",
        audio_bitrate="192k", preset="medium", temp_audiofile_path=str(path.parent),
        ffmpeg_params=[
            "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            # Convert and label the colours as HD video, so the green stays exact.
            "-vf", "scale=out_color_matrix=bt709:out_range=tv",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        ],
    )
    unfinished.replace(path)


def main() -> None:
    print("[1/4] Loading the recordings")
    voices = load_voices()

    print("[2/4] Reading the project files")
    data = load_data()
    check_claims(data)

    print("[3/4] Preparing the visuals")
    scenes = build_scenes(voices, data)
    add_visuals(scenes, data)
    print(f"  Video length: {sum(scene.duration for scene in scenes):.1f}s")

    print("[4/4] Rendering the video (this takes a few minutes)")
    export(scenes, OUTPUT_FILE)
    print(f"\nSaved {OUTPUT_FILE.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
