"""Shared helpers: paths, fast PGN scanning, time-control classification, player names."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

PLAYERS = {"gukesh": "Gukesh", "sindarov": "Sindarov"}
# Other players who share a surname with ours and turn up in the same Uzbek events.
NOT_OURS = ("islombek", "feruz")

_HDR = re.compile(r'^\[(\w+) "(.*)"\]\s*$', re.M)
_CLK = re.compile(r"\[%clk (\d+):(\d+):(\d+(?:\.\d+)?)\]")
_SPLIT = re.compile(r"\n\s*\n(?=\[Event )")


def player_key(name):
    n = (name or "").lower()
    if any(w in n for w in NOT_OURS):
        return None
    for k in PLAYERS:
        if k in n:
            return k
    return None


def iter_raw_games(text):
    """Yield (headers, movetext) for each game in a PGN string without full parsing."""
    for chunk in _SPLIT.split(text.strip()):
        headers = dict(_HDR.findall(chunk))
        if not headers:
            continue
        body = _HDR.sub("", chunk).strip()
        yield headers, body


_COMMENT = re.compile(r"\{[^}]*\}|\$\d+|\d+\.+")


def game_key(headers, movetext):
    """Identity of a game across events: players plus the full move list.
    (Dates are unreliable: some broadcasts stamp every game with the event's start date.)"""
    moves = " ".join(_COMMENT.sub(" ", movetext).split())
    norm = lambda s: re.sub(r"[^a-z]", "", (s or "").lower())[:10]  # noqa: E731
    return norm(headers.get("White")), norm(headers.get("Black")), moves


def first_clock(movetext):
    m = _CLK.search(movetext)
    if not m:
        return None
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


def classify_seconds(secs):
    if secs is None:
        return "unknown"
    if secs >= 3600:
        return "classical"
    if secs >= 600:
        return "rapid"
    return "blitz"


def time_class(headers, movetext):
    if headers.get("TimeClass"):
        return headers["TimeClass"]
    secs = first_clock(movetext)
    if secs is None:
        m = re.match(r"(?:\d+/)?(\d+)", headers.get("TimeControl", ""))
        secs = int(m.group(1)) if m else None
    return classify_seconds(secs)


def to_int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def load_json(path, default=None):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else default


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
