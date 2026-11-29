"""Download Gukesh's and Sindarov's over-the-board games from Lichess broadcasts.

Lichess broadcast PGNs carry [%clk] comments, so we get clock time per move.
Raw event PGNs are cached in data/raw/; the filtered, de-duplicated games go to
data/games.pgn with extra headers: TimeClass (classical/rapid/blitz) and BroadcastTour.

Usage: python src/fetch_games.py            (re-uses the event list and the cache)
       python src/fetch_games.py --refresh  (re-download the title match only; use after each match game)
       python src/fetch_games.py --search   (search Lichess for events again; changes the data set)
"""
import io
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import chess.pgn
import requests

from common import player_key

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
RAW.mkdir(parents=True, exist_ok=True)

SINCE = datetime(2023, 1, 1, tzinfo=timezone.utc)

# Player-name searches find events whose featured players include them.
# The event list below catches events where they were not among the featured names.
PLAYER_QUERIES = ["Gukesh", "Sindarov"]
EVENT_QUERIES = [
    "FIDE World Chess Championship 2026", "FIDE Candidates 2024", "FIDE Candidates 2026",
    "Tata Steel 2024", "Tata Steel 2025", "Tata Steel 2026", "Norway Chess 2024",
    "Chess Olympiad Budapest 2024", "Chess Olympiad Samarkand 2026", "FIDE Grand Swiss 2023",
    "FIDE Grand Swiss 2025", "FIDE World Cup 2023", "FIDE World Cup 2025", "Sinquefield Cup 2024",
    "Chennai Grand Masters 2024", "Chennai Grand Masters 2025", "Prague Masters 2025",
    "Qatar Masters 2023", "Sharjah Masters", "Dubai Open", "Aeroflot Open", "Menorca Open",
    "Uzbekistan", "Tashkent", "Samarkand", "WR Chess Masters", "Superbet Classic 2024",
    "Asian Championship", "Titled Arena",
]
SKIP_WORDS = ("women", "girls", "junior", "u18", "u16", "u14", "u20", "senior", "amateur", "960", "freestyle")
# Side events, lower boards and online events that the searches also return. Kept as a list in
# tours_all.json; tours.json is what's left after dropping these.
DROP_WORDS = ("university", "cadets", "disabilities", "creator", "futures", "open b", "weekend", "madamiov",
              "yakubboev vs", "seemann", "esports", "chess.com open", "cct ", "clutch", "play-in", "boards 100+",
              "boards 163+", "boards 67-162", "matches 88+", "matches 63-87", "matches 38-62", "uzbek stars",
              "1st league", "experience exchange", "naroditsky", "green hills", "open a", "karel", "challengers")

S = requests.Session()
S.headers["User-Agent"] = "chess-match-predictor (personal research script)"


def get(url, **kw):
    for _ in range(6):
        r = S.get(url, timeout=90, **kw)
        if r.status_code == 429:
            print("  rate limited, waiting 60s", file=sys.stderr)
            time.sleep(60)
            continue
        r.raise_for_status()
        time.sleep(0.6)
        return r
    raise RuntimeError(f"giving up on {url}")


def tour_start(t):
    dates = t.get("dates") or []
    return datetime.fromtimestamp(dates[0] / 1000, tz=timezone.utc) if dates else None


def find_tours():
    seeds = {}
    for q in PLAYER_QUERIES + EVENT_QUERIES:
        pages = (1, 2, 3, 4) if q in PLAYER_QUERIES else (1,)
        for page in pages:
            d = get("https://lichess.org/api/broadcast/search", params={"q": q, "page": page}).json()
            for res in d["currentPageResults"]:
                t = res["tour"]
                start = tour_start(t)
                if start and start >= SINCE and not any(w in t["name"].lower() for w in SKIP_WORDS):
                    seeds[t["id"]] = t["name"]
            if not d.get("nextPage"):
                break
    # Expand each seed to the other parts of the same event (e.g. World Cup rounds 1-4).
    tours = dict(seeds)
    groups_seen = set()
    for tid in list(seeds):
        d = get(f"https://lichess.org/api/broadcast/{tid}").json()
        g = d.get("group")
        if not g or g["id"] in groups_seen:
            continue
        groups_seen.add(g["id"])
        for sib in g.get("tours", []):
            name = f"{g['name']} | {sib['name']}"
            if not any(w in name.lower() for w in SKIP_WORDS):
                tours.setdefault(sib["id"], name)
    return tours


def tour_pgn(tour_id, refresh=False):
    f = RAW / f"{tour_id}.pgn"
    if refresh or not f.exists():
        f.write_text(get(f"https://lichess.org/api/broadcast/{tour_id}.pgn").text)
    return f.read_text()


def involves(h):
    return bool(player_key(h.get("White")) or player_key(h.get("Black")))


def time_class(game):
    """Classify by the first clock reading (seconds) for White, falling back to TimeControl."""
    node = game.next()
    clk = node.clock() if node else None
    if clk is None:
        tc = game.headers.get("TimeControl", "")
        m = re.match(r"(?:\d+/)?(\d+)", tc)
        clk = int(m.group(1)) if m else None
    if clk is None:
        return "unknown"
    if clk >= 60 * 60:
        return "classical"
    if clk >= 10 * 60:
        return "rapid"
    return "blitz"


def main():
    refresh = "--refresh" in sys.argv
    tours_file = DATA / "tours.json"
    if tours_file.exists() and "--search" not in sys.argv:
        tours = json.loads(tours_file.read_text())
    else:
        found = find_tours()
        (DATA / "tours_all.json").write_text(json.dumps(found, indent=1))
        tours = {k: v for k, v in found.items() if not any(w in v.lower() for w in DROP_WORDS)}
        tours_file.write_text(json.dumps(tours, indent=1))
    print(f"{len(tours)} broadcast events to scan")

    seen, out, counts = set(), io.StringIO(), {}
    for i, (tid, name) in enumerate(tours.items(), 1):
        live = "World Chess Championship 2026" in name
        try:
            text = tour_pgn(tid, refresh=refresh and live)
        except Exception as e:  # noqa: BLE001
            print(f"  skip {name}: {e}", file=sys.stderr)
            continue
        stream = io.StringIO(text)
        while True:
            g = chess.pgn.read_game(stream)
            if g is None:
                break
            h = g.headers
            if not involves(h) or g.next() is None:
                continue
            if h.get("Variant", "Standard").lower() not in ("standard", "") or "FEN" in h:
                continue  # Chess960 / freestyle
            if h.get("Result") not in ("1-0", "0-1", "1/2-1/2") and not live:
                continue
            # Same game can appear in two listings of one event with different dates,
            # so identify it by players + full move list.
            moves = " ".join(m.uci() for m in g.mainline_moves())
            key = (re.sub(r"[^a-z]", "", h.get("White", "").lower())[:10],
                   re.sub(r"[^a-z]", "", h.get("Black", "").lower())[:10], moves)
            if key in seen:
                continue
            seen.add(key)
            h["TimeClass"] = time_class(g)
            h["BroadcastTour"] = name
            print(g, file=out, end="\n\n")
            counts[(name, h["TimeClass"])] = counts.get((name, h["TimeClass"]), 0) + 1
        if i % 20 == 0:
            print(f"  scanned {i}/{len(tours)}")

    (DATA / "games.pgn").write_text(out.getvalue())
    total = sum(counts.values())
    print(f"\nSaved {total} unique games to data/games.pgn")
    for (name, tc), n in sorted(counts.items()):
        print(f"  {n:3d}  {tc:9s}  {name}")


if __name__ == "__main__":
    main()
