"""Stockfish pass over elite classical games: an evaluation after every move, stored with the clock.

Which games: every classical game in the downloaded events where both players are 2600+, plus all of
Gukesh's and Sindarov's classical games. The elite games are the comparison group: without them we
couldn't tell a player's real habits from noise.

Output: data/evals.json  {"depth", "games": [{key, white, black, wkey, bkey, white_elo, black_elo, date,
        event, result, opening_uci, evals, clocks}]}
  evals[i]  = Stockfish score in centipawns from White's side before ply i+1 (evals[0] = start position),
              clipped to +-1000; terminal positions get +-1000 / 0 from the result on the board.
  clocks[i] = the mover's clock in seconds after ply i+1 (None when the broadcast has no clock).
Read by engine_data.py, which turns evaluations into expected score and per-move losses.

Resumable: games already in the file are skipped.
Usage: python src/engine_eval.py [--depth 16] [--workers 9] [--engine tools/stockfish]
"""
import argparse
import hashlib
import io
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import chess
import chess.engine
import chess.pgn

from common import DATA, RAW, ROOT, game_key, iter_raw_games, load_json, player_key, save_json, time_class, to_int

MATE_CP = 1000
MIN_ELO = 2600


def gid(headers, body):
    return hashlib.sha1(repr(game_key(headers, body)).encode()).hexdigest()[:16]


def select_games():
    """Classical games with ratings: both 2600+, or involving one of the two players. Ours first."""
    seen, ours, elite = set(), [], []
    for f in sorted(RAW.glob("*.pgn")):
        for h, body in iter_raw_games(f.read_text()):
            if (h.get("Result") not in ("1-0", "0-1", "1/2-1/2") or "FEN" in h or "SetUp" in h
                    or h.get("Variant", "Standard").lower() not in ("standard", "")
                    or time_class(h, body) != "classical"):
                continue
            we, be = to_int(h.get("WhiteElo")), to_int(h.get("BlackElo"))
            if not we or not be:
                continue
            k = gid(h, body)
            if k in seen:
                continue
            seen.add(k)
            mine = player_key(h.get("White")) or player_key(h.get("Black"))
            if not mine and min(we, be) < MIN_ELO:
                continue
            item = {"key": k, "headers": dict(h), "body": body}
            (ours if mine else elite).append(item)
    return ours + elite


def score_cp(info):
    return max(-MATE_CP, min(MATE_CP, info["score"].white().score(mate_score=MATE_CP)))


def analyse_game(args):
    item, engine_path, depth = args
    h = item["headers"]
    g = chess.pgn.read_game(io.StringIO(item["body"]))
    if g is None:
        return None
    nodes = list(g.mainline())
    if len(nodes) < 20:
        return None
    eng = chess.engine.SimpleEngine.popen_uci(engine_path)
    eng.configure({"Threads": 1, "Hash": 64})
    try:
        board = g.board()
        evals = [score_cp(eng.analyse(board, chess.engine.Limit(depth=depth)))]
        clocks, uci = [], []
        for node in nodes:
            board.push(node.move)
            uci.append(node.move.uci())
            if board.is_game_over():
                evals.append({"1-0": MATE_CP, "0-1": -MATE_CP}.get(board.result(), 0))
            else:
                evals.append(score_cp(eng.analyse(board, chess.engine.Limit(depth=depth))))
            c = node.clock()
            clocks.append(None if c is None else round(c, 1))
    finally:
        eng.quit()
    return {"key": item["key"], "white": h.get("White"), "black": h.get("Black"),
            "wkey": player_key(h.get("White")), "bkey": player_key(h.get("Black")),
            "white_elo": to_int(h.get("WhiteElo")), "black_elo": to_int(h.get("BlackElo")),
            "date": h.get("Date"), "event": h.get("Event"), "result": h.get("Result"),
            "opening_uci": " ".join(uci[:30]), "evals": evals, "clocks": clocks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=16)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--engine", default=str(ROOT / "tools" / "stockfish"))
    a = ap.parse_args()

    done = load_json(DATA / "evals.json", {"depth": a.depth, "games": []})
    if done.get("depth") != a.depth:
        raise SystemExit(f"data/evals.json was made at depth {done.get('depth')}; delete it to change depth")
    have = {x["key"] for x in done["games"]} | set(done.get("skipped", []))
    todo = [x for x in select_games() if x["key"] not in have]
    print(f"{len(todo)} classical games to analyse at depth {a.depth} with {a.workers} workers", flush=True)
    skipped = done.setdefault("skipped", [])
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(analyse_game, (x, a.engine, a.depth)): x["key"] for x in todo}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r is None:
                skipped.append(futs[f])
            else:
                done["games"].append(r)
            if i % 50 == 0 or i == len(futs):
                save_json(DATA / "evals.json", done)
                print(f"  {i}/{len(futs)}", flush=True)


if __name__ == "__main__":
    main()
