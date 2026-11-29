"""Monte Carlo simulation of the 2026 title match: 14 classical games, then tiebreaks.

Tiebreak format assumed (same as 2024 regulations): 2 rapid games, then 2 blitz games,
then sudden-death blitz until someone wins.

Per-game probabilities come from game_model.probs(). Feature modules can pass Elo
adjustments per player and colour, e.g. {"gukesh": {"white": +12, "black": -5}}.
"""
import io
import sys

import chess.pgn
import numpy as np
import requests

from common import DATA, PLAYERS, load_json, player_key, save_json
from game_model import probs

N_GAMES = 14
MATCH_TAG = "World Chess Championship 2026"
FALLBACK_RATINGS = {  # FIDE list, September 2026 (used only if the live lookup fails)
    "sindarov": {"standard": 2778, "rapid": None, "blitz": None},
    "gukesh": {"standard": 2703, "rapid": None, "blitz": None},
}


def load_games():
    text = (DATA / "games.pgn").read_text()
    stream, games = io.StringIO(text), []
    while (g := chess.pgn.read_game(stream)) is not None:
        games.append(g)
    return games


def fide_ids(games):
    ids = {}
    for g in games:
        for side in ("White", "Black"):
            k = player_key(g.headers.get(side))
            fid = g.headers.get(f"{side}FideId")
            if k and fid and fid.isdigit():
                ids.setdefault(k, {}).setdefault(fid, 0)
                ids[k][fid] += 1
    return {k: max(v, key=v.get) for k, v in ids.items()}


def get_ratings(games, refresh=False):
    cache = DATA / "ratings.json"
    if cache.exists() and not refresh:
        return load_json(cache)
    out = {}
    for k, fid in fide_ids(games).items():
        try:
            d = requests.get(f"https://lichess.org/api/fide/player/{fid}", timeout=30).json()
            out[k] = {"fide_id": fid, "name": d.get("name"), "standard": d.get("standard"),
                      "rapid": d.get("rapid"), "blitz": d.get("blitz")}
        except Exception as e:  # noqa: BLE001
            print(f"rating lookup failed for {k}: {e}", file=sys.stderr)
    for k, v in FALLBACK_RATINGS.items():
        out.setdefault(k, v)
        for tc in ("standard", "rapid", "blitz"):
            out[k][tc] = out[k].get(tc) or out[k]["standard"]
    save_json(cache, out)
    return out


def match_state(games):
    """Played match games, in order: list of (white_key, black_key, result string)."""
    played = []
    for g in games:
        h = g.headers
        if MATCH_TAG not in h.get("BroadcastTour", "") or h.get("TimeClass") != "classical":
            continue
        w, b = player_key(h.get("White")), player_key(h.get("Black"))
        rnd = h.get("Round", "0").split(".")[0]
        played.append((int(rnd) if rnd.isdigit() else 0, w, b, h.get("Result", "*")))
    played.sort()
    return [(w, b, r) for _, w, b, r in played]


def colour_schedule(played):
    """Who has White in each of the 14 games: strict alternation, anchored on game 1."""
    if played:
        first_white = played[0][0]
    else:
        first_white = "gukesh"
    other = [k for k in PLAYERS if k != first_white][0]
    return [first_white if i % 2 == 0 else other for i in range(N_GAMES)]


def _play(rng, n, params, w_elo, b_elo):
    pw, pd, _ = probs([params[x] for x in ("beta", "white_adv", "a0", "a1")], w_elo, b_elo)
    u = rng.random(n)
    return np.where(u < pw, 1.0, np.where(u < pw + pd, 0.5, 0.0))  # white's score


def _play_state(rng, params, w_elo, b_elo, lead_white=None, ratio=None):
    """One game for every simulated match at once, with per-match ratings. Where lead_white is +1 (White
    leads) or -1 (Black leads) and the trailing player must win every remaining game, the outcome odds are
    multiplied by `ratio` (leader / draw / trailer, measured on knockout second games) and renormalised."""
    pw, pd, pb = probs([params[x] for x in ("beta", "white_adv", "a0", "a1")], w_elo, b_elo)
    pw, pd, pb = (np.broadcast_to(x, np.shape(w_elo)).astype(float).copy() for x in (pw, pd, pb))
    if ratio is not None and lead_white is not None:
        for sign, (lw, lb) in ((1, ("leader", "trailer")), (-1, ("trailer", "leader"))):
            m = lead_white == sign
            if m.any():
                pw[m] *= ratio[lw]
                pd[m] *= ratio["draw"]
                pb[m] *= ratio[lb]
                tot = pw[m] + pd[m] + pb[m]
                pw[m] /= tot
                pd[m] /= tot
    u = rng.random(np.shape(w_elo))
    return np.where(u < pw, 1.0, np.where(u < pw + pd, 0.5, 0.0))


def simulate(adj=None, n=200_000, seed=7, verbose=True, situ=None):
    """situ (optional): match-situation effects from situations.py:
    {"after_loss_elo": x, "after_win_elo": y, "must_win_ratio": {"leader", "draw", "trailer"} or None}.
    after_* shift a player's rating in the game after they lost / won a game of this match."""
    adj = adj or {}
    situ = situ or {}
    rng = np.random.default_rng(seed)
    params = load_json(DATA / "model_params.json")
    games = load_games()
    ratings = get_ratings(games)
    played = match_state(games)
    sched = colour_schedule(played)
    keys = list(PLAYERS)
    a, b = keys  # score tracked for player a

    def elo(k, colour, tc="standard"):
        return ratings[k][tc] + adj.get(k, {}).get(colour, 0.0)

    score_a = np.zeros(n)
    last_a = np.full(n, np.nan)   # player a's result in the previous game of the match
    done = 0
    for w, bl, res in played:
        if res in ("1-0", "0-1", "1/2-1/2"):
            s_white = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}[res]
            s_a = s_white if w == a else 1 - s_white
            score_a += s_a
            last_a[:] = s_a
            done += 1
    loss_elo, win_elo = situ.get("after_loss_elo", 0.0), situ.get("after_win_elo", 0.0)
    ratio = situ.get("must_win_ratio")

    def mood(k):
        last = last_a if k == a else 1 - last_a
        return np.where(last == 0, loss_elo, 0.0) + np.where(last == 1, win_elo, 0.0)

    for i in range(done, N_GAMES):
        w = sched[i]
        bl = b if w == a else a
        lead_a = 2 * score_a - i                  # a's points minus b's points so far
        left = N_GAMES - i
        must = (np.abs(lead_a) == left) & (lead_a != 0)   # trailing player has to win every remaining game
        lead_white = np.where(must, np.sign(lead_a) * (1 if w == a else -1), 0)
        sw = _play_state(rng, params["classical"], elo(w, "white") + mood(w), elo(bl, "black") + mood(bl),
                         lead_white, ratio)
        s_a = sw if w == a else 1 - sw
        score_a += s_a
        last_a = s_a

    winner_a = score_a > 7
    tie = score_a == 7
    via_tb = np.zeros(n, bool)
    if tie.any():
        idx = np.where(tie)[0]
        tb = np.zeros(len(idx))
        for tc, games_n in (("rapid", 2), ("blitz", 2)):
            p = params.get(tc, params["classical"])
            still = tb == 0
            for j in range(games_n):
                w = a if j % 2 == 0 else b
                bl = b if w == a else a
                sw = _play(rng, still.sum(), p, ratings[w][tc], ratings[bl][tc])
                tb[still] += (sw if w == a else 1 - sw) - 0.5
        # sudden death blitz
        p = params.get("blitz", params["classical"])
        for j in range(30):
            still = tb == 0
            if not still.any():
                break
            w = a if j % 2 == 0 else b
            bl = b if w == a else a
            sw = _play(rng, still.sum(), p, ratings[w]["blitz"], ratings[bl]["blitz"])
            tb[still] += (sw if w == a else 1 - sw) - 0.5
        tb[tb == 0] = rng.choice([-1, 1], (tb == 0).sum())
        winner_a[idx] = tb > 0
        via_tb[idx] = True

    result = {
        "played": played,
        "ratings": ratings,
        "p_win": {a: float(winner_a.mean()), b: float(1 - winner_a.mean())},
        "p_tiebreak": float(via_tb.mean()),
        "p_win_in_classical": {a: float((score_a > 7).mean()), b: float((score_a < 7).mean())},
        "score_dist": {f"{s:.1f}": float((score_a == s).mean()) for s in np.arange(0, 14.5, 0.5)
                       if (score_a == s).mean() > 0.0005},
        "schedule": sched,
        "adjustments": adj,
    }
    if verbose:
        print(f"Ratings: " + ", ".join(f"{PLAYERS[k]} {ratings[k]['standard']} "
                                       f"(rapid {ratings[k]['rapid']}, blitz {ratings[k]['blitz']})" for k in keys))
        print(f"Match games played: {done}  " + "  ".join(f"G{i + 1}: {PLAYERS[w]}-{PLAYERS[bl]} {r}"
                                                         for i, (w, bl, r) in enumerate(played)))
        for k in keys:
            print(f"  {PLAYERS[k]:9s} wins match: {result['p_win'][k]:.1%}"
                  f"   (in classical games: {result['p_win_in_classical'][k]:.1%})")
        print(f"  Goes to tiebreaks: {result['p_tiebreak']:.1%}")
    return result


if __name__ == "__main__":
    r = simulate()
    save_json(DATA / "../output/baseline.json", r)
