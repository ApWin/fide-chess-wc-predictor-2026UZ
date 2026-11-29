"""Single-game win/draw/loss model, fitted on elite games from the downloaded events.

Ordered-logit form, the same shape most chess rating models use:
    mu        = beta * (WhiteElo - BlackElo)/100 + white_adv
    half_width = exp(a0 + a1 * (avgElo - 2700)/100)      # draws get more common as level rises
    P(white wins) = sigmoid(mu - half_width)
    P(black wins) = sigmoid(-mu - half_width)
    P(draw)       = the rest
Fitted separately for classical, rapid and blitz. Parameters go to data/model_params.json.
"""
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from common import DATA, RAW, game_key, iter_raw_games, save_json, load_json, time_class, to_int

MIN_ELO = 2550


def load_elite_games():
    seen, rows = set(), []
    for f in sorted(RAW.glob("*.pgn")):
        for h, body in iter_raw_games(f.read_text()):
            res = h.get("Result")
            if res not in ("1-0", "0-1", "1/2-1/2"):
                continue
            we, be = to_int(h.get("WhiteElo")), to_int(h.get("BlackElo"))
            if not we or not be or min(we, be) < MIN_ELO:
                continue
            if h.get("Variant", "Standard").lower() not in ("standard", "") or "FEN" in h:
                continue
            moves = re.sub(r"\{[^}]*\}|\d+\.+|\s+", " ", body).split()
            if len(moves) < 10:  # skip forfeits and pre-arranged draws
                continue
            key = game_key(h, body)
            if key in seen:
                continue
            seen.add(key)
            y = {"1-0": 2, "1/2-1/2": 1, "0-1": 0}[res]
            rows.append((time_class(h, body), we, be, y, h.get("Date", "")))
    return rows


def probs(params, white_elo, black_elo):
    beta, wadv, a0, a1 = params
    white_elo, black_elo = np.asarray(white_elo, float), np.asarray(black_elo, float)
    mu = beta * (white_elo - black_elo) / 100 + wadv
    hw = np.exp(a0 + a1 * ((white_elo + black_elo) / 2 - 2700) / 100)
    pw = expit(mu - hw)
    pb = expit(-mu - hw)
    return pw, 1 - pw - pb, pb


def fit(rows):
    we = np.array([r[1] for r in rows], float)
    be = np.array([r[2] for r in rows], float)
    y = np.array([r[3] for r in rows])

    def nll(p):
        pw, pd, pb = probs(p, we, be)
        pr = np.where(y == 2, pw, np.where(y == 1, pd, pb))
        return -np.sum(np.log(np.clip(pr, 1e-9, 1)))

    r = minimize(nll, x0=[0.5, 0.1, 0.5, 0.0], method="Nelder-Mead",
                 options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
    return list(map(float, r.x)), float(r.fun) / len(y)


def main():
    rows = load_elite_games()
    params = {}
    for tc in ("classical", "rapid", "blitz"):
        sub = [r for r in rows if r[0] == tc]
        if len(sub) < 200:
            print(f"{tc}: only {len(sub)} games, skipped")
            continue
        p, ll = fit(sub)
        y = np.array([r[3] for r in sub])
        params[tc] = {"beta": p[0], "white_adv": p[1], "a0": p[2], "a1": p[3],
                      "n_games": len(sub), "log_loss": ll,
                      "draw_rate_actual": float(np.mean(y == 1)),
                      "white_score_actual": float(np.mean(y / 2))}
        pw, pd, pb = probs(p, [2740], [2740])
        print(f"{tc:9s} n={len(sub):5d}  actual draws {np.mean(y == 1):.1%}  "
              f"| 2740 v 2740: W {pw[0]:.1%} D {pd[0]:.1%} L {pb[0]:.1%}")
        # calibration on expected score buckets
        pw, pd, pb = probs(p, [r[1] for r in sub], [r[2] for r in sub])
        exp_score = pw + pd / 2
        for lo, hi in [(0, .4), (.4, .5), (.5, .6), (.6, 1)]:
            m = (exp_score >= lo) & (exp_score < hi)
            if m.sum() > 30:
                print(f"    expected {lo:.1f}-{hi:.1f}: predicted {exp_score[m].mean():.3f}"
                      f"  actual {(y[m] / 2).mean():.3f}  (n={m.sum()})")
    old = load_json(DATA / "model_params.json", {})
    old.update(params)
    save_json(DATA / "model_params.json", old)


if __name__ == "__main__":
    main()
