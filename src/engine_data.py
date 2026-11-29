"""Turn Stockfish evaluations (data/evals.json, from engine_eval.py) into expected score and per-move losses.

Expected score for White = 1 / (1 + exp(-k * eval_cp)). k is fitted on the analysed elite games so the
curve matches how often elite humans actually convert an engine advantage (much less often than engines).
Per-move loss = the mover's expected score before the move minus after it. Over a whole game the losses of
both sides add up to (final result - starting expectation), so losses are in the same units as match points.
"""
import numpy as np
from scipy.optimize import minimize_scalar

from common import DATA, load_json

RESULT = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}


def load():
    ev = load_json(DATA / "evals.json")
    return ev["games"] if ev and ev.get("games") else None


def fit_k(games):
    """Fit k on positions every 4 plies from ply 16 on, against the final result."""
    x, y = [], []
    for g in games:
        s = RESULT[g["result"]]
        for cp in g["evals"][16:-1:4]:
            x.append(cp)
            y.append(s)
    x, y = np.array(x, float), np.array(y, float)

    def nll(k):
        p = np.clip(1 / (1 + np.exp(-k * x)), 1e-6, 1 - 1e-6)
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(minimize_scalar(nll, bounds=(1e-4, 0.05), method="bounded").x)


def es(cp, k):
    return 1 / (1 + np.exp(-k * np.asarray(cp, float)))


def moves(g, k):
    """Per-move records: ply, move number, side, player name, clock before the move, expected-score loss,
    and centipawn loss (only where the position was within +-3 pawns, capped at 500, the usual ACPL rules)."""
    ev = np.array(g["evals"], float)
    e = es(ev, k)
    clocks = g["clocks"]
    out = []
    for i in range(1, len(ev)):
        white = i % 2 == 1
        before, after = (e[i - 1], e[i]) if white else (1 - e[i - 1], 1 - e[i])
        cp_before, cp_after = (ev[i - 1], ev[i]) if white else (-ev[i - 1], -ev[i])
        clk = clocks[i - 3] if i >= 3 and i - 3 < len(clocks) else None
        out.append({"ply": i, "move_no": (i + 1) // 2, "side": "white" if white else "black",
                    "name": g["white"] if white else g["black"], "key": g["wkey"] if white else g["bkey"],
                    "clock": clk, "loss": float(before - after),
                    "cp_loss": float(min(500, max(0, cp_before - cp_after))) if abs(cp_before) <= 300 else None})
    return out


def calibration_scale(slope, se, prior_mean=1.0, prior_sd=1.0):
    """How much of a feature's adjustment to keep, from its backtest.

    Prior: the feature is worth what the model says (slope 1, give or take 1). The backtest slope and its
    standard error update that; the result is clipped to [0, 1]. A noisy backtest leaves the feature nearly
    as is; a precise one that finds nothing switches it off. Fixed before looking at any backtest result.
    """
    w0, w1 = 1 / prior_sd ** 2, 1 / se ** 2
    return float(min(1.0, max(0.0, (w0 * prior_mean + w1 * slope) / (w0 + w1))))
