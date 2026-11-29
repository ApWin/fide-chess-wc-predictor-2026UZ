"""Big-stage experience: does a player do better or worse in the highest-stakes events than usual?

A title match can't be measured directly: Gukesh has played one, Sindarov none, and the data starts in 2023.
The closest thing we can measure is each player's record in the events where the most is at stake
(Candidates, World Cups, Grand Swiss, the 2024 title match) compared with their own record everywhere else.

For each player: score vs rating expectation in high-stakes classical games minus the same in ordinary
classical games. Taking the difference keeps general form out of it. Empirical Bayes over elite players
with enough games of both kinds says how much of the spread between players is real; each player's own
number is shrunk accordingly. The average big-stage effect applies to both players, so only each player's
deviation from it enters the match.

Backtest, as for the other features: measured on games before October 2025, checked on high-stakes games
after it (World Cup 2025, Candidates 2026). The split is later than for the other features because before
July 2025 only 9 elite players have enough big-event games; it was chosen on game counts alone. The forecast keeps the share of the
adjustment that engine_data.calibration_scale allows.

Output: output/experience.json
"""
from collections import defaultdict

import numpy as np

import engine_data
from common import DATA, OUT, PLAYERS, game_key, load_json, player_key, save_json
from game_model import probs
from situations import SCORE, _events

MIN_ELO = 2550       # the player
MIN_OPP = 2400       # their opponent
SPLIT = "2025.10.01"  # later than the other backtests: before July 2025 only 9 players have enough big-event games
MATCH_TAG = "2026"   # the current title match is left out: it is what we are forecasting


def stakes(name):
    n = name.lower()
    if "candidates" in n:
        return "candidates"
    if "world cup" in n and "team" not in n:
        return "world_cup"
    if "grand swiss" in n:
        return "grand_swiss"
    # Broadcast names vary ("FIDE World Championship 2024", "FIDE World Chess Championship 2026").
    if "world" in n and "championship" in n and "team" not in n and "rapid" not in n and "blitz" not in n:
        return None if MATCH_TAG in n else "title_match"
    return "ordinary"


def collect(params):
    p = [params[x] for x in ("beta", "white_adv", "a0", "a1")]
    rows, seen = [], set()
    for name, games in _events():
        st = stakes(name)
        if st is None:
            continue
        for h, body, we, be in games:
            key = game_key(h, body)
            pw, pd, _ = probs(p, [we], [be])
            exp_w = float(pw[0] + pd[0] / 2)
            s_w = SCORE[h["Result"]]
            for side, elo, oelo, s, e, opp in (("White", we, be, s_w, exp_w, "Black"),
                                               ("Black", be, we, 1 - s_w, 1 - exp_w, "White")):
                if elo < MIN_ELO or oelo < MIN_OPP or (key, side) in seen:
                    continue
                seen.add((key, side))
                who = h.get(side)
                rows.append({"id": player_key(who) or who, "name": who, "opp_id": player_key(h.get(opp)) or h.get(opp),
                             "colour": side.lower(), "high": st != "ordinary", "stakes": st, "residual": s - e,
                             "date": h.get("Date", ""), "event": name})
    return rows


def player_effects(rows, min_high=10, min_ord=20):
    """Per player: big-stage minus ordinary residual, its noise, and the empirical-Bayes shrinkage."""
    s2 = float(np.var([r["residual"] for r in rows]))
    by = defaultdict(lambda: {"high": [], "ord": []})
    for r in rows:
        by[r["id"]]["high" if r["high"] else "ord"].append(r["residual"])
    est = {}
    for who, d in by.items():
        if not d["high"] or not d["ord"]:
            continue
        nh, no = len(d["high"]), len(d["ord"])
        est[who] = {"high_games": nh, "ord_games": no, "res_high": float(np.mean(d["high"])),
                    "res_ord": float(np.mean(d["ord"])), "diff": float(np.mean(d["high"]) - np.mean(d["ord"])),
                    "noise": s2 * (1 / nh + 1 / no)}
    pool = [v for k, v in est.items() if k not in PLAYERS and v["high_games"] >= min_high and v["ord_games"] >= min_ord]
    if len(pool) < 10:
        return None
    vals = np.array([v["diff"] for v in pool])
    obs, nz = float(np.var(vals)), float(np.mean([v["noise"] for v in pool]))
    tau2 = max(obs - nz, 0.0)
    mu = float(vals.mean())
    for v in est.values():
        v["weight"] = tau2 / (tau2 + v["noise"]) if tau2 > 0 else 0.0
        v["dev_shrunk"] = v["weight"] * (v["diff"] - mu)   # score per game, relative to the average player
    return {"players": len(pool), "observed_var": obs, "noise_var": nz, "true_var": tau2,
            "real_share": tau2 / obs if obs else 0.0, "mean": mu, "est": est}


def backtest(rows):
    train = [r for r in rows if r["date"] < SPLIT and not r["date"].startswith("?")]
    test = [r for r in rows if r["date"] >= SPLIT and not r["date"].startswith("?") and r["high"]
            and r["colour"] == "white"]
    pe = player_effects(train)
    if not pe:
        return None
    xs, ys = [], []
    for r in test:
        w, b = pe["est"].get(r["id"]), pe["est"].get(r["opp_id"])
        if not w and not b:
            continue
        xs.append((w["dev_shrunk"] if w else 0.0) - (b["dev_shrunk"] if b else 0.0))
        ys.append(r["residual"])
    x, y = np.array(xs), np.array(ys)
    if len(y) < 50 or x.std() == 0:
        return {"games": len(y), "slope": 1.0, "se": float("inf"), "x_sd": float(x.std()) if len(x) else 0.0,
                "train_players": pe["players"]}
    X = np.column_stack([np.ones(len(y)), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    cov = np.linalg.inv(X.T @ X) * resid.var(ddof=2)
    return {"games": len(y), "slope": float(beta[1]), "se": float(np.sqrt(cov[1, 1])), "x_sd": float(x.std()),
            "train_players": pe["players"], "train_real_share": pe["real_share"]}


def main():
    params = load_json(DATA / "model_params.json")
    from time_pressure import elo_per_score
    k_elo = elo_per_score(params["classical"])
    rows = collect(params["classical"])
    pe = player_effects(rows)
    bt = backtest(rows)
    bt["scale"] = engine_data.calibration_scale(bt["slope"], bt["se"])
    print(f"{len(rows)} player-games ({sum(r['high'] for r in rows)} high-stakes) by {MIN_ELO}+ players "
          f"against {MIN_OPP}+ opponents")
    print(f"Big-stage minus ordinary, over {pe['players']} elite players: average {pe['mean'] * k_elo:+.0f} Elo; "
          f"spread observed {pe['observed_var']:.4f}, luck {pe['noise_var']:.4f} -> real share {pe['real_share']:.0%}")
    print(f"Backtest ({bt['games']} high-stakes games after {SPLIT}): slope {bt['slope']:.2f} +- {bt['se']:.2f} "
          f"-> keep {bt['scale']:.0%}")
    players = {}
    for k in PLAYERS:
        v = pe["est"].get(k)
        if not v:
            continue
        by_stakes = defaultdict(list)
        for r in rows:
            if r["id"] == k and r["high"]:
                by_stakes[r["stakes"]].append(r["residual"])
        adj = v["dev_shrunk"] * k_elo * bt["scale"]
        players[k] = {**v, "adj_elo": adj, "adj_elo_unscaled": v["dev_shrunk"] * k_elo,
                      "by_stakes": {s: {"games": len(x), "res": float(np.mean(x))} for s, x in by_stakes.items()}}
        print(f"  {PLAYERS[k]}: big stage {v['res_high'] * k_elo:+.0f} Elo vs rating over {v['high_games']} games, "
              f"ordinary {v['res_ord'] * k_elo:+.0f} over {v['ord_games']}; difference {v['diff'] * k_elo:+.0f}, "
              f"weight {v['weight']:.0%} -> adjustment {adj:+.1f} Elo per game")
        for s, x in players[k]["by_stakes"].items():
            print(f"      {s}: {x['games']} games, {x['res'] * k_elo:+.0f} Elo vs rating")
    save_json(OUT / "experience.json", {
        "elo_per_score": k_elo, "shrinkage": {kk: vv for kk, vv in pe.items() if kk != "est"},
        "backtest": bt, "players": players, "split": SPLIT, "n_rows": len(rows),
        "n_high": sum(r["high"] for r in rows)})


if __name__ == "__main__":
    main()
