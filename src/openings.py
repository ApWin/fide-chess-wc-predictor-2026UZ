"""Opening repertoire matchup: which openings are likely, and who scores better in them.

1. Build each player's repertoire tree (position -> moves played), separately as White and Black.
   Games are weighted by recency (half-life 1 year); games from this title match count 3x.
   Classical games count 1x, rapid 0.5x (repertoires overlap, but classical prep matters most).
2. Walk the tree for each colour pairing. At every position the player to move picks a move in
   proportion to how often they played it there, smoothed with what elite players play there.
   This gives the most likely opening lines and opening families for each pairing.
3. For each player, score versus rating expectation in each opening family and colour,
   shrunk toward zero when there are few games.
   If Stockfish evaluations exist (data/evals.json), the edge instead comes from how the opening went:
   the player's expected score after move 20 minus at the start, by family and colour, relative to the
   player's own average with that colour. Results carry almost no opening signal; evaluations carry more.
4. Match adjustment per pairing = sum over families of P(family) * (edge of White player - edge of Black player).
"""
import io
from collections import defaultdict
from datetime import date

import chess
import chess.pgn
import numpy as np

import engine_data
from common import (DATA, OUT, PLAYERS, RAW, game_key, iter_raw_games, load_json, player_key, save_json,
                    time_class, to_int)
from game_model import probs
from simulate import MATCH_TAG, load_games

MAX_PLIES = 16
NAME_PLIES = 30
HALF_LIFE_YEARS = 1.0
MATCH_WEIGHT = 3.0
TC_WEIGHT = {"classical": 1.0, "rapid": 0.5}
ALPHA = 1.5          # strength of the elite-population prior at each tree node
MIN_LINE_P = 0.01
SHRINK_K = 12        # pseudo-games for shrinking opening performance
OPENING_PLY = 40     # judge how the opening went by the evaluation after move 20


# ---------- opening names ----------
def load_names():
    names = {}
    for f in sorted((DATA / "openings").glob("*.tsv")):
        for line in f.read_text().splitlines()[1:]:
            eco, name, pgn = line.split("\t")
            b = chess.Board()
            try:
                for tok in pgn.split():
                    if tok[0].isdigit():
                        continue
                    b.push_san(tok)
            except ValueError:
                continue
            names[b.epd()] = (eco, name)
    return names


def family(name):
    return name.split(":")[0].strip()


def classify(moves, names):
    b, best = chess.Board(), ("A00", "Unknown")
    for m in moves[:NAME_PLIES]:
        b.push(m)
        best = names.get(b.epd(), best)
    return best


# ---------- data ----------
def years_ago(d):
    try:
        y, m, dd = (int(x) for x in d.split(".")[:3])
        return (date(2026, 11, 25) - date(y, m, dd)).days / 365.25
    except (ValueError, AttributeError):
        return 2.0


def player_games(names):
    out = []
    for g in load_games():
        h = g.headers
        tc = h.get("TimeClass")
        if tc not in TC_WEIGHT or h.get("Result") not in ("1-0", "0-1", "1/2-1/2", "*"):
            continue
        moves = list(g.mainline_moves())
        if len(moves) < 6:
            continue
        in_match = MATCH_TAG in h.get("BroadcastTour", "")
        w = TC_WEIGHT[tc] * 0.5 ** (years_ago(h.get("Date", "")) / HALF_LIFE_YEARS)
        if in_match:
            w *= MATCH_WEIGHT
        eco, name = classify(moves, names)
        out.append({"white": player_key(h.get("White")), "black": player_key(h.get("Black")),
                    "white_name": h.get("White"), "black_name": h.get("Black"),
                    "we": to_int(h.get("WhiteElo")), "be": to_int(h.get("BlackElo")),
                    "result": h.get("Result"), "tc": tc, "date": h.get("Date", ""), "weight": w,
                    "moves": moves, "eco": eco, "name": name, "family": family(name), "in_match": in_match})
    return out


def population_tree():
    """Move frequencies by position over elite classical games (both 2650+)."""
    tree = defaultdict(lambda: defaultdict(float))
    seen = set()
    for f in sorted(RAW.glob("*.pgn")):
        for h, body in iter_raw_games(f.read_text()):
            we, be = to_int(h.get("WhiteElo")), to_int(h.get("BlackElo"))
            if not we or not be or min(we, be) < 2650 or time_class(h, body) != "classical":
                continue
            key = game_key(h, body)
            if key in seen:
                continue
            seen.add(key)
            g = chess.pgn.read_game(io.StringIO(body))
            if g is None:
                continue
            b = g.board()
            for i, m in enumerate(g.mainline_moves()):
                if i >= MAX_PLIES:
                    break
                tree[b.epd()][m.uci()] += 1
                b.push(m)
    return tree


def repertoire(games, player, colour):
    tree = defaultdict(lambda: defaultdict(float))
    for g in games:
        if g[colour] != player:
            continue
        b = chess.Board()
        for i, m in enumerate(g["moves"][:MAX_PLIES]):
            if (i % 2 == 0) == (colour == "white"):
                tree[b.epd()][m.uci()] += g["weight"]
            b.push(m)
    return tree


# ---------- matchup walk ----------
def walk(white_tree, black_tree, pop, names):
    lines = []

    def rec(board, p, path):
        trees = white_tree if board.turn == chess.WHITE else black_tree
        own = trees.get(board.epd(), {})
        prior = pop.get(board.epd(), {})
        total_own, total_prior = sum(own.values()), sum(prior.values())
        if len(path) >= MAX_PLIES or (total_own < 0.3 and total_prior < 3):
            lines.append((p, path))
            return
        cand = set(own) | set(prior)
        scores = {m: own.get(m, 0) + ALPHA * (prior.get(m, 0) / total_prior if total_prior else 0) for m in cand}
        z = sum(scores.values())
        for m, s in scores.items():
            q = p * s / z
            if q < MIN_LINE_P:
                lines.append((q, path + [m]))  # truncated line, still counted for its family
                continue
            board.push(chess.Move.from_uci(m))
            rec(board, q, path + [m])
            board.pop()

    rec(chess.Board(), 1.0, [])
    fam, out = defaultdict(float), []
    for p, path in lines:
        moves = [chess.Move.from_uci(u) for u in path]
        eco, name = classify(moves, names)
        fam[family(name)] += p
        out.append({"p": p, "eco": eco, "name": name, "san": san_line(moves)})
    out.sort(key=lambda x: -x["p"])
    # merge identical opening names
    merged = defaultdict(lambda: {"p": 0.0})
    for x in out:
        m = merged[x["name"]]
        m["p"] += x["p"]
        m.setdefault("eco", x["eco"])
        m.setdefault("san", x["san"])
        m["name"] = x["name"]
    return sorted(merged.values(), key=lambda x: -x["p"]), dict(sorted(fam.items(), key=lambda kv: -kv[1]))


def san_line(moves):
    b, parts = chess.Board(), []
    for i, m in enumerate(moves):
        if i % 2 == 0:
            parts.append(f"{i // 2 + 1}.")
        parts.append(b.san(m))
        b.push(m)
    return " ".join(parts)


# ---------- performance by family ----------
def family_performance(games, params, shrink_k=SHRINK_K):
    perf = defaultdict(lambda: {"n": 0, "w": 0.0, "res_w": 0.0, "score": 0.0})
    for g in games:
        if g["result"] not in ("1-0", "0-1", "1/2-1/2") or g["in_match"] or not g["we"] or not g["be"]:
            continue
        p = params.get(g["tc"], params["classical"])
        pw, pd, _ = probs([p[x] for x in ("beta", "white_adv", "a0", "a1")], [g["we"]], [g["be"]])
        exp_w = float(pw[0] + pd[0] / 2)
        s_w = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}[g["result"]]
        for colour, s, e in (("white", s_w, exp_w), ("black", 1 - s_w, 1 - exp_w)):
            k = g[colour]
            if not k:
                continue
            for key in ((k, colour, g["family"]), (k, "any", g["family"])):
                d = perf[key]
                d["n"] += 1
                d["w"] += g["weight"]
                d["res_w"] += g["weight"] * (s - e)
                d["score"] += s
    # A player's overall over/under-performance with a colour is general form, not opening strength,
    # so each family's edge is measured against the player's own average with that colour.
    overall = defaultdict(lambda: [0.0, 0.0])
    for (k, colour, _fam), d in perf.items():
        overall[(k, colour)][0] += d["res_w"]
        overall[(k, colour)][1] += d["w"]
    out = {}
    for key, d in perf.items():
        mean_res = d["res_w"] / d["w"] if d["w"] else 0.0
        base_res, base_w = overall[(key[0], key[1])]
        base = base_res / base_w if base_w else 0.0
        out[key] = {"n": d["n"], "score_pct": d["score"] / d["n"], "residual": mean_res,
                    "vs_own_average": mean_res - base,
                    "edge": d["n"] / (d["n"] + shrink_k) * (mean_res - base)}
    return out


def estimate_shrink_k(params, names):
    """Empirical-Bayes shrinkage: how much of 'player X does well in opening Y' is real?

    Over all elite classical games we compute, for every (player, colour, opening family) cell,
    the player's score vs expectation relative to their own average with that colour.
    Observed spread of those cell means = true spread + noise; noise is known from game-level variance.
    K = noise variance per game / true variance between cells.
    """
    p = [params["classical"][x] for x in ("beta", "white_adv", "a0", "a1")]
    cells, seen = defaultdict(list), set()
    for f in sorted(RAW.glob("*.pgn")):
        for h, body in iter_raw_games(f.read_text()):
            we, be = to_int(h.get("WhiteElo")), to_int(h.get("BlackElo"))
            res = h.get("Result")
            if (not we or not be or min(we, be) < 2600 or res not in ("1-0", "0-1", "1/2-1/2")
                    or time_class(h, body) != "classical"):
                continue
            key = game_key(h, body)
            if key in seen:
                continue
            seen.add(key)
            g = chess.pgn.read_game(io.StringIO(body))
            moves = list(g.mainline_moves()) if g else []
            if len(moves) < 10:
                continue
            fam = family(classify(moves, names)[1])
            pw, pd, _ = probs(p, [we], [be])
            e = float(pw[0] + pd[0] / 2)
            s = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}[res]
            cells[(h.get("White"), "white", fam)].append(s - e)
            cells[(h.get("Black"), "black", fam)].append((1 - s) - (1 - e))
    by_player = defaultdict(list)
    for (pl, col, _), v in cells.items():
        by_player[(pl, col)].extend(v)
    all_res = np.concatenate([np.array(v) for v in cells.values()])
    noise = float(np.var(all_res))
    devs, noise_parts = [], []
    for (pl, col, fam), v in cells.items():
        if len(v) < 4:
            continue
        n_all = len(by_player[(pl, col)])
        if n_all <= len(v):
            continue  # player only played this one opening: nothing to compare against
        devs.append(np.mean(v) - np.mean(by_player[(pl, col)]))
        # the cell is part of the player's own average, so the noise of the difference is smaller
        noise_parts.append(noise * (1 / len(v) - 1 / n_all))
    obs, exp_noise = float(np.var(devs)), float(np.mean(noise_parts))
    tau2 = max(obs - exp_noise, 1e-5)
    k = noise / tau2
    return {"cells": len(devs), "per_game_var": noise, "observed_var": obs, "noise_var": exp_noise,
            "true_var": tau2, "k": float(np.clip(k, 12, 400))}


SPLIT = "2025.07.01"   # backtest: edges from games before this date, results after it


def engine_records(names, games=None):
    """One record per analysed game: who played, the opening family, and White's gain in expected score
    from the start to after move 20 (Black's gain is minus that)."""
    games = engine_data.load() if games is None else games
    if not games:
        return None, None
    k = engine_data.fit_k(games)
    recs = []
    for g in games:
        if len(g["evals"]) <= OPENING_PLY:
            continue
        e = engine_data.es([g["evals"][0], g["evals"][OPENING_PLY]], k)
        recs.append({"white": g["wkey"] or g["white"], "black": g["bkey"] or g["black"],
                     "ours": bool(g["wkey"] or g["bkey"]), "gain_w": float(e[1] - e[0]),
                     "family": family(classify([chess.Move.from_uci(u) for u in g["opening_uci"].split()], names)[1]),
                     "elite": min(g["white_elo"], g["black_elo"]) >= 2600, "date": g["date"] or "????",
                     "we": g["white_elo"], "be": g["black_elo"], "result": g["result"],
                     "in_match": bool(g["wkey"] and g["bkey"] and (g["date"] or "") >= "2026.11.20")})
    return recs, k


def _cells(recs, weighted=False):
    """(player, colour, family) -> [(gain, weight)], plus (player, 'any', family)."""
    cells = defaultdict(list)
    for r in recs:
        w = 0.5 ** (years_ago(r["date"]) / HALF_LIFE_YEARS) if weighted else 1.0
        for colour, gain in (("white", r["gain_w"]), ("black", -r["gain_w"])):
            cells[(r[colour], colour, r["family"])].append((gain, w))
            cells[(r[colour], "any", r["family"])].append((gain, w))
    return cells


def engine_shrinkage(recs):
    """Empirical Bayes over elite players' (player, colour, family) cells, each measured against the
    player's own average with that colour: how much of the spread is real, and the matching K."""
    cells = {c: [g for g, _ in v] for c, v in _cells([r for r in recs if r["elite"] and not r["ours"]]).items()
             if c[1] != "any"}
    by_player = defaultdict(list)
    for (pl, col, _), v in cells.items():
        by_player[(pl, col)].extend(v)
    if not cells:
        return None
    noise = float(np.var(np.concatenate([np.array(v) for v in cells.values()])))
    devs, noise_parts = [], []
    for (pl, col, _), v in cells.items():
        n_all = len(by_player[(pl, col)])
        if len(v) < 4 or n_all <= len(v):
            continue
        devs.append(np.mean(v) - np.mean(by_player[(pl, col)]))
        noise_parts.append(noise * (1 / len(v) - 1 / n_all))
    if len(devs) < 30:
        return None
    obs, exp_noise = float(np.var(devs)), float(np.mean(noise_parts))
    tau2 = max(obs - exp_noise, 1e-7)
    return {"cells": len(devs), "per_game_var": noise, "observed_var": obs, "noise_var": exp_noise,
            "true_var": tau2, "k": float(np.clip(noise / tau2, 1, 400))}


def engine_edges(recs, shrink_k, weighted=False):
    """Shrunk opening edge per (player, colour, family): mean gain minus the player's own average gain with
    that colour, times n / (n + K)."""
    cells = _cells(recs, weighted)
    overall = defaultdict(lambda: [0.0, 0.0])
    for (pl, col, _), v in cells.items():
        for gain, w in v:
            overall[(pl, col)][0] += w * gain
            overall[(pl, col)][1] += w
    perf = {}
    for cell, v in cells.items():
        tot_w = sum(w for _, w in v)
        mean = sum(gain * w for gain, w in v) / tot_w
        base_s, base_w = overall[cell[:2]]
        dev = mean - base_s / base_w
        perf[cell] = {"n": len(v), "gain": mean, "vs_own_average": dev, "edge": len(v) / (len(v) + shrink_k) * dev}
    return perf


def engine_opening(names):
    """Who comes out of the opening better, by Stockfish's evaluation after move 20 (see engine_records)."""
    recs, k = engine_records(names)
    if not recs:
        return None
    sh = engine_shrinkage(recs)
    if not sh:
        print("engine: too few elite games analysed to check opening edges; using results instead")
        return None
    shrink = {**sh, "es_k": k}
    ours = [r for r in recs if r["ours"] and not r["in_match"]]
    return {"perf": engine_edges(ours, shrink["k"], weighted=True), "shrinkage": shrink}


def engine_backtest(names, params):
    """Do opening edges measured before SPLIT predict results after it, beyond ratings?

    For each elite game after SPLIT: y = White's score minus the rating model's expectation;
    x = White's edge as White in that family minus Black's edge as Black, from earlier games only.
    Slope 1 = the edge is worth what the model says; slope 0 = no predictive value.
    """
    recs, _ = engine_records(names)
    if not recs:
        return None
    train = [r for r in recs if r["date"] < SPLIT and not r["date"].startswith("?") and not r["in_match"]]
    test = [r for r in recs if r["date"] >= SPLIT and not r["date"].startswith("?") and r["elite"]
            and not r["in_match"]]
    sh = engine_shrinkage(train)
    if not sh:
        return None
    perf = engine_edges(train, sh["k"])
    p = [params["classical"][x] for x in ("beta", "white_adv", "a0", "a1")]
    xs, ys, xs_raw = [], [], []
    for r in test:
        ew, eb = edge(perf, r["white"], "white", r["family"]), edge(perf, r["black"], "black", r["family"])
        if not ew[1] and not eb[1]:
            continue
        pw, pd, _ = probs(p, [r["we"]], [r["be"]])
        ys.append({"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}[r["result"]] - float(pw[0] + pd[0] / 2))
        xs.append(ew[0] - eb[0])
        xs_raw.append(r["gain_w"])
    x, y = np.array(xs), np.array(ys)
    if len(y) < 100:
        return None
    X = np.column_stack([np.ones(len(y)), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    cov = np.linalg.inv(X.T @ X) * resid.var(ddof=2)
    # sanity check of the units: the gain after move 20 in the test games themselves should carry through
    # to the result with a slope near 1
    Xr = np.column_stack([np.ones(len(y)), np.array(xs_raw)])
    br, *_ = np.linalg.lstsq(Xr, y, rcond=None)
    return {"split": SPLIT, "games": len(y), "train_k": sh["k"], "slope": float(beta[1]),
            "se": float(np.sqrt(cov[1, 1])), "x_sd": float(x.std()), "same_game_gain_slope": float(br[1])}


def edge(perf, player, colour, fam):
    for c in (colour, "any"):
        d = perf.get((player, c, fam))
        if d:
            return d["edge"], d["n"]
    return 0.0, 0


def main():
    names = load_names()
    games = player_games(names)
    params = load_json(DATA / "model_params.json")
    from time_pressure import elo_per_score
    k_elo = elo_per_score(params["classical"])
    print(f"{len(games)} games with openings ({sum(g['in_match'] for g in games)} from this match)")
    pop = population_tree()
    print(f"elite population tree: {len(pop)} positions")
    shrink = estimate_shrink_k(params, names)
    print(f"shrinkage from {shrink['cells']} elite player-opening cells: observed spread {shrink['observed_var']:.4f}, "
          f"noise {shrink['noise_var']:.4f}, true {shrink['true_var']:.5f} -> K = {shrink['k']:.0f} games")
    perf = family_performance(games, params, shrink["k"])
    eng = engine_opening(names)
    if eng:
        es = eng["shrinkage"]
        print(f"engine opening check over {es['cells']} elite cells: observed {es['observed_var']:.2e}, "
              f"noise {es['noise_var']:.2e}, real share {es['true_var'] / es['observed_var']:.0%} -> K = {es['k']:.0f} games")
        bt = engine_backtest(names, params) or {"games": 0, "slope": 1.0, "se": float("inf"), "split": SPLIT,
                                                 "same_game_gain_slope": float("nan")}
        bt["scale"] = engine_data.calibration_scale(bt["slope"], bt["se"])
        eng["backtest"] = bt
        for v in eng["perf"].values():
            v["edge_unscaled"] = v["edge"]
            v["edge"] *= bt["scale"]
        print(f"backtest: edges from games before {bt['split']} vs results after it ({bt['games']} games): "
              f"slope {bt['slope']:.2f} +- {bt['se']:.2f} (1 = worth what the model says, 0 = nothing); "
              f"gain after move 20 -> same-game result slope {bt['same_game_gain_slope']:.2f}; "
              f"keep {bt['scale']:.0%} of the edge")
    used = eng["perf"] if eng else perf

    report = {"pairings": {}, "repertoire": {}, "match_games": [], "elo_per_score": k_elo, "shrinkage": shrink,
              "engine_shrinkage": eng["shrinkage"] if eng else None,
              "engine_backtest": eng.get("backtest") if eng else None, "edge_source": "engine" if eng else "results"}
    keys = list(PLAYERS)
    for wk in keys:
        bk = [k for k in keys if k != wk][0]
        lines, fams = walk(repertoire(games, wk, "white"), repertoire(games, bk, "black"), pop, names)
        rows, total = [], 0.0
        for fam, p in list(fams.items())[:12]:
            ew, nw = edge(used, wk, "white", fam)
            eb, nb = edge(used, bk, "black", fam)
            total += p * (ew - eb)
            rows.append({"family": fam, "p": p, "white_edge": ew, "white_n": nw, "black_edge": eb, "black_n": nb,
                         "white_edge_results": edge(perf, wk, "white", fam)[0],
                         "black_edge_results": edge(perf, bk, "black", fam)[0]})
        report["pairings"][f"{wk}_white"] = {
            "white": wk, "black": bk, "top_lines": lines[:10], "families": rows,
            "adj_score": total, "adj_elo": total * k_elo}
        print(f"\n{PLAYERS[wk]} (White) vs {PLAYERS[bk]} (Black): most likely opening families")
        for r in rows[:7]:
            print(f"  {r['p']:5.1%}  {r['family']:38s} edge {PLAYERS[wk]} {r['white_edge']:+.3f} (n={r['white_n']}), "
                  f"{PLAYERS[bk]} {r['black_edge']:+.3f} (n={r['black_n']})")
        print("  most likely lines:")
        for x in lines[:4]:
            print(f"  {x['p']:5.1%}  {x['name'][:60]:60s} {x['san']}")
        print(f"  opening edge for {PLAYERS[wk]}: {total:+.3f} score/game = {total * k_elo:+.1f} Elo")

    for k in keys:
        rep = {}
        for colour in ("white", "black"):
            fams = defaultdict(lambda: {"w": 0.0, "n": 0})
            for g in games:
                if g[colour] == k:
                    fams[g["family"]]["w"] += g["weight"]
                    fams[g["family"]]["n"] += 1
            tot = sum(v["w"] for v in fams.values()) or 1
            rep[colour] = [{"family": f, "share": v["w"] / tot, "n": v["n"],
                            **({kk: perf[(k, colour, f)][kk] for kk in ("score_pct", "residual", "edge", "vs_own_average")}
                               if (k, colour, f) in perf else {}),
                            **({"engine_gain": used[(k, colour, f)]["gain"],
                                "engine_vs_own": used[(k, colour, f)]["vs_own_average"],
                                "engine_games": used[(k, colour, f)]["n"]}
                               if eng and (k, colour, f) in used else {})}
                           for f, v in sorted(fams.items(), key=lambda kv: -kv[1]["w"])[:10]]
        report["repertoire"][k] = rep
    report["match_games"] = [{"white": g["white_name"], "black": g["black_name"], "result": g["result"],
                              "eco": g["eco"], "name": g["name"], "san": san_line(g["moves"][:16])}
                             for g in games if g["in_match"]]
    for g in report["match_games"]:
        print(f"match: {g['white']} - {g['black']} {g['result']}: {g['name']}")
    save_json(OUT / "openings.json", report)


if __name__ == "__main__":
    main()
