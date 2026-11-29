"""Time-pressure profile for each player, compared with the typical elite player.

From [%clk] comments in classical games we measure, per player-side of each game:
  - whether the clock fell below 10 minutes (and below 5) at any point
  - clock left at moves 20 / 30 / 40, and seconds spent on moves 1-15 (preparation proxy)
  - result versus what the rating model expected (residual)

The baseline is every classical game in the downloaded events where both players are 2600+.

Match adjustment (Elo points, per player):
    adj = P(time trouble)_player * cost_player  -  P(time trouble)_pop * cost_pop
    cost = score vs expected in time-trouble games  -  score vs expected in other games
Using the difference keeps general form (over- or under-performing the rating) out of this feature.
P(time trouble) is the population rate plus the player's excess over their own opponents in the
same games, which cancels out differences in time control between events.
Both are shrunk toward the population (fewer games -> closer to average).

If engine evaluations exist (data/evals.json from src/engine_eval.py), the player's cost comes from
move quality instead: how much more expected score they shed per move with under 10 minutes left than with
more time at the same stage of the game, compared with elite players. That is far less noisy than results.
The frequency part still uses the results-based population cost, which is measured on thousands of games.
"""
import re
from collections import defaultdict

import numpy as np

import engine_data
from common import (DATA, OUT, PLAYERS, RAW, game_key, iter_raw_games, load_json, player_key, save_json,
                    time_class, to_int)
from game_model import probs

TT = 600      # 10 minutes
TT_SEVERE = 300
MIN_ELO = 2600

_MOVE = re.compile(r"(\d+)(\.\.\.|\.)\s*([^\s{]+)\s*\{([^}]*)\}")
_CLK = re.compile(r"\[%clk (\d+):(\d+):(\d+(?:\.\d+)?)\]")


def side_clocks(movetext):
    """Return {'white': [(move_no, secs)], 'black': [...]} from a PGN movetext."""
    out = {"white": [], "black": []}
    for num, dots, _san, comment in _MOVE.findall(movetext):
        m = _CLK.search(comment)
        if not m:
            continue
        h, mi, s = m.groups()
        out["white" if dots == "." else "black"].append((int(num), int(h) * 3600 + int(mi) * 60 + float(s)))
    return out


def clock_at(clocks, move_no):
    best = None
    for n, s in clocks:
        if n <= move_no:
            best = s
    return best


def side_record(clocks, opp_clocks):
    if len(clocks) < 15:
        return None
    secs = [s for _, s in clocks]
    start = secs[0]
    first_tt = next((n for n, s in clocks if s < TT), None)
    rec = {
        "tt": first_tt is not None,
        "tt_severe": any(s < TT_SEVERE for s in secs),
        "tt_move": first_tt,
        "opp_tt": any(s < TT for _, s in opp_clocks),
        "clk20": clock_at(clocks, 20), "clk30": clock_at(clocks, 30), "clk40": clock_at(clocks, 40),
        "opening_time": start - (clock_at(clocks, 15) or start),
        "moves": clocks[-1][0],
    }
    o30 = clock_at(opp_clocks, 30)
    rec["clock_edge30"] = (rec["clk30"] - o30) if rec["clk30"] is not None and o30 is not None else None
    return rec


def collect():
    params = load_json(DATA / "model_params.json")["classical"]
    p = [params[x] for x in ("beta", "white_adv", "a0", "a1")]
    seen, rows = set(), []
    files = sorted(RAW.glob("*.pgn"))
    for f in files:
        for h, body in iter_raw_games(f.read_text()):
            res = h.get("Result")
            if res not in ("1-0", "0-1", "1/2-1/2") or time_class(h, body) != "classical":
                continue
            we, be = to_int(h.get("WhiteElo")), to_int(h.get("BlackElo"))
            if not we or not be:
                continue
            key = game_key(h, body)
            if key in seen:
                continue
            seen.add(key)
            cl = side_clocks(body)
            pw, pd, pb = probs(p, [we], [be])
            exp_white = float(pw[0] + pd[0] / 2)
            s_white = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}[res]
            for side, opp, elo, oelo, exp, score in (("white", "black", we, be, exp_white, s_white),
                                                     ("black", "white", be, we, 1 - exp_white, 1 - s_white)):
                rec = side_record(cl[side], cl[opp])
                if rec is None:
                    continue
                rec.update(player=player_key(h.get(side.capitalize())), name=h.get(side.capitalize()),
                           elo=elo, opp_elo=oelo,
                           expected=exp, score=score, residual=score - exp, colour=side,
                           date=h.get("Date", ""), event=h.get("Event", ""),
                           opponent=h.get("Black" if side == "white" else "White"))
                rows.append(rec)
    return rows


def elo_per_score(params):
    """How many Elo points one unit of expected score is worth near an even game (for converting residuals)."""
    p = [params[x] for x in ("beta", "white_adv", "a0", "a1")]
    def es(d):
        pw, pd, _ = probs(p, [2740 + d / 2], [2740 - d / 2])
        return pw[0] + pd[0] / 2
    slope = (es(10) - es(-10)) / 20  # score per Elo
    return 1 / slope


def summarize(rows, label):
    n = len(rows)
    if n == 0:
        return {"n": 0}
    arr = lambda k: np.array([r[k] for r in rows if r[k] is not None], float)  # noqa: E731
    tt = [r for r in rows if r["tt"]]
    ntt = [r for r in rows if not r["tt"]]
    opp_tt = [r for r in rows if r["opp_tt"] and not r["tt"]]
    return {
        "label": label, "n": n,
        "tt_rate": len(tt) / n,
        "opp_tt_rate": float(np.mean([r["opp_tt"] for r in rows])),
        "tt_severe_rate": float(np.mean(arr("tt_severe"))),
        "tt_move_median": float(np.median([r["tt_move"] for r in tt])) if tt else None,
        "clk20_min": float(np.median(arr("clk20")) / 60), "clk30_min": float(np.median(arr("clk30")) / 60),
        "clk40_min": float(np.median(arr("clk40")) / 60) if len(arr("clk40")) else None,
        "clock_edge30_min": float(np.median(arr("clock_edge30")) / 60) if len(arr("clock_edge30")) else None,
        "opening_time_min": float(np.median(arr("opening_time")) / 60),
        "n_tt": len(tt),
        "residual_tt": float(np.mean([r["residual"] for r in tt])) if tt else None,
        "residual_no_tt": float(np.mean([r["residual"] for r in ntt])) if ntt else None,
        "residual_opp_tt": float(np.mean([r["residual"] for r in opp_tt])) if opp_tt else None,
        "n_opp_tt": len(opp_tt),
        "lost_when_tt": float(np.mean([r["score"] == 0 for r in tt])) if tt else None,
        "won_when_opp_tt": float(np.mean([r["score"] == 1 for r in opp_tt])) if opp_tt else None,
    }


def measure_shrinkage(rows):
    """Empirical Bayes over elite players with 20+ classical games: how much of the between-player
    spread in (a) time-trouble excess and (b) time-trouble cost is real rather than noise?
    Returns the true variance and per-game noise for each, so each player's weight is
    true_var / (true_var + noise/n)."""
    by = defaultdict(list)
    for r in rows:
        if r["elo"] >= MIN_ELO and r["opp_elo"] >= MIN_ELO:
            by[r["name"]].append(r)
    exc, exc_noise, cost, cost_noise = [], [], [], []
    for rs in by.values():
        n = len(rs)
        if n < 20:
            continue
        tt = np.array([r["tt"] for r in rs], float)
        ott = np.array([r["opp_tt"] for r in rs], float)
        exc.append(tt.mean() - ott.mean())
        exc_noise.append(np.var(tt - ott) / n)
        res = np.array([r["residual"] for r in rs])
        a, b = res[tt == 1], res[tt == 0]
        if len(a) >= 5 and len(b) >= 5:
            cost.append(a.mean() - b.mean())
            cost_noise.append(np.var(res) * (1 / len(a) + 1 / len(b)))
    out = {}
    for name, vals, noise in (("excess", exc, exc_noise), ("cost", cost, cost_noise)):
        obs, nz = float(np.var(vals)), float(np.mean(noise))
        out[name] = {"players": len(vals), "observed_var": obs, "noise_var": nz,
                     "true_var": max(obs - nz, 1e-6), "mean": float(np.mean(vals))}
    return out


BUCKETS = (("More than 30 min", 1800, 1e9), ("10 to 30 min", 600, 1800),
           ("5 to 10 min", 300, 600), ("Under 5 min", 0, 300))
WINDOW = (21, 60)      # compare time-trouble moves with other moves from the same stage of the game
MISTAKE = 0.05         # a move that drops 5% or more of expected score


def _ratio(per_game):
    """Mean per move over games, with a variance that treats each game as one cluster of moves."""
    s = np.array([a for a, _ in per_game], float)
    n = np.array([b for _, b in per_game], float)
    tot = n.sum()
    if tot == 0:
        return None, None, 0
    m = s.sum() / tot
    return float(m), float(((s - m * n) ** 2).sum() / tot ** 2), int(tot)


def engine_time_trouble(min_games=20, min_tt_moves=40, min_tt_games=5, games=None):
    """How much worse moves get under 10 minutes, measured with Stockfish.

    For each player: extra expected score lost per move made with under 10 minutes on the clock, compared
    with the same player's moves with more time in the same game (moves 21-60 only). Taking the
    difference keeps general strength, form and how hard that game was out of it. Empirical Bayes over
    elite players with 20+ analysed games says how much of the spread between players is real.
    """
    games = engine_data.load() if games is None else games
    if not games:
        return None
    k = engine_data.fit_k(games)
    lo, hi = WINDOW
    per = defaultdict(lambda: {"tt": [], "ok": [], "tt_moves": [], "games": 0})
    chart = defaultdict(lambda: defaultdict(lambda: {"loss": [], "cp": []}))
    for g in games:
        elite = min(g["white_elo"], g["black_elo"]) >= MIN_ELO
        acc = defaultdict(lambda: [0.0, 0, 0.0, 0])
        for mv in engine_data.moves(g, k):
            if mv["clock"] is None:
                continue
            who = mv["key"] or (mv["name"] if elite else None)
            groups = ([mv["key"]] if mv["key"] else []) + (["elite"] if elite else [])
            if mv["move_no"] >= 16:
                b = next(name for name, a, z in BUCKETS if a <= mv["clock"] < z)
                for grp in groups:
                    chart[grp][b]["loss"].append(mv["loss"])
                    if mv["cp_loss"] is not None:
                        chart[grp][b]["cp"].append(mv["cp_loss"])
            if who and lo <= mv["move_no"] <= hi:
                a = acc[who]
                if mv["clock"] < TT:
                    a[0] += mv["loss"]
                    a[1] += 1
                else:
                    a[2] += mv["loss"]
                    a[3] += 1
        for who, (s_tt, n_tt, s_ok, n_ok) in acc.items():
            d = per[who]
            d["games"] += 1
            d["tt"].append((s_tt, n_tt))
            d["ok"].append((s_ok, n_ok))
            if n_tt:
                d["tt_moves"].append(n_tt)

    stats = {}
    for who, d in per.items():
        m_tt, _, n_tt = _ratio(d["tt"])
        m_ok, _, n_ok = _ratio(d["ok"])
        # Within-game comparison: only games where the player got into time trouble, time-trouble moves vs
        # the same player's other moves in that game. A player who rarely gets short of time tends to do so
        # in the hardest games; comparing inside the game keeps that difficulty out of the measure.
        pairs = [(st / nt - so / no, nt) for (st, nt), (so, no) in zip(d["tt"], d["ok"]) if nt >= 1 and no >= 3]
        if m_tt is None or m_ok is None or len(pairs) < 2:
            continue
        diff = np.array([x for x, _ in pairs])
        wts = np.array([w for _, w in pairs], float)
        extra = float((wts * diff).sum() / wts.sum())
        g = len(pairs)
        noise = float((wts ** 2 * (diff - extra) ** 2).sum() / wts.sum() ** 2 * g / (g - 1))
        stats[who] = {"games": d["games"], "tt_games": g, "tt_moves": n_tt, "ok_moves": n_ok,
                      "loss_tt": m_tt, "loss_ok": m_ok, "extra": extra, "noise": noise,
                      "tt_moves_per_tt_game": float(np.mean(d["tt_moves"])) if d["tt_moves"] else 0.0}
    pool = [s for who, s in stats.items()
            if who not in PLAYERS and s["games"] >= min_games and s["tt_moves"] >= min_tt_moves
            and s["tt_games"] >= min_tt_games]
    if len(pool) < 10:
        print(f"engine: only {len(pool)} elite players with enough analysed games; not using engine data")
        return None
    extra = np.array([s["extra"] for s in pool])
    obs, nz = float(np.var(extra)), float(np.mean([s["noise"] for s in pool]))
    tau2 = max(obs - nz, 1e-9)
    mu = float(np.mean(extra))
    tt_moves_pop = float(np.mean([s["tt_moves_per_tt_game"] for s in pool]))
    shrink = {"players": len(pool), "observed_var": obs, "noise_var": nz, "true_var": tau2, "mean": mu}

    everyone = {}
    for who, s in stats.items():
        # with fewer than 5 time-trouble games the noise estimate itself is unreliable, so trust it not at all
        w = tau2 / (tau2 + s["noise"]) if s["tt_games"] >= 5 else 0.0
        dev = w * (s["extra"] - mu)
        everyone[who] = {**s, "weight": w, "extra_shrunk": mu + dev,
                         # extra points lost per game in which the player gets into time trouble, vs elite average
                         "cost_dev_per_tt_game": -s["tt_moves_per_tt_game"] * dev}
    players = {key: everyone[key] for key in PLAYERS if key in everyone}
    buckets = {grp: {b: {"loss_per_move": float(np.mean(v["loss"])),
                         "acpl": float(np.mean(v["cp"])) if v["cp"] else None,
                         "mistake_rate": float(np.mean(np.array(v["loss"]) >= MISTAKE)),
                         "moves": len(v["loss"])}
                     for b, v in by.items() if len(v["loss"]) >= 30}
               for grp, by in chart.items()}
    return {"k": k, "games": len(games), "shrinkage": shrink, "players": players, "everyone": everyone,
            "by_clock": buckets,
            "pop": {"extra": mu, "tt_moves_per_tt_game": tt_moves_pop, "cost_per_tt_game": -mu * tt_moves_pop}}


SPLIT = "2025.07.01"   # backtest: measure habits before this date, check results after it


def ident(name):
    return player_key(name) or name


def frequency_features(rows):
    """Per player (key or name): modelled P(time trouble) and the frequency adjustment in score per game,
    computed exactly as in main() but from the given rows only."""
    elite = [r for r in rows if r["elo"] >= MIN_ELO and r["opp_elo"] >= MIN_ELO]
    pop = summarize(elite, "pop")
    pop_cost = pop["residual_tt"] - pop["residual_no_tt"]
    ex = measure_shrinkage(rows)["excess"]
    by = defaultdict(list)
    for r in elite:
        by[ident(r["name"])].append(r)
    out = {}
    for who, rs in by.items():
        if len(rs) < 10:
            continue
        d = np.array([r["tt"] for r in rs], float) - np.array([r["opp_tt"] for r in rs], float)
        w = ex["true_var"] / (ex["true_var"] + max(np.var(d), 0.05) / len(rs))
        p_tt = float(np.clip(pop["tt_rate"] + w * (d.mean() - ex["mean"]), 0.02, 0.98))
        out[who] = {"p_tt": p_tt, "freq_adj": (p_tt - pop["tt_rate"]) * pop_cost}
    return out, pop["tt_rate"], pop_cost


def backtest(rows):
    """Do time habits measured before SPLIT predict results after it, beyond what ratings expected?

    For every elite game after SPLIT: y = White's score minus the rating model's expectation, and
    x = (White's predicted adjustment - Black's), from habits measured on earlier games only.
    If the feature is right and ratings don't already contain it, the slope of y on x is 1; if ratings
    already account for it, the slope is 0. Fitted separately for the frequency and move-quality parts.
    """
    train = [r for r in rows if r["date"] < SPLIT and not r["date"].startswith("?")]
    test = [r for r in rows if r["date"] >= SPLIT and not r["date"].startswith("?") and r["colour"] == "white"
            and r["elo"] >= MIN_ELO and r["opp_elo"] >= MIN_ELO]
    freq, pop_tt, _ = frequency_features(train)
    eng_games = engine_data.load()
    eng = None
    if eng_games:
        eng = engine_time_trouble(games=[g for g in eng_games if (g["date"] or "?") < SPLIT
                                         and not (g["date"] or "?").startswith("?")])
    xs_f, xs_q, ys = [], [], []
    for r in test:
        w, b = ident(r["name"]), ident(r["opponent"])
        if w not in freq and b not in freq:
            continue
        fw, fb = freq.get(w, {"p_tt": pop_tt, "freq_adj": 0.0}), freq.get(b, {"p_tt": pop_tt, "freq_adj": 0.0})
        xs_f.append(fw["freq_adj"] - fb["freq_adj"])
        q = 0.0
        if eng:
            for who, f, sign in ((w, fw, 1), (b, fb, -1)):
                e = eng["everyone"].get(who)
                if e:
                    q += sign * f["p_tt"] * e["cost_dev_per_tt_game"]
        xs_q.append(q)
        ys.append(r["residual"])
    y = np.array(ys)
    out = {"split": SPLIT, "games": len(y), "train_players": len(freq)}
    if len(y) < 100:
        out["frequency"] = {"slope": 1.0, "se": float("inf"), "x_sd": 0.0}
        return out
    cols = [("frequency", np.array(xs_f))] + ([("quality", np.array(xs_q))] if eng else [])
    X = np.column_stack([np.ones(len(y))] + [c for _, c in cols])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    cov = np.linalg.inv(X.T @ X) * resid.var(ddof=X.shape[1])
    for i, (name, c) in enumerate(cols, 1):
        out[name] = {"slope": float(beta[i]), "se": float(np.sqrt(cov[i, i])), "x_sd": float(c.std())}
    if eng:
        out["quality_players"] = eng["shrinkage"]["players"]
    return out


def main():
    params = load_json(DATA / "model_params.json")["classical"]
    rows = collect()
    elite = [r for r in rows if r["elo"] >= MIN_ELO and r["opp_elo"] >= MIN_ELO]
    pop = summarize(elite, "elite 2600+")
    k_elo = elo_per_score(params)
    report = {"population": pop, "players": {}, "elo_per_score": k_elo,
              "thresholds": {"tt_seconds": TT, "severe_seconds": TT_SEVERE}}
    pop_cost = pop["residual_tt"] - pop["residual_no_tt"]
    pop["cost"] = pop_cost
    shrink = measure_shrinkage(rows)
    report["shrinkage"] = shrink
    print(f"Population (classical, both 2600+): {pop['n']} player-games, time trouble in {pop['tt_rate']:.0%}, "
          f"cost of time trouble {pop_cost:+.3f} score/game")
    for k, v in shrink.items():
        print(f"  between-player spread in {k} ({v['players']} players): observed {v['observed_var']:.4f}, "
              f"noise {v['noise_var']:.4f} -> real {v['true_var']:.4f}")
    eng = engine_time_trouble()
    report["engine"] = eng
    if eng:
        sh = eng["shrinkage"]
        print(f"Engine: {eng['games']} games, expected score = 1/(1+exp(-{eng['k']:.5f}*cp)). Extra loss per move "
              f"under 10 min (moves {WINDOW[0]}-{WINDOW[1]}): elite mean {sh['mean']:+.4f}; spread over "
              f"{sh['players']} players observed {sh['observed_var']:.2e}, noise {sh['noise_var']:.2e} -> "
              f"real share {sh['true_var'] / sh['observed_var']:.0%}")
        print(f"  elite: {eng['pop']['tt_moves_per_tt_game']:.1f} moves under 10 min per time-trouble game, "
              f"engine cost {eng['pop']['cost_per_tt_game']:+.3f} per such game (results-based {pop_cost:+.3f})")

    bt = backtest(rows)
    for part in ("frequency", "quality"):
        if part in bt:
            bt[part]["scale"] = engine_data.calibration_scale(bt[part]["slope"], bt[part]["se"])
            print(f"backtest {part}: slope {bt[part]['slope']:.2f} +- {bt[part]['se']:.2f} over {bt['games']} later "
                  f"games -> keep {bt[part]['scale']:.0%} of this part")
    report["backtest"] = bt
    scale_f = bt["frequency"]["scale"]
    scale_q = bt["quality"]["scale"] if "quality" in bt else 1.0

    for k, name in PLAYERS.items():
        mine = [r for r in rows if r["player"] == k]
        recent = [r for r in mine if r["date"] >= "2025"]
        s = summarize(mine, name)
        s["recent"] = summarize(recent, f"{name} since 2025")
        # Shrink toward population.
        tt = np.array([r["tt"] for r in mine], float)
        ott = np.array([r["opp_tt"] for r in mine], float)
        s["tt_excess"] = s["tt_rate"] - s["opp_tt_rate"]
        ex = shrink["excess"]
        w_rate = ex["true_var"] / (ex["true_var"] + np.var(tt - ott) / s["n"])
        p_tt = float(np.clip(pop["tt_rate"] + w_rate * (s["tt_excess"] - ex["mean"]), 0.02, 0.98))
        own_cost = (s["residual_tt"] - s["residual_no_tt"]) if s["residual_tt"] is not None and s["residual_no_tt"] is not None else pop_cost
        s["cost"] = own_cost
        res = np.array([r["residual"] for r in mine])
        n_tt, n_ok = max(s["n_tt"], 1), max(s["n"] - s["n_tt"], 1)
        co = shrink["cost"]
        w_eff = co["true_var"] / (co["true_var"] + np.var(res) * (1 / n_tt + 1 / n_ok))
        cost_source = "results"
        cost = w_eff * own_cost + (1 - w_eff) * pop_cost
        if eng and k in eng["players"]:
            e = eng["players"][k]
            cost_source, w_eff = "engine", e["weight"]
            cost = pop_cost + e["cost_dev_per_tt_game"]
        # adj = p_tt * cost - pop_tt * pop_cost, split into a frequency part and a move-quality part,
        # each scaled by what the backtest says it is worth beyond ratings
        freq = (p_tt - pop["tt_rate"]) * pop_cost
        qual = p_tt * (cost - pop_cost)
        adj_score = scale_f * freq + scale_q * qual
        s["shrunk"] = {"p_tt": p_tt, "cost_score": cost, "weight_rate": w_rate, "weight_cost": w_eff,
                       "cost_source": cost_source, "adj_score_per_game": adj_score, "adj_elo": adj_score * k_elo,
                       "adj_elo_frequency": scale_f * freq * k_elo, "adj_elo_quality": scale_q * qual * k_elo,
                       "unscaled_elo_frequency": freq * k_elo, "unscaled_elo_quality": qual * k_elo}
        s["games"] = [{kk: r[kk] for kk in ("date", "event", "opponent", "colour", "score", "expected", "tt",
                                              "tt_move", "clk30", "clk40", "opening_time")} for r in mine]
        report["players"][k] = s
        print(f"\n{name}: {s['n']} classical games with clocks")
        print(f"  time trouble (<10 min): {s['tt_rate']:.0%} of games vs {s['opp_tt_rate']:.0%} for their opponents "
              f"in the same games; <5 min: {s['tt_severe_rate']:.0%}; usually from move {s['tt_move_median']}")
        print(f"  median clock left: move 20 {s['clk20_min']:.0f} min, move 30 {s['clk30_min']:.0f} min, "
              f"move 40 {s['clk40_min']:.0f} min; time on moves 1-15: {s['opening_time_min']:.1f} min")
        if s["residual_tt"] is not None:
            print(f"  score vs expected: in time trouble {s['residual_tt']:+.3f} (n={s['n_tt']}), "
                  f"otherwise {s['residual_no_tt']:+.3f}; when only opponent in time trouble "
                  f"{(s['residual_opp_tt'] or 0):+.3f} (n={s['n_opp_tt']})")
        print(f"  cost of time trouble: {s['cost']:+.3f} score/game (population {pop_cost:+.3f}); "
              f"weight on own data: frequency {w_rate:.0%}, cost {w_eff:.0%}; "
              f"modelled P(time trouble) {s['shrunk']['p_tt']:.0%}")
        if eng and k in eng["players"]:
            e = eng["players"][k]
            print(f"  engine: loss per move {e['loss_tt']:.4f} under 10 min vs {e['loss_ok']:.4f} otherwise "
                  f"(extra {e['extra']:+.4f}, elite {eng['shrinkage']['mean']:+.4f}; {e['tt_moves']} moves); "
                  f"weight {e['weight']:.0%}; {e['tt_moves_per_tt_game']:.1f} moves in time trouble per such game")
        print(f"  match adjustment: {s['shrunk']['adj_elo']:+.1f} Elo per game "
              f"(frequency {s['shrunk']['adj_elo_frequency']:+.1f}, move quality {s['shrunk']['adj_elo_quality']:+.1f})")

    save_json(OUT / "time_pressure.json", report)


if __name__ == "__main__":
    main()
