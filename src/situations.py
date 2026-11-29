"""Match-situation effects: how results change with what happened before in the same event.

1. After a loss. In individual events (round robins, Swiss opens, team events), a player's score in their
   next classical game compared with the rating model, after a loss versus after a draw (and after a win).
   Measuring against "after a draw" cancels any general bias of the rating model in these events.
2. Must win. In two-game knockout matches (FIDE World Cups), the second classical game after a decisive
   first game: the leader needs only a draw, the other player must win. Observed results are compared with
   what the rating model expects, and with second games after a drawn first game as a control.

Both effects are measured over all elite players. For Gukesh and Sindarov we then check whether their own
reaction to a loss differs from the elite average more than luck would explain (empirical Bayes), and
whether the after-loss effect is stable between games before and after July 2025.

Output: output/situations.json, read by forecast.py and simulate.py.
"""
from collections import defaultdict

import numpy as np

from common import DATA, OUT, RAW, game_key, iter_raw_games, load_json, player_key, save_json, time_class, to_int
from game_model import probs

MIN_ELO = 2550           # both players, for the after-loss analysis (the game model's own population)
KO_MIN_ELO = 2500        # both players, for knockout second games (World Cups have fewer elite pairings)
SPLIT = "2025.07.01"
PSEUDO = 10              # pseudo-games pulling the knockout outcome ratios toward 1
SCORE = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}


def _order_key(h):
    rnd = (h.get("Round") or "").split(".")[0]
    return (h.get("UTCDate") or h.get("Date") or "", int(rnd) if rnd.isdigit() else 0, h.get("UTCTime") or "")


def _events():
    tours = load_json(DATA / "tours.json")
    for tid, name in tours.items():
        f = RAW / f"{tid}.pgn"
        if not f.exists():
            continue
        games = []
        for h, body in iter_raw_games(f.read_text()):
            if h.get("Result") not in SCORE or time_class(h, body) != "classical":
                continue
            we, be = to_int(h.get("WhiteElo")), to_int(h.get("BlackElo"))
            if not we or not be:
                continue
            games.append((h, body, we, be))
        yield name, games


def kind(name):
    n = name.lower()
    if "world cup" in n and "team" not in n:
        return "knockout"
    if "championship" in n and ("2024" in n or "2026" in n) and "team" not in n and "rapid" not in n:
        return "title_match"
    if " vs " in n:
        return "match"
    return "event"


def collect(params):
    p = [params[x] for x in ("beta", "white_adv", "a0", "a1")]
    after, ko, seen_after, seen_ko = [], [], set(), set()
    for name, games in _events():
        k = kind(name)
        games.sort(key=lambda g: _order_key(g[0]))
        if k == "event":
            # Round robins (14 or fewer players) pair players regardless of score, like a match does.
            # Swiss and team events pair winners with winners, which biases "after a win" downward.
            n_players = len({g[0].get(s) for g in games for s in ("White", "Black")})
            rr = n_players <= 14
            last = {}
            for h, body, we, be in games:
                key = game_key(h, body)
                pw, pd, _ = probs(p, [we], [be])
                exp_w, pdraw = float(pw[0] + pd[0] / 2), float(pd[0])
                s_w = SCORE[h["Result"]]
                for side, opp, elo, oelo, s, e in (("White", "Black", we, be, s_w, exp_w),
                                                   ("Black", "White", be, we, 1 - s_w, 1 - exp_w)):
                    who = h.get(side)
                    prev = last.get(who)
                    last[who] = {1.0: "win", 0.5: "draw", 0.0: "loss"}[s]
                    if prev is None or min(elo, oelo) < MIN_ELO or (key, side) in seen_after:
                        continue
                    seen_after.add((key, side))
                    after.append({"name": who, "id": player_key(who) or who, "prev": prev, "score": s,
                                  "expected": e, "residual": s - e, "draw": s == 0.5, "exp_draw": pdraw,
                                  "date": h.get("Date", ""), "event": name, "round_robin": rr})
        elif k == "knockout":
            pairs = defaultdict(list)
            for g in games:
                pairs[frozenset((g[0].get("White"), g[0].get("Black")))].append(g)
            for pair, gs in pairs.items():
                if len(gs) != 2:
                    continue
                (h1, b1, _, _), (h2, b2, we, be) = gs
                if min(we, be) < KO_MIN_ELO or game_key(h2, b2) in seen_ko:
                    continue
                seen_ko.add(game_key(h2, b2))
                pw, pd, pb = (float(x[0]) for x in probs(p, [we], [be]))
                r1 = h1["Result"]
                if r1 == "1/2-1/2":
                    state, leader = "level", None
                else:
                    state, leader = "lead", h1["White"] if r1 == "1-0" else h1["Black"]
                lead_white = leader == h2.get("White")
                res = h2["Result"]
                if leader is None:
                    outcome = {"1-0": "white", "0-1": "black", "1/2-1/2": "draw"}[res]
                    exp = {"white": pw, "draw": pd, "black": pb}
                else:
                    outcome = {"1/2-1/2": "draw"}.get(res) or (
                        "leader" if (res == "1-0") == lead_white else "trailer")
                    exp = {"leader": pw if lead_white else pb, "draw": pd, "trailer": pb if lead_white else pw}
                ko.append({"state": state, "outcome": outcome, "exp": exp, "event": name,
                           "white": h2.get("White"), "black": h2.get("Black"), "date": h2.get("Date", "")})
    return after, ko


def after_loss_effect(rows):
    """Mean residual by previous result; effects are differences from 'after a draw'."""
    by = defaultdict(list)
    for r in rows:
        by[r["prev"]].append(r)
    out = {}
    for prev, rs in by.items():
        res = np.array([r["residual"] for r in rs])
        out[prev] = {"n": len(rs), "residual": float(res.mean()), "se": float(res.std(ddof=1) / np.sqrt(len(rs))),
                     "draw_rate": float(np.mean([r["draw"] for r in rs])),
                     "exp_draw_rate": float(np.mean([r["exp_draw"] for r in rs]))}
    base = out["draw"]
    for prev in ("loss", "win"):
        d = out[prev]
        d["effect"] = d["residual"] - base["residual"]
        d["effect_se"] = float(np.hypot(d["se"], base["se"]))
        d["draw_effect"] = (d["draw_rate"] - d["exp_draw_rate"]) - (base["draw_rate"] - base["exp_draw_rate"])
    return out


def player_reaction(rows, min_losses=8):
    """Empirical Bayes: does a player's own after-loss effect differ from the elite average beyond luck?"""
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["id"]][r["prev"]].append(r["residual"])
    est = {}
    for who, d in by.items():
        lo, dr = np.array(d.get("loss", [])), np.array(d.get("draw", []))
        if len(lo) < min_losses or len(dr) < min_losses:
            continue
        noise = np.var(np.concatenate([lo, dr]), ddof=1) * (1 / len(lo) + 1 / len(dr))
        est[who] = {"effect": float(lo.mean() - dr.mean()), "noise": float(noise), "losses": len(lo)}
    pool = [v for k, v in est.items() if k not in ("gukesh", "sindarov")]
    vals = np.array([v["effect"] for v in pool])
    obs, nz = float(np.var(vals)), float(np.mean([v["noise"] for v in pool]))
    tau2 = max(obs - nz, 0.0)
    mu = float(vals.mean())
    players = {}
    for k in ("gukesh", "sindarov"):
        if k in est:
            w = tau2 / (tau2 + est[k]["noise"]) if tau2 > 0 else 0.0
            players[k] = {**est[k], "weight": w, "shrunk": mu + w * (est[k]["effect"] - mu)}
    return {"players_checked": len(pool), "observed_var": obs, "noise_var": nz, "true_var": tau2,
            "real_share": tau2 / obs if obs else 0.0, "mean": mu, "players": players}


def knockout_effect(ko):
    out = {}
    for state, cats in (("lead", ("leader", "draw", "trailer")), ("level", ("white", "draw", "black"))):
        rs = [r for r in ko if r["state"] == state]
        n = len(rs)
        obs = {c: sum(r["outcome"] == c for r in rs) for c in cats}
        exp = {c: float(sum(r["exp"][c] for r in rs)) for c in cats}
        out[state] = {"games": n, "observed": obs, "expected": exp,
                      "ratio": {c: (obs[c] + PSEUDO * exp[c] / max(n, 1)) / (exp[c] + PSEUDO * exp[c] / max(n, 1))
                                for c in cats}}
    # Ratios with PSEUDO games' worth of "as expected" mixed in, then applied as multipliers in the simulator.
    return out


def passes(est, se, halves):
    """The rule for letting an effect into the headline forecast, fixed before looking at the results:
    at least 2 standard errors from zero, and the same sign in both halves of the data."""
    return abs(est) >= 2 * se and all(np.sign(h) == np.sign(est) for h in halves)


def main():
    params = load_json(DATA / "model_params.json")
    from time_pressure import elo_per_score
    k_elo = elo_per_score(params["classical"])
    after_all, ko = collect(params["classical"])
    # Round robins only: Swiss and team events pair winners with winners, which a match never does.
    after = [r for r in after_all if r["round_robin"]]
    eff = after_loss_effect(after)
    eff_all = after_loss_effect(after_all)
    early = after_loss_effect([r for r in after if r["date"] < SPLIT and not r["date"].startswith("?")])
    late = after_loss_effect([r for r in after if r["date"] >= SPLIT and not r["date"].startswith("?")])
    react = player_reaction(after_all)
    kof = knockout_effect(ko)
    ko_halves = {y: knockout_effect([r for r in ko if y in r["event"]])["lead"] for y in ("2023", "2025")}

    effects = {}
    for prev in ("loss", "win"):
        d = eff[prev]
        halves = [early[prev]["effect"], late[prev]["effect"]]
        effects[f"after_{prev}"] = {"elo": d["effect"] * k_elo, "se_elo": d["effect_se"] * k_elo,
                                    "halves_elo": [h * k_elo for h in halves], "n": d["n"],
                                    "draw_effect": d["draw_effect"],
                                    "passes": bool(passes(d["effect"], d["effect_se"], halves))}
    lead = kof["lead"]
    n = lead["games"]
    exp_t, obs_t = lead["expected"]["trailer"], lead["observed"]["trailer"]
    sd_t = np.sqrt(n * (exp_t / n) * (1 - exp_t / n))
    halves = [h["observed"]["trailer"] - h["expected"]["trailer"] for h in ko_halves.values()]
    effects["must_win"] = {"ratio": lead["ratio"], "observed": lead["observed"], "expected": lead["expected"],
                           "games": n, "z_trailer": float((obs_t - exp_t) / sd_t),
                           "halves_trailer_excess": halves,
                           "passes": bool(passes(obs_t - exp_t, sd_t, halves))}

    print(f"All events (Swiss and team events included): after a loss {eff_all['loss']['effect'] * k_elo:+.0f} Elo, "
          f"after a win {eff_all['win']['effect'] * k_elo:+.0f} Elo")
    print(f"Round robins, {len(after)} elite player-games (both {MIN_ELO}+), vs after a draw:")
    for prev in ("loss", "draw", "win"):
        d = eff[prev]
        extra = (f"; effect {d['effect']:+.3f} +- {d['effect_se']:.3f} score = {d['effect'] * k_elo:+.0f} Elo, "
                 f"draw rate {d['draw_effect']:+.1%} vs expected" if prev != "draw" else "")
        print(f"  after a {prev:4s}: n={d['n']:5d}  score vs rating {d['residual']:+.3f}  draws {d['draw_rate']:.0%} "
              f"(model {d['exp_draw_rate']:.0%}){extra}")
    for label, e in (("before", early), ("after", late)):
        print(f"  {label} {SPLIT}: loss effect {e['loss']['effect'] * k_elo:+.0f} +- {e['loss']['effect_se'] * k_elo:.0f} Elo, "
              f"win effect {e['win']['effect'] * k_elo:+.0f} +- {e['win']['effect_se'] * k_elo:.0f} Elo")
    print(f"Own reaction to a loss: {react['players_checked']} players with 8+ losses; real share "
          f"{react['real_share']:.0%}")
    for k, v in react["players"].items():
        print(f"  {k}: {v['effect'] * k_elo:+.0f} Elo after a loss ({v['losses']} losses), weight {v['weight']:.0%}")
    for state, d in kof.items():
        print(f"Knockout second games, {state} ({d['games']} games): observed {d['observed']}, "
              f"expected { {c: round(v, 1) for c, v in d['expected'].items()} }, "
              f"ratios { {c: round(v, 2) for c, v in d['ratio'].items()} }")

    for k, v in effects.items():
        print(f"  {k}: {'passes' if v['passes'] else 'does not pass'} the check for the headline forecast")

    face = {"after_loss_elo": effects["after_loss"]["elo"], "after_win_elo": effects["after_win"]["elo"],
            "must_win_ratio": effects["must_win"]["ratio"]}
    headline = {"after_loss_elo": face["after_loss_elo"] if effects["after_loss"]["passes"] else 0.0,
                "after_win_elo": face["after_win_elo"] if effects["after_win"]["passes"] else 0.0,
                "must_win_ratio": face["must_win_ratio"] if effects["must_win"]["passes"] else None}
    save_json(OUT / "situations.json", {
        "elo_per_score": k_elo, "after": eff, "after_all_events": eff_all, "after_early": early,
        "after_late": late, "split": SPLIT, "reaction": react, "knockout": kof, "knockout_by_cup": ko_halves,
        "n_after": len(after), "n_knockout": len(ko), "effects": effects,
        "sim": {"headline": headline, "face_value": face}})


if __name__ == "__main__":
    main()
