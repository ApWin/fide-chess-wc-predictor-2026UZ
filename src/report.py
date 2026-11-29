"""Export the forecast outputs as datasets for the results page: output/datasets/<id>.json = {rows, meta}.

Each file carries the code that produced its numbers (read from disk), so readers can check it.
"""
from datetime import datetime, timezone

from common import DATA, OUT, PLAYERS, ROOT, load_json, save_json
from time_pressure import SPLIT

DS = OUT / "datasets"
DS.mkdir(exist_ok=True)
SRC = ROOT / "src"
NOW = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def code(*files):
    return [{"label": f, "value": (SRC / f).read_text(), "type": "code", "lang": "python"} for f in files]


def write(name, rows, inputs, *files):
    meta = [{"label": "Built", "value": NOW}, {"label": "Input", "value": inputs}] + code(*files)
    save_json(DS / f"{name}.json", {"rows": rows, "meta": meta})
    print(f"{name}: {len(rows)} rows")


def r(x, d=4):
    return None if x is None else round(float(x), d)


def engine_cols(e):
    if not e:
        return {}
    return {"eng_loss_tt": r(e["loss_tt"], 5), "eng_loss_ok": r(e["loss_ok"], 5),
            "eng_extra_per_move": r(e["extra"], 5), "eng_extra_shrunk": r(e["extra_shrunk"], 5),
            "eng_weight": r(e["weight"], 3), "eng_tt_games": e["tt_games"], "eng_tt_moves": e["tt_moves"],
            "eng_tt_moves_per_tt_game": r(e["tt_moves_per_tt_game"], 1),
            "eng_cost_dev_per_tt_game": r(e["cost_dev_per_tt_game"])}


def main():
    fc = load_json(OUT / "forecast.json")
    tp = load_json(OUT / "time_pressure.json")
    op = load_json(OUT / "openings.json")
    params = load_json(DATA / "model_params.json")
    runs = fc["runs"]
    labels = {"baseline": "Ratings only", "time_pressure": "Ratings + time pressure",
              "openings": "Ratings + openings", "experience": "Ratings + big-stage experience",
              "combined": "Ratings + all three features",
              "situations": "All features + match situations at face value"}

    # 1. forecast runs
    rows = []
    for key, label in labels.items():
        x = runs[key]
        rows.append({"run": key, "model": label,
                     "sindarov_win": r(x["p_win"]["sindarov"]), "gukesh_win": r(x["p_win"]["gukesh"]),
                     "tiebreak": r(x["p_tiebreak"]),
                     "sindarov_classical": r(x["p_win_in_classical"]["sindarov"]),
                     "gukesh_classical": r(x["p_win_in_classical"]["gukesh"]),
                     "sindarov_adj_elo": r((fc["adjustments"].get(key, {}).get("sindarov", {}).get("white", 0)
                                            + fc["adjustments"].get(key, {}).get("sindarov", {}).get("black", 0)) / 2, 1),
                     "gukesh_adj_elo": r((fc["adjustments"].get(key, {}).get("gukesh", {}).get("white", 0)
                                          + fc["adjustments"].get(key, {}).get("gukesh", {}).get("black", 0)) / 2, 1)})
    write("forecast", rows, "200,000 simulated matches per model; ratings, games played so far, adjustments",
          "simulate.py", "forecast.py")

    # 1a. big-stage experience
    ex = load_json(OUT / "experience.json")
    rows = []
    k_e = ex["elo_per_score"]
    names = {"candidates": "Candidates", "world_cup": "World Cup", "grand_swiss": "Grand Swiss",
             "title_match": "Title match 2024"}
    for k, v in ex["players"].items():
        rows.append({"key": k, "player": PLAYERS[k], "stakes": "All big events", "games": v["high_games"],
                     "vs_rating_elo": r(v["res_high"] * k_e, 0), "ordinary_games": v["ord_games"],
                     "ordinary_vs_rating_elo": r(v["res_ord"] * k_e, 0), "difference_elo": r(v["diff"] * k_e, 0),
                     "weight": r(v["weight"], 3), "adj_elo": r(v["adj_elo"], 1),
                     "adj_elo_unscaled": r(v["adj_elo_unscaled"], 1)})
        for s, x in sorted(v["by_stakes"].items()):
            rows.append({"key": f"{k}_{s}", "player": PLAYERS[k], "stakes": names.get(s, s), "games": x["games"],
                         "vs_rating_elo": r(x["res"] * k_e, 0)})
    sh = ex["shrinkage"]
    rows.append({"key": "elite", "player": "Elite average", "stakes": "All big events",
                 "difference_elo": r(sh["mean"] * k_e, 0), "players_checked": sh["players"]})
    write("experience", rows, "Classical games by 2550+ players against 2400+ opponents in the downloaded events. "
          "Big events: Candidates 2024 and 2026, World Cups 2023 and 2025, Grand Swiss 2023 and 2025, the 2024 "
          "title match. The current match is left out.", "experience.py")

    # 1b. match-situation effects
    sit = load_json(OUT / "situations.json")
    eff = sit["effects"]
    rows = []
    for key, label in (("after_loss", "The game after losing a game"), ("after_win", "The game after winning a game")):
        e = eff[key]
        rows.append({"key": key, "situation": label, "games": e["n"], "effect_elo": r(e["elo"], 0),
                     "se_elo": r(e["se_elo"], 0), "low_elo": r(e["elo"] - 1.96 * e["se_elo"], 0),
                     "high_elo": r(e["elo"] + 1.96 * e["se_elo"], 0), "early_elo": r(e["halves_elo"][0], 0),
                     "late_elo": r(e["halves_elo"][1], 0), "passes": "Yes" if e["passes"] else "No"})
    m = eff["must_win"]
    rows.append({"key": "must_win", "situation": "Must win: trailing player wins the final game", "games": m["games"],
                 "observed": m["observed"]["trailer"], "expected": r(m["expected"]["trailer"], 1),
                 "ratio": r(m["ratio"]["trailer"], 2), "z": r(m["z_trailer"], 2),
                 "early_excess": r(m["halves_trailer_excess"][0], 1), "late_excess": r(m["halves_trailer_excess"][1], 1),
                 "passes": "Yes" if m["passes"] else "No"})
    react = sit["reaction"]
    for k, v in react["players"].items():
        rows.append({"key": f"reaction_{k}", "situation": f"{PLAYERS[k]}'s own games after a loss",
                     "games": v["losses"], "effect_elo": r(v["effect"] * sit["elo_per_score"], 0),
                     "real_share": r(react["real_share"], 3), "players_checked": react["players_checked"],
                     "weight": r(v["weight"], 3)})
    write("situations", rows, "After a loss / win: elite round-robin events (both players 2550+), game after a "
          f"loss or win vs after a draw; halves split at {sit['split']}. Must win: second classical game of "
          "FIDE World Cup 2023 and 2025 knockout matches after a decisive first game (both 2500+).",
          "situations.py", "simulate.py")

    # 2. final score distribution (Gukesh's classical points, scores are symmetric)
    rows = []
    for key in ("baseline", "combined"):
        for s, p in runs[key]["score_dist"].items():
            g = float(s)
            rows.append({"run": key, "model": labels[key], "gukesh_points": g, "sindarov_points": 14 - g,
                         "score": f"{g:g}–{14 - g:g}", "probability": r(p)})
    write("score_dist", rows, "Final classical score after 14 games, from the simulation", "simulate.py")

    # 3. ratings + match so far
    rat = runs["combined"]["ratings"]
    rows = [{"player": PLAYERS[k], "key": k, "classical": v["standard"], "rapid": v["rapid"], "blitz": v["blitz"],
             "fide_id": v.get("fide_id")} for k, v in rat.items()]
    write("ratings", rows, "Lichess FIDE player API (current FIDE list)", "simulate.py")

    rows = [{"game": i + 1, "white": PLAYERS[w], "black": PLAYERS[b], "result": res,
             "opening": next((m["name"] for m in op["match_games"]
                              if m["white"].lower().startswith(w[:4]) and m["result"] == res), None)}
            for i, (w, b, res) in enumerate(runs["combined"]["played"])]
    for i, g in enumerate(rows):
        if i < len(op["match_games"]):
            g["opening"] = op["match_games"][i]["name"]
            g["moves"] = op["match_games"][i]["san"]
    write("match_games", rows, "Lichess broadcast of the 2026 title match", "fetch_games.py", "openings.py")

    # 4. time pressure by player
    pop = tp["population"]
    eng = tp.get("engine")
    rows = []
    for k, s in tp["players"].items():
        rows.append({"key": k, "player": PLAYERS[k], "games": s["n"], "tt_rate": r(s["tt_rate"]),
                     "opp_tt_rate": r(s["opp_tt_rate"]), "tt_excess": r(s["tt_excess"]),
                     "severe_rate": r(s["tt_severe_rate"]),
                     "clock_move20_min": r(s["clk20_min"], 1), "clock_move30_min": r(s["clk30_min"], 1),
                     "clock_move40_min": r(s["clk40_min"], 1), "opening_time_min": r(s["opening_time_min"], 1),
                     "score_vs_exp_tt": r(s["residual_tt"]), "score_vs_exp_no_tt": r(s["residual_no_tt"]),
                     "games_tt": s["n_tt"], "cost": r(s["cost"]), "p_tt_model": r(s["shrunk"]["p_tt"]),
                     "weight_frequency": r(s["shrunk"]["weight_rate"]), "weight_cost": r(s["shrunk"]["weight_cost"]),
                     "adj_elo": r(s["shrunk"]["adj_elo"], 1),
                     "adj_elo_frequency": r(s["shrunk"].get("adj_elo_frequency"), 1),
                     "adj_elo_quality": r(s["shrunk"].get("adj_elo_quality"), 1),
                     "cost_source": s["shrunk"].get("cost_source", "results"),
                     **engine_cols(eng["players"].get(k) if eng else None)})
    rows.append({"key": "elite", "player": "Elite average (2600+)", "games": pop["n"], "tt_rate": r(pop["tt_rate"]),
                 "opp_tt_rate": r(pop["opp_tt_rate"]), "severe_rate": r(pop["tt_severe_rate"]),
                 "clock_move20_min": r(pop["clk20_min"], 1), "clock_move30_min": r(pop["clk30_min"], 1),
                 "clock_move40_min": r(pop["clk40_min"], 1), "opening_time_min": r(pop["opening_time_min"], 1),
                 "score_vs_exp_tt": r(pop["residual_tt"]), "score_vs_exp_no_tt": r(pop["residual_no_tt"]),
                 "games_tt": pop["n_tt"], "cost": r(pop["cost"]),
                 **({"eng_extra_per_move": r(eng["pop"]["extra"], 5), "eng_extra_shrunk": r(eng["pop"]["extra"], 5),
                     "eng_tt_moves_per_tt_game": r(eng["pop"]["tt_moves_per_tt_game"], 1),
                     "eng_cost_per_tt_game": r(eng["pop"]["cost_per_tt_game"])} if eng else {})})
    write("time_pressure", rows, "Classical games with [%clk] data from Lichess broadcasts since 2023; "
          "elite average = all classical games in those events where both players are 2600+",
          "time_pressure.py", "game_model.py")

    # 4b. move quality by clock (Stockfish)
    if eng:
        rows = []
        names = {"gukesh": "Gukesh", "sindarov": "Sindarov", "elite": "Elite average"}
        order = ["More than 30 min", "10 to 30 min", "5 to 10 min", "Under 5 min"]
        for grp, by in eng["by_clock"].items():
            for b, v in by.items():
                rows.append({"key": grp, "player": names.get(grp, grp), "clock": b, "clock_order": order.index(b),
                             "loss_per_move": r(v["loss_per_move"], 5), "acpl": r(v["acpl"], 1),
                             "mistake_rate": r(v["mistake_rate"]), "moves": v["moves"]})
        rows.sort(key=lambda x: (x["key"] != "sindarov", x["key"] != "gukesh", x["clock_order"]))
        write("move_quality", rows, f"Stockfish 19 at depth {load_json(DATA / 'evals.json')['depth']} over "
              f"{eng['games']} classical games (both players 2600+, plus all of Gukesh's and Sindarov's); "
              f"moves from move 16 on; clock = time left before the move", "engine_eval.py", "engine_data.py",
              "time_pressure.py")

    # 5. shrinkage evidence for each feature
    rows = []
    for k, v in tp["shrinkage"].items():
        rows.append({"key": {"excess": "tt_frequency", "cost": "tt_cost"}[k], "measure": {"excess": "How often a player gets into time trouble",
                                 "cost": "How much worse a player scores in time trouble"}[k],
                     "players": v["players"], "observed_var": r(v["observed_var"], 5),
                     "noise_var": r(v["noise_var"], 5), "real_var": r(v["true_var"], 5),
                     "real_share": r(v["true_var"] / v["observed_var"] if v["observed_var"] else 0, 3)})
    sh = op["shrinkage"]
    rows.append({"key": "opening_edge", "measure": "How much better a player scores in a given opening", "players": sh["cells"],
                 "observed_var": r(sh["observed_var"], 5), "noise_var": r(sh["noise_var"], 5),
                 "real_var": r(sh["true_var"], 5),
                 "real_share": r(sh["true_var"] / sh["observed_var"] if sh["observed_var"] else 0, 3)})
    if eng:
        v = eng["shrinkage"]
        rows.insert(2, {"key": "tt_quality", "measure": "How much worse a player's moves get in time trouble (engine)",
                        "players": v["players"], "observed_var": r(v["observed_var"], 7),
                        "noise_var": r(v["noise_var"], 7), "real_var": r(v["true_var"], 7),
                        "real_share": r(v["true_var"] / v["observed_var"] if v["observed_var"] else 0, 3)})
    v = ex["shrinkage"]
    rows.append({"key": "big_stage", "measure": "How much better or worse a player does in big events",
                 "players": v["players"], "observed_var": r(v["observed_var"], 5), "noise_var": r(v["noise_var"], 5),
                 "real_var": r(v["true_var"], 5), "real_share": r(v["real_share"], 3)})
    es = op.get("engine_shrinkage")
    if es:
        rows.append({"key": "opening_engine", "measure": "How much better a player comes out of a given opening (engine)",
                     "players": es["cells"], "observed_var": r(es["observed_var"], 7), "noise_var": r(es["noise_var"], 7),
                     "real_var": r(es["true_var"], 7),
                     "real_share": r(es["true_var"] / es["observed_var"] if es["observed_var"] else 0, 3)})
    write("signal_check", rows, "Elite classical games (both 2600+) in the downloaded events; "
          "'players' is player-opening combinations for the opening row", "time_pressure.py", "openings.py")

    # 5b. backtest: do habits measured before mid-2025 predict later results beyond ratings?
    rows = []
    bt_tp, bt_op = tp.get("backtest"), op.get("engine_backtest")
    feats = []
    if bt_tp:
        feats.append(("tt_frequency", "Time trouble: how often", bt_tp["frequency"], bt_tp))
        if "quality" in bt_tp:
            feats.append(("tt_quality", "Time trouble: move quality (engine)", bt_tp["quality"], bt_tp))
    if bt_op:
        feats.append(("opening_engine", "Opening edge (engine)", bt_op, bt_op))
    bt_ex = ex.get("backtest")
    if bt_ex:
        feats.append(("big_stage", "Big-stage experience (split October 2025)", bt_ex, bt_ex))
    for key, label, b, src in feats:
        rows.append({"key": key, "feature": label, "games": src["games"], "slope": r(b["slope"], 2),
                     "se": r(b["se"], 2), "low": r(b["slope"] - 1.96 * b["se"], 2),
                     "high": r(b["slope"] + 1.96 * b["se"], 2), "used_scale": r(b.get("scale"), 2)})
    if rows:
        write("backtest", rows, f"Elite classical games: habits measured on games before {SPLIT} "
              "(October 2025 for big-stage experience), results checked on games after it, against the rating "
              "model's expectation", "time_pressure.py", "openings.py", "experience.py")

    # 6. opening families per pairing
    rows = []
    for pk, pr in op["pairings"].items():
        for f in pr["families"]:
            rows.append({"pairing": f"{PLAYERS[pr['white']]} White", "white": PLAYERS[pr["white"]],
                         "black": PLAYERS[pr["black"]], "family": f["family"], "probability": r(f["p"]),
                         "white_edge": r(f["white_edge"]), "white_games": f["white_n"],
                         "black_edge": r(f["black_edge"]), "black_games": f["black_n"],
                         "white_edge_results": r(f.get("white_edge_results")),
                         "black_edge_results": r(f.get("black_edge_results")),
                         "edge_source": op.get("edge_source", "results")})
    write("opening_families", rows, "Repertoire trees from both players' classical and rapid games since 2023 "
          "(recent and title-match games weighted up), smoothed with elite move choices", "openings.py")

    rows = []
    for pk, pr in op["pairings"].items():
        for x in pr["top_lines"][:6]:
            rows.append({"pairing": f"{PLAYERS[pr['white']]} White", "opening": x["name"], "eco": x["eco"],
                         "moves": x["san"], "probability": r(x["p"])})
    write("opening_lines", rows, "Most likely concrete lines from the same repertoire walk", "openings.py")

    rows = []
    for k, rep in op["repertoire"].items():
        for colour in ("white", "black"):
            for x in rep[colour][:6]:
                rows.append({"player": PLAYERS[k], "colour": colour.capitalize(), "family": x["family"],
                             "share": r(x["share"]), "games": x["n"], "score_pct": r(x.get("score_pct")),
                             "vs_own_average": r(x.get("vs_own_average", x.get("residual"))),
                             "engine_gain_after_move20": r(x.get("engine_gain")),
                             "engine_vs_own_average": r(x.get("engine_vs_own")),
                             "engine_games": x.get("engine_games")})
    write("repertoire", rows, "Each player's games since 2023, weighted by recency", "openings.py")

    # 7. model check
    rows = []
    for tc in ("classical", "rapid", "blitz"):
        p = params.get(tc)
        if not p:
            continue
        from game_model import probs
        pw, pd, pb = probs([p[x] for x in ("beta", "white_adv", "a0", "a1")], [2740], [2740])
        rows.append({"time_control": tc.capitalize(), "games": p["n_games"],
                     "draw_rate_actual": r(p["draw_rate_actual"]), "white_win_2740": r(pw[0]),
                     "draw_2740": r(pd[0]), "black_win_2740": r(pb[0])})
    write("game_model", rows, "All games in the downloaded events where both players are 2550+", "game_model.py")


if __name__ == "__main__":
    main()
