"""Combine the rating baseline with the time-pressure and opening adjustments and match-situation effects.

Runs six simulations and writes output/forecast.json:
  baseline, +time pressure, +openings, +big-stage experience, combined (all three features plus any
  match-situation effect that passed its check in situations.py), and situations (combined plus every
  match-situation effect at face value, to show how much they would matter if they were real).
Run order for a full refresh:
    python src/fetch_games.py --refresh   # pull new match games
    python src/game_model.py
    python src/time_pressure.py
    python src/openings.py
    python src/situations.py
    python src/experience.py
    python src/forecast.py
    python src/report.py
"""
from common import OUT, PLAYERS, load_json, save_json
from simulate import simulate


def main():
    tp = load_json(OUT / "time_pressure.json")
    op = load_json(OUT / "openings.json")
    keys = list(PLAYERS)

    tp_adj = {k: {"white": tp["players"][k]["shrunk"]["adj_elo"], "black": tp["players"][k]["shrunk"]["adj_elo"]}
              for k in keys}
    op_adj = {k: {"white": 0.0, "black": 0.0} for k in keys}
    for pr in op["pairings"].values():
        half = pr["adj_elo"] / 2
        op_adj[pr["white"]]["white"] += half
        op_adj[pr["black"]]["black"] -= half
    ex = load_json(OUT / "experience.json")["players"]
    ex_adj = {k: {"white": ex[k]["adj_elo"], "black": ex[k]["adj_elo"]} for k in keys}
    both = {k: {c: tp_adj[k][c] + op_adj[k][c] + ex_adj[k][c] for c in ("white", "black")} for k in keys}

    sit = load_json(OUT / "situations.json")["sim"]
    runs = {}
    for name, adj, situ in (("baseline", {}, None), ("time_pressure", tp_adj, None), ("openings", op_adj, None),
                            ("experience", ex_adj, None), ("combined", both, sit["headline"]),
                            ("situations", both, sit["face_value"])):
        print(f"\n== {name} ==")
        runs[name] = simulate(adj, verbose=True, situ=situ)
    save_json(OUT / "forecast.json", {"runs": runs, "situations": sit,
                                      "adjustments": {"time_pressure": tp_adj, "openings": op_adj,
                                                      "experience": ex_adj, "combined": both, "situations": both}})


if __name__ == "__main__":
    main()
