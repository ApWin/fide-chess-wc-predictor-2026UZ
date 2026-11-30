"""Chart images for sharing (1080x1350 PNG, LinkedIn's portrait size), from the pipeline outputs.

Run after forecast.py and report.py:   python src/linkedin_charts.py
Writes output/linkedin/:
  0_cover.png          cover: the score, the headline chance, and what went into it
  1_win_chance.png     Sindarov's chance to win the match after each game (the forecast replayed)
  2_game.png           the latest decisive game: Stockfish evaluation and both clocks, move by move
  3_mistakes.png       mistake rate as the clock runs down: Sindarov, Gukesh, elite average
  4_vs_rating.png      how far each player scores above their rating, big events and other events
  5_final_score.png    most likely final classical scores

Colours: Sindarov blue, Gukesh orange, elite average gray, in every image.
"""
import contextlib
import io
import json

import chess.pgn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import simulate as S  # noqa: E402
from common import DATA, OUT, RAW, load_json  # noqa: E402

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SINDAROV, GUKESH, ELITE = "#2a78d6", "#eb6834", "#898781"
MATCH_TOUR = "qfkdt8mn"
DEST = OUT / "linkedin"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "sans-serif"],
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
})


def frame(title, subtitle, n_games):
    fig = plt.figure(figsize=(7.2, 9.0), dpi=150)
    fig.text(0.07, 0.945, title, size=23, weight="semibold", va="top")
    fig.text(0.07, 0.895, subtitle, size=12.5, color=INK2, va="top", linespacing=1.45)
    fig.text(0.07, 0.03, f"Data: Lichess broadcasts since 2023 · Stockfish 19 · updated after game {n_games}",
             size=9.5, color=MUTED)
    return fig


def style(ax, ygrid=True, xgrid=False):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(1)
    ax.tick_params(length=0, labelsize=12, pad=8)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def dot(ax, x, y, color, size=9):
    ax.plot(x, y, "o", ms=size, color=color, mec=SURFACE, mew=2, zorder=5)


def finished_games():
    return [g for g in S.match_state(S.load_games()) if g[2] in ("1-0", "0-1", "1/2-1/2")]


# 1. The forecast replayed after each game -------------------------------------------------------
def win_chance(played, fc):
    both, sit = fc["adjustments"]["combined"], fc["situations"]["headline"]
    real_state, real_sched = S.match_state, S.colour_schedule
    S.colour_schedule = lambda _p, full=played: real_sched(full)   # colours anchored on the real game 1
    probs = []
    try:
        for n in range(len(played) + 1):
            S.match_state = lambda _g, st=played[:n]: st
            with contextlib.redirect_stdout(io.StringIO()):
                probs.append(S.simulate(both, verbose=False, situ=sit)["p_win"]["sindarov"])
    finally:
        S.match_state, S.colour_schedule = real_state, real_sched

    labels = ["Before\ngame 1"]
    for i, (w, _b, r) in enumerate(played, 1):
        if r == "1/2-1/2":
            labels.append(f"G{i}\ndraw")
        else:
            winner = w if r == "1-0" else _b
            labels.append(f"G{i}\n{winner.capitalize()}\nwins")

    fig = frame("Sindarov's chance to win the match",
                "The full model, re-run after every game.\n200,000 simulated matches each time.", len(played))
    ax = fig.add_axes([0.11, 0.13, 0.83, 0.66])
    style(ax)
    x = np.arange(len(probs))
    y = np.array(probs) * 100
    ax.plot(x, y, color=SINDAROV, lw=3, solid_capstyle="round", solid_joinstyle="round")
    for xi, yi in zip(x, y):
        dot(ax, xi, yi, SINDAROV)
    for xi in (0, len(x) - 1):
        ax.annotate(f"{y[xi]:.0f}%", (xi, y[xi]), xytext=(0, 14), textcoords="offset points", ha="center",
                    size=17, weight="semibold")
    ax.set_xticks(x, labels)
    ax.set_ylim(50, 100)
    ax.set_yticks(range(50, 101, 10), [f"{v}%" for v in range(50, 101, 10)])
    ax.set_xlim(-0.4, len(x) - 0.6)
    return fig, probs


# 2. The decisive game ------------------------------------------------------------------------------
def match_game(round_no):
    text = (RAW / f"{MATCH_TOUR}.pgn").read_text()
    stream = io.StringIO(text)
    while (g := chess.pgn.read_game(stream)) is not None:
        if g.headers.get("Round", "").split(".")[0] == str(round_no):
            return g
    return None


def game_chart(round_no, n_games):
    g = match_game(round_no)
    board, san, clocks = g.board(), [], []
    for node in g.mainline():
        san.append(board.san(node.move))
        board.push(node.move)
        clocks.append(node.clock())
    uci = [m.uci() for m in g.mainline_moves()]
    ev = next(x for x in load_json(DATA / "evals.json")["games"]
              if x["opening_uci"].split() == uci[:len(x["opening_uci"].split())]
              and x["result"] == g.headers["Result"]
              and "sindarov" in (x["wkey"], x["bkey"]) and "gukesh" in (x["wkey"], x["bkey"]))
    evals = np.array(ev["evals"], float) / 100          # pawns, White's view
    white = "Sindarov" if "Sindarov" in g.headers["White"] else "Gukesh"
    black = "Gukesh" if white == "Sindarov" else "Sindarov"
    winner = white if g.headers["Result"] == "1-0" else black
    loser = black if winner == white else white
    colour = {"Sindarov": SINDAROV, "Gukesh": GUKESH}
    sign = 1 if white == winner else -1                   # plot from the winner's side
    adv = sign * evals
    last_move = (len(clocks) + 1) // 2

    # the loser's move that swung the evaluation most toward the winner
    loser_plies = [i for i in range(1, len(evals)) if (i % 2 == 1) == (white == loser)]
    turn = max(loser_plies, key=lambda i: adv[i] - adv[i - 1])
    turn_move = (turn + 1) // 2
    dots = "." if turn % 2 == 1 else "…"
    # clocks[i] is the time left after ply i + 1, so the loser's previous move gives the time before this one
    before_s = clocks[turn - 3] if turn >= 3 else 7200.0
    after_s = clocks[turn - 1]
    level = [i for i in range(turn) if abs(adv[i]) <= 0.3]
    level_move = (level[-1] + 1) // 2 if level else None

    move_txt = f"{turn_move}{dots}{san[turn - 1]}"
    title = (f"Game {round_no}: level, then the clock ran low" if level_move and after_s < 15 * 60
             else f"Game {round_no}: the move that turned it")
    start = f"Level at move {level_move}. " if level_move else ""
    left = (f", leaving {after_s / 60:.0f} for\n{40 - turn_move} more moves" if turn_move < 40 else "\n")
    fig = frame(title,
                f"{start}{loser} spent {(before_s - after_s) / 60:.0f} minutes on {move_txt}{left}. "
                f"Stockfish: {adv[turn - 1]:+.1f} → {adv[turn]:+.1f} for {winner}.", n_games)

    top = fig.add_axes([0.11, 0.53, 0.83, 0.24])
    style(top)
    mv = np.arange(len(adv)) / 2
    top.axhline(0, color=AXIS, lw=1)
    top.plot(mv, np.clip(adv, -3, 6), color=colour[winner], lw=2.5, solid_joinstyle="round")
    top.fill_between(mv, 0, np.clip(adv, -3, 6), color=colour[winner], alpha=0.10, lw=0)
    dot(top, turn / 2, min(adv[turn], 6), colour[winner])
    top.annotate(move_txt, (turn / 2, min(adv[turn], 6)), xytext=(-12, 10),
                 textcoords="offset points", ha="right", size=12.5, weight="semibold")
    top.set_ylim(-1.5, 6.5)
    top.set_yticks([0, 2, 4, 6], ["0", "+2", "+4", "+6"])
    top.set_title(f"Evaluation in pawns (above 0 = {winner} better)", loc="left", size=12, color=INK2, pad=10)

    bot = fig.add_axes([0.11, 0.13, 0.83, 0.30], sharex=top)
    style(bot)
    for name in ("Sindarov", "Gukesh"):
        own = [i for i in range(len(clocks)) if (i % 2 == 0) == (white == name)]
        xs = [(i + 2) // 2 for i in own if clocks[i] is not None]
        ys = [clocks[i] / 60 for i in own if clocks[i] is not None]
        bot.plot(xs, ys, color=colour[name], lw=2.5, solid_joinstyle="round", label=name)
    # the loser's lowest clock before the time control
    l_own = [i for i in range(len(clocks)) if (i % 2 == 0) == (white == loser) and (i + 2) // 2 <= 40]
    low = min(l_own, key=lambda i: clocks[i])
    low_s = int(round(clocks[low]))
    low_x = (low + 2) // 2
    dot(bot, low_x, clocks[low] / 60, colour[loser], size=8)
    bot.annotate(f"{loser}: {low_s // 60}:{low_s % 60:02d} left at move {low_x}", (low_x, clocks[low] / 60),
                 xytext=(low_x - 0.5, 52 if last_move > 40 else 90), textcoords="data", ha="right", size=12.5,
                 weight="semibold",
                 arrowprops={"arrowstyle": "-", "color": INK2, "lw": 1, "shrinkA": 4, "shrinkB": 6})
    if last_move > 40:
        bot.axvline(40.5, color=AXIS, lw=1)
        bot.text(41.2, 75, "+30 min\nafter\nmove 40", size=10.5, color=MUTED, va="top")
    else:
        bot.set_xlim(0, last_move + 1)
    bot.set_ylim(0, 125)
    bot.set_yticks([0, 30, 60, 90, 120])
    bot.set_xlabel("Move", size=12, labelpad=8)
    bot.set_title("Time left (minutes)", loc="left", size=12, color=INK2, pad=10)
    bot.legend(loc="upper center", bbox_to_anchor=(0.62, 1.0), frameon=False, fontsize=11.5, ncol=2,
               handlelength=1.6)
    plt.setp(top.get_xticklabels(), visible=False)
    return fig, {"turn_move": turn_move, "san": san[turn - 1], "before": adv[turn - 1], "after": adv[turn],
                 "clock_before_min": before_s / 60, "clock_after_min": after_s / 60, "level_move": level_move,
                 "low_clock": low_s, "low_move": low_x}


# 3. Mistakes by clock -------------------------------------------------------------------------------
def mistakes(n_games):
    rows = load_json(OUT / "datasets" / "move_quality.json")["rows"]
    order = ["More than 30 min", "10 to 30 min", "5 to 10 min", "Under 5 min"]
    ticks = ["30+ min", "10–30 min", "5–10 min", "Under 5 min"]
    fig = frame("Mistakes as the clock runs down",
                "Share of moves that throw away 5% or more of the expected\n"
                "score, by time left. Stockfish 19 over ~2,400 classical games.", n_games)
    ax = fig.add_axes([0.11, 0.13, 0.66, 0.66])
    style(ax)
    x = np.arange(len(order))
    for key, name, color in (("elite", "Elite average", ELITE), ("gukesh", "Gukesh", GUKESH),
                             ("sindarov", "Sindarov", SINDAROV)):
        y = [100 * next(r["mistake_rate"] for r in rows if r["key"] == key and r["clock"] == c) for c in order]
        ax.plot(x, y, color=color, lw=3, solid_joinstyle="round", label=name, zorder=3)
        for xi, yi in zip(x, y):
            dot(ax, xi, yi, color, size=8)
        ax.annotate(f"{name}  {y[-1]:.1f}%", (x[-1], y[-1]), xytext=(12, 0), textcoords="offset points",
                    va="center", size=12.5, weight="semibold" if key != "elite" else "normal",
                    annotation_clip=False)
    ax.set_xticks(x, ticks)
    ax.set_ylim(0, 14)
    ax.set_yticks(range(0, 15, 2), [f"{v}%" for v in range(0, 15, 2)])
    ax.set_xlim(-0.3, len(x) - 0.7)
    ax.legend(loc="upper left", frameon=False, fontsize=11.5, ncol=3, handlelength=1.6)
    return fig


# 4. Score vs rating -------------------------------------------------------------------------------
def vs_rating(n_games):
    ex = load_json(OUT / "experience.json")
    k = ex["elo_per_score"]
    p = ex["players"]
    ratings = load_json(DATA / "ratings.json")
    rows = [("Sindarov", "biggest events", p["sindarov"]["res_high"] * k, p["sindarov"]["high_games"], SINDAROV),
            ("Sindarov", "other events", p["sindarov"]["res_ord"] * k, p["sindarov"]["ord_games"], SINDAROV),
            ("Gukesh", "biggest events", p["gukesh"]["res_high"] * k, p["gukesh"]["high_games"], GUKESH),
            ("Gukesh", "other events", p["gukesh"]["res_ord"] * k, p["gukesh"]["ord_games"], GUKESH)]
    fig = frame("Why Sindarov is the favourite",
                f"Rated {ratings['sindarov']['standard']} vs {ratings['gukesh']['standard']}, and still scoring well "
                f"above his rating.\nPoints scored vs what the rating predicts, classical games since 2023.",
                n_games)
    ax = fig.add_axes([0.30, 0.17, 0.62, 0.60])
    style(ax, ygrid=False, xgrid=True)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(AXIS)
    ypos = [3.3, 2.5, 1.0, 0.2]
    for yp, (who, kind, val, n, color) in zip(ypos, rows):
        ax.barh(yp, val, height=0.5, color=color, zorder=3)
        ax.annotate(f"{val:+.0f} Elo", (val, yp), xytext=(8, 0), textcoords="offset points", va="center",
                    size=15, weight="semibold")
        ax.text(-3, yp, f"{who}\n{kind} · {n} games", ha="right", va="center", size=11.5, color=INK,
                linespacing=1.3)
    ax.set_yticks([])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "+25", "+50", "+75", "+100"])
    ax.set_ylim(-0.4, 3.9)
    ax.set_xlabel("Elo above rating", size=12, labelpad=8)
    fig.text(0.07, 0.065, "Biggest events: Candidates, World Cups, Grand Swiss, the 2024 title match.",
             size=10.5, color=INK2)
    return fig


# 5. Final score ------------------------------------------------------------------------------------
def final_score(fc, n_games):
    run = fc["runs"]["combined"]
    dist = {float(k): v for k, v in run["score_dist"].items()}      # Gukesh's points
    pts = sorted(14 - g for g in dist)                               # Sindarov's points
    prob = [dist[14 - s] * 100 for s in pts]
    colors = [SINDAROV if s > 7 else GUKESH if s < 7 else ELITE for s in pts]
    s_win, tie, g_win = (sum(p for s, p in zip(pts, prob) if s > 7), sum(p for s, p in zip(pts, prob) if s == 7),
                         sum(p for s, p in zip(pts, prob) if s < 7))
    fig = frame("How the 14 classical games end",
                f"Sindarov's final score in 200,000 simulated matches.\nSindarov ahead {s_win:.0f}% · "
                f"7–7 and tiebreaks {tie:.0f}% · Gukesh ahead {g_win:.0f}%", n_games)
    ax = fig.add_axes([0.11, 0.15, 0.83, 0.64])
    style(ax)
    x = np.arange(len(pts))
    ax.bar(x, prob, width=0.62, color=colors, zorder=3)
    top = int(np.argmax(prob))
    ax.annotate(f"{prob[top]:.0f}%", (x[top], prob[top]), xytext=(0, 6), textcoords="offset points",
                ha="center", size=15, weight="semibold")

    def half(v):
        return f"{int(v)}½" if v % 1 else f"{int(v)}"
    ax.set_xticks(x, [half(s) for s in pts], size=11)
    ax.set_xlabel("Sindarov's points out of 14", size=12, labelpad=8)
    ymax = int(np.ceil(max(prob) / 5) * 5) + 5
    ax.set_ylim(0, ymax)
    ax.set_yticks(range(0, ymax + 1, 5), [f"{v}%" for v in range(0, ymax + 1, 5)])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (SINDAROV, ELITE, GUKESH)]
    ax.legend(handles, ["Sindarov wins", "7–7: tiebreaks", "Gukesh wins"], loc="upper left", frameon=False,
              fontsize=11.5)
    return fig


# 0. Cover --------------------------------------------------------------------------------------------
def cover(played, probs):
    from matplotlib.patches import FancyBboxPatch, Circle

    PANEL = "#f1f0ec"
    s_pts = sum((1.0 if r == "1-0" else 0.5 if r == "1/2-1/2" else 0.0) if w == "sindarov" else
                (0.0 if r == "1-0" else 0.5 if r == "1/2-1/2" else 1.0) for w, _b, r in played)
    g_pts = len(played) - s_pts

    def pts(v):
        return f"{int(v)}½" if v % 1 else f"{int(v)}"
    their_games = (DATA / "games.pgn").read_text().count("[Event ")
    positions = sum(len(g["evals"]) for g in load_json(DATA / "evals.json")["games"])

    fig = plt.figure(figsize=(7.2, 9.0), dpi=150)
    fig.text(0.08, 0.93, "WORLD CHESS CHAMPIONSHIP 2026 · GENEVA", size=11, color=MUTED, weight="semibold")
    # names, each with its chart colour beside it
    fig.add_artist(Circle((0.093, 0.866), 0.011, transform=fig.transFigure, color=GUKESH))
    fig.text(0.12, 0.866, "Gukesh", size=34, weight="semibold", va="center")
    fig.text(0.415, 0.866, "vs", size=24, color=MUTED, va="center")
    fig.add_artist(Circle((0.523, 0.866), 0.011, transform=fig.transFigure, color=SINDAROV))
    fig.text(0.55, 0.866, "Sindarov", size=34, weight="semibold", va="center")
    lead = "Sindarov leads" if s_pts > g_pts else "Gukesh leads" if g_pts > s_pts else "Level at"
    score = f"{pts(max(s_pts, g_pts))}–{pts(min(s_pts, g_pts))}" if s_pts != g_pts else f"{pts(s_pts)}–{pts(g_pts)}"
    fig.text(0.08, 0.805, f"{lead} {score} after {len(played)} games · {14 - len(played)} to go",
             size=15, color=INK2, va="center")

    # hero number
    fig.text(0.08, 0.705, f"{probs[-1]:.0%}", size=104, weight="semibold", va="center")
    fig.text(0.08, 0.615, "Sindarov's chance to win the match", size=17, color=INK, va="center")

    # how it moved, game by game
    ax = fig.add_axes([0.11, 0.405, 0.78, 0.15])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    x = np.arange(len(probs))
    y = np.array(probs) * 100
    ax.plot(x, y, color=SINDAROV, lw=3, solid_capstyle="round", solid_joinstyle="round")
    for xi in (0, len(x) - 1):
        dot(ax, xi, y[xi], SINDAROV)
    ax.annotate(f"{y[0]:.0f}% before game 1", (0, y[0]), xytext=(0, -22), textcoords="offset points",
                ha="left", size=11.5, color=INK2)
    ax.annotate(f"{y[-1]:.0f}% after game {len(played)}", (x[-1], y[-1]), xytext=(-14, 2),
                textcoords="offset points", ha="right", va="center", size=11.5, color=INK2)
    ax.set_ylim(min(y) - 6, max(y) + 3)
    ax.set_xlim(-0.15, len(x) - 0.85)

    # what went into it
    tiles = [(f"{their_games:,}", "games of theirs\nsince 2023"),
             (f"{round(positions, -3):,}", "positions checked\nby Stockfish"),
             ("200,000", "simulated\nmatches")]
    w, gap, x0, y0, h = 0.267, 0.02, 0.08, 0.165, 0.17
    for i, (val, label) in enumerate(tiles):
        xi = x0 + i * (w + gap)
        fig.add_artist(FancyBboxPatch((xi, y0), w, h, boxstyle="round,pad=0,rounding_size=0.015",
                                      transform=fig.transFigure, facecolor=PANEL, edgecolor="none"))
        fig.text(xi + 0.03, y0 + h - 0.045, val, size=24, weight="semibold", va="center")
        fig.text(xi + 0.03, y0 + 0.055, label, size=11.5, color=INK2, va="center", linespacing=1.35)

    fig.text(0.08, 0.075, "A weekend data project. The charts are next →", size=12.5, color=INK2)
    return fig


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    fc = load_json(OUT / "forecast.json")
    played = finished_games()
    n = len(played)
    fig, probs = win_chance(played, fc)
    fig.savefig(DEST / "1_win_chance.png")
    cover(played, probs).savefig(DEST / "0_cover.png")
    print("win chance after each game:", " ".join(f"{p:.1%}" for p in probs))
    decisive = [i for i, (_w, _b, r) in enumerate(played, 1) if r != "1/2-1/2"]
    if decisive:
        fig, info = game_chart(decisive[-1], n)
        fig.savefig(DEST / "2_game.png")
        print(f"game {decisive[-1]} turning point:", info)
    mistakes(n).savefig(DEST / "3_mistakes.png")
    vs_rating(n).savefig(DEST / "4_vs_rating.png")
    final_score(fc, n).savefig(DEST / "5_final_score.png")
    plt.close("all")
    print("saved to", DEST)


if __name__ == "__main__":
    main()
