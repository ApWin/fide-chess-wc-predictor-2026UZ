# Gukesh vs Sindarov: match predictor

A forecast for the 2026 World Chess Championship match (Geneva, Nov 24 – Dec 12) built from:

1. **Rating baseline**: a win/draw/loss model fitted on elite games, then a Monte Carlo of the
   14 classical games plus rapid and blitz tiebreaks, starting from the games already played.
2. **Time pressure**: how often each player drops under 10 minutes, and (with Stockfish) how much worse
   their moves get when they do, compared with the typical 2600+ player in the same events.
3. **Opening matchup**: each player's repertoire as White and Black, the likely openings when those
   repertoires meet, and (with Stockfish) who comes out of those openings better.

Each feature is backtested: habits measured on games before July 2025 are checked against results after
it, beyond what ratings expected. The forecast keeps only as much of each feature as that check supports.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install chess pandas numpy requests scipy matplotlib
```

Stockfish (for move-quality analysis): put the binary at `tools/stockfish`. This project uses the official
Stockfish 19 macOS build from github.com/official-stockfish/Stockfish/releases.

## Run

```bash
.venv/bin/python src/fetch_games.py          # add --refresh after each match game (re-downloads the match only)
.venv/bin/python src/game_model.py
.venv/bin/python src/engine_eval.py          # Stockfish, about an hour the first time; only new games after that
.venv/bin/python src/time_pressure.py
.venv/bin/python src/openings.py
.venv/bin/python src/situations.py
.venv/bin/python src/experience.py
.venv/bin/python src/forecast.py
.venv/bin/python src/report.py               # writes output/datasets/*.json for the results page
.venv/bin/python src/linkedin_charts.py      # optional: chart images for sharing, in output/linkedin/
```

## Findings so far (after games 1–2, both drawn)

- Ratings alone: Sindarov 81.7%. With all three features: Sindarov 84.1%, tiebreaks 12.5%.
- Time trouble, how often: Sindarov is under 10 minutes in 43% of classical games (opponents 66%); Gukesh in
  78% (opponents 73%). 86% of the spread between elite players is real. Worth +8.3 Elo per game to Sindarov.
- Time trouble, how much it hurts: neither results (0% real) nor Stockfish move quality (6% real) show reliable
  differences between players. Within the same game, elite players' moves under 10 minutes are no worse than
  their other moves; the hard positions are where they spend the time. The move-quality backtest slope was
  -0.6 +- 0.55, so the forecast keeps none of it.
- Openings: results carry about 1% real signal; Stockfish's evaluation after move 20 carries 10%. For these
  two players the edges are small (net -0.5 Elo per game for Sindarov).
- Big-stage experience: in big events the typical elite player scores 24 Elo below their own ordinary events;
  15% of the spread between players is real. Gukesh (+16 vs rating in big events, +13 elsewhere) and Sindarov
  (+81, +72) both hold up better than average by about the same amount, so each gets +7.4 Elo per game and
  the forecast doesn't move. Backtest (split October 2025): slope -0.4 +- 1.8, keep 68%.
- Match situations: in elite round robins, the game after a loss is +20 +- 19 Elo against rating and the
  game after a win -13 +- 18 Elo, both flipping sign between halves of the data. Must-win players in World Cup
  knockouts won 22 second games against 16.7 expected, nearly all of it in 2023. None passes the check
  (2 standard errors from zero, same sign in both halves), so the headline is unchanged. At face value they
  leave the winner odds the same and raise the tiebreak chance from 12.5% to 14.6%.
- Side finding: Sindarov makes fewer mistakes than Gukesh with time on the clock (6.5% vs 10.3% of moves with
  more than 30 minutes left). That is general accuracy, not one of the two features.

## Files

| File | What it does |
|---|---|
| `src/fetch_games.py` | Finds Lichess broadcast events since 2023, downloads them, keeps both players' games (with clock times) in `data/games.pgn` |
| `src/game_model.py` | Fits the single-game win/draw/loss model for classical, rapid and blitz |
| `src/simulate.py` | Match simulation with optional Elo adjustments per player and colour |
| `src/time_pressure.py` | Time-trouble profile and match adjustment |
| `src/openings.py` | Repertoire trees, likely openings, opening edge |
| `src/engine_eval.py` | Stockfish evaluation after every move of every elite classical game, with clocks (`data/evals.json`) |
| `src/engine_data.py` | Turns evaluations into expected score and per-move losses; the backtest calibration rule |
| `src/experience.py` | Big-stage experience: each player's record in Candidates, World Cups, Grand Swiss and title matches vs ordinary events |
| `src/situations.py` | Match-situation effects: the game after a loss or win, and must-win games |
| `src/forecast.py` | Runs baseline, each feature, both combined, and a face-value run with match situations |

## Data sources

- Games and clocks: [Lichess broadcasts](https://lichess.org/broadcast) API
- Current FIDE ratings: Lichess FIDE player API
- Opening names: [lichess-org/chess-openings](https://github.com/lichess-org/chess-openings)
# fide-chess-wc-predictor-2026UZ
# fide-chess-wc-predictor-2026UZ
