# openingsim

Find the chess openings that score best for *you*, by simulating human-like games
(Maia) and scoring them with Stockfish. Built in phases: **all four are done** (games + opening tree, simulation, personalized advice, visual app).

## Setup
```
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'
source .venv/bin/activate
```

## Visual app
```
openingsim ui        # opens http://localhost:8501 (only reachable from this computer)
```
Pages: **My openings** (your tree on a board: drag pieces or click moves), **Compare** (simulate
your options in the current position), **Sample games** (step through simulated games),
**Trust check** (rating fit + backtest). Runs from the CLI's `compare`/`recommend` show up too.

## Usage
```
openingsim fetch lichess <user> --tc rapid          # download games (only new ones on re-run)
openingsim fetch chesscom <user> --tc rapid,blitz   # --tc all for every time control
openingsim stats <user> [<other-account>]            # what's stored
openingsim tree <user> --color white --tc rapid      # opening tree with your score
openingsim tree <user> --color black --start "e4 c5" # zoom into a line
openingsim positions <user> --color white            # key positions to simulate from

openingsim predict --line "d4 d5 c4 dxc4" --elo 1000                 # what a 1000 plays here
openingsim simulate --line "d4 d5 c4 dxc4" --white-elo 1000 --black-elo 1000
    [--games 1000] [--until-move 30] [--judge stockfish|maia|both] [--fen ...] [--seed 1]
```
Personalized advice (you play your real moves, then Maia; same for the opponent):
```
openingsim compare ananduri123 --color white --line "d4 d5 c4 dxc4"   # rank your options here
    [--opponent <username> | --opponent maia] [--opp-elo N] [--elo N] [--games 1000]
openingsim recommend ananduri123 --color white                        # check your key positions
openingsim calibrate ananduri123                                      # your Maia-equivalent rating
openingsim backtest ananduri123 --color white                         # simulated vs real scores
```
Opponent default = "your real opponents" (moves people actually played against you).
Ratings default to your Chess.com/Lichess rating (always printed, with where it came from);
`calibrate` tells you your Maia-equivalent rating if you'd rather pass `--elo`.

Simulation needs Stockfish (`brew install stockfish`). The Maia-3 model (21 MB) downloads on first use.
Works the same for an opponent's username. Games are stored in `data/openingsim.db`
(change it with `OPENINGSIM_DB`). An optional `LICHESS_TOKEN` env var makes Lichess downloads a bit faster.

## Code
```
src/openingsim/
  models.py           Game dataclass
  sources/            lichess.py, chesscom.py (add a source: new module + entry in sources/__init__.py)
  db.py               SQLite storage
  tree.py             opening tree + key positions
  policy/             move policies: who picks moves (maia3.py, habits.py; add new ones here)
  players.py          set up each side: how they play + their rating
  compare.py          rank candidate moves, recommendations
  calibrate.py        rating fit, prediction accuracy, backtest
  simulate.py         play many games from a position, then score them
  judge.py            score unfinished games: Stockfish or Maia
  ui/                 visual app: app.py (pages), board.py (draggable board), charts.py
  cli.py              commands
```
Run tests with `pytest`.

## Planned / tried
- Planned: fine-tuning Maia on one player's games, see [docs/fine-tuning.md](docs/fine-tuning.md).
- Tried, not kept: a "tactical filter" against long-shot blunders, see [docs/tactical-filter.md](docs/tactical-filter.md).
