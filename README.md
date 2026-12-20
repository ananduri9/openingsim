# openingsim

Find the chess openings that score best for *you*, by simulating human-like games
(Maia) and scoring them with Stockfish. Built in phases: **Phase 1 (games + opening tree) and Phase 2 (simulation) are done.**

## Setup
```
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'
source .venv/bin/activate
```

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
  policy/             move policies: who picks moves (maia3.py; add new ones here)
  simulate.py         play many games from a position, then score them
  judge.py            score unfinished games: Stockfish or Maia
  cli.py              commands
```
Run tests with `pytest`.
