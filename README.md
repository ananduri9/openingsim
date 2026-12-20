# openingsim

Find the chess openings that score best for *you*, by simulating human-like games
(Maia) and scoring them with Stockfish. Built in phases; **Phase 1 (games + opening tree) is done.**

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
```
Works the same for an opponent's username. Games are stored in `data/openingsim.db`
(change it with `OPENINGSIM_DB`). An optional `LICHESS_TOKEN` env var makes Lichess downloads a bit faster.

## Code
```
src/openingsim/
  models.py           Game dataclass
  sources/            lichess.py, chesscom.py (add a source: new module + entry in sources/__init__.py)
  db.py               SQLite storage
  tree.py             opening tree + key positions
  cli.py              commands
```
Run tests with `pytest`.
