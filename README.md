# openingsim

**Which chess opening should *you* play, against *this* opponent?**

Opening books and engines tell you what's objectively best. But at club level, what matters
is what works in practice: which lines lead to positions where *you* tend to do well and
*your opponent* tends to go wrong. openingsim estimates that by simulating thousands of
games between "you" and "them", each playing like the real person, and counting who wins.

## How it works

1. **Download real games** from Lichess and/or Chess.com, for you and (optionally) an opponent.
2. **Imitate both players.** In positions a player has reached before, they pick moves the way
   they really did (e.g. 70% e4, 30% d4). Elsewhere, [Maia-3](https://github.com/CSSLab/maia3),
   a neural network trained to predict the moves *humans* of a given rating play, mistakes
   included, picks for them at their rating.
3. **Play out games:** about 1,000 per option, from the position you're asking about to move 30.
4. **Score them.** Checkmates and draws count as-is; unfinished games are judged by
   [Stockfish](https://stockfishchess.org/) (its win/draw/loss estimate for the final position).
5. **Compare** each option to how you usually play, with a margin of error. An option only
   counts as *better* if it beats your usual play by more than that margin. With 1,000 games
   per option, differences under about 3% are usually just luck.

Example: you as White (rated 1170) against a specific Lichess player (rated 1640):
```
Opening                Your score     vs. your usual   Fully played
Queen's Gambit         31.7% ± 2.8%   +0.8% ± 3.9%          100%
London                 31.3% ± 2.8%   +0.4% ± 3.9%           98%
Italian                16.4% ± 2.2%   -14.5% ± 3.6%         100%
(your usual moves)     30.9% ± 2.8%
```
Reading it: the Queen's Gambit and the London are about the same as what you already play
(the gains are smaller than the margins); the Italian would be a clear mistake against this player.

## Setup

Needs Python 3.11 or 3.12 (not 3.13 yet, because of Maia-3) and Stockfish. Tested on macOS
(Apple Silicon, uses the GPU); Linux should work too, and an NVIDIA GPU is used if present.

```bash
brew install stockfish                 # Linux: sudo apt install stockfish
git clone <this repo's URL> openingsim && cd openingsim
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'
source .venv/bin/activate              # in each new terminal
```
The Maia-3 model (21 MB) downloads automatically the first time it's needed.

**GPU trouble?** If an NVIDIA GPU crashes mid-run (`CUDA error: ...`), openingsim switches to the
CPU, which is slower, and says so in the terminal. To skip the GPU entirely, set
`OPENINGSIM_DEVICE=cpu` before starting (Windows PowerShell: `$env:OPENINGSIM_DEVICE="cpu"`).

## Quick start

```bash
openingsim fetch chesscom <your-username>            # or: fetch lichess <your-username>
openingsim fetch lichess <opponent-username>         # optional: someone to prepare against
openingsim ui                                         # opens the app in your browser
```
`fetch` gets the last year of games; add `--all-time` for everything, or `--since 2024-01-31`.
Downloads are incremental: re-running it only gets new games. Rapid games by default;
use `--tc blitz`, `--tc rapid,blitz` or `--tc all`.

## The app (`openingsim ui`)

Runs locally at http://localhost:8501 (not reachable from other computers). Enter your
username(s), color, time control and period (the last year by default) in the sidebar; your
username is remembered. All pages share one board position:
drag pieces, or click moves, to get anywhere.

- **My openings:** your opening tree. Every move you've played, how often, and how you scored,
  with arrows colored blue (better than your average), gray (about the same) or red (worse).
  Also lists your *key positions*: weak spots, and lines where you or your opponents vary.
- **Compare:** what's your best *next move* in the current position? Tries the moves you play
  there plus Maia's top suggestions, and ranks them against your usual mix.
- **Try openings:** which *whole opening* should you play? Click the ones to test: the
  openings you play most (from your games), popular ones that fit the position, or your own,
  typed as a list of your moves (`London: d4 Bf4 e3 Nf3 c3`). In each simulated game you stick to those moves while
  they're legal, and the opponent replies the way they really do. Start from a position (e.g.
  after 1. e4) to compare Black defenses.
- **Moves to fix:** opening moves you play regularly that cost you. Stockfish compares each one
  with the best move, and the list puts costly, frequent and early moves first. Your real score
  after each move is shown beside it.
- **Accuracy:** how often the app guesses your exact opening move, tested on your newest games
  using habits learned only from the older ones.

The opponent can be **your real opponents** (the moves people actually played against you;
the default), **a specific player** (download their games first), or **a typical player**
(Maia only). Results are saved and can be reopened without re-simulating.

## Commands

Everything in the app is also available from the terminal (`openingsim <command> --help`):

| Command | What it does |
|---|---|
| `fetch <lichess\|chesscom> <user>` | download games (only new ones on re-runs) |
| `stats <user>` | how many games are stored, by time control and color |
| `tree <user> --color white` | your opening tree with scores (`--start "e4 c5"` to zoom in) |
| `positions <user>` | your key positions |
| `compare <user> --line "d4 d5 c4 dxc4"` | rank your next-move options in a position |
| `openings <user> [--try "London: d4 Bf4 e3 Nf3"]` | compare whole openings (default: the ones you play most) |
| `recommend <user>` | check all your key positions and summarize the best changes |
| `mistakes <user>` | opening moves you play regularly that cost you win chance |
| `calibrate <user>` | how well Maia predicts you, and your "Maia-equivalent" rating |
| `backtest <user>` | trust check: simulated vs your real results in lines you play often |
| `predict` / `simulate --line ...` | raw Maia predictions / simulations for any position and ratings |
| `ui` | the visual app |

Common options: `--color white|black`, `--tc rapid`, `--period year|2years|all`, `--opponent <user>` (or `maia` for a
typical player), `--elo N` / `--opp-elo N` to override ratings, `--games N`, `--seed N`.
Several accounts for one person: `openingsim stats alice alice_lichess`.

## Good to know

- **Ratings** come from the players' recent games and are always printed with their source.
  Chess.com and Lichess ratings aren't on the same scale (Lichess usually runs higher, and
  Maia was trained on Lichess), so you'll see a warning when the two are mixed. `calibrate`
  suggests an `--elo` to use instead.
- **Personal style only covers the opening.** Players imitate their real moves in positions
  they've reached before (roughly the first 12 moves); after that both sides are generic Maia
  at their rating.
- **More games = more personal.** With few games, a player falls back smoothly to Maia at
  their rating.
- **Expect rough, not exact, answers.** Run `backtest` to see how well simulated scores match
  your real ones. In our tests they matched within the margin of error in all 10 lines checked.
- Games are stored in `data/openingsim.db` (set `OPENINGSIM_DB` to change it). An optional
  `LICHESS_TOKEN` environment variable makes Lichess downloads a bit faster.

## Code layout

```
src/openingsim/
  sources/      download games: lichess.py, chesscom.py (add a site: new module + entry in __init__.py)
  db.py         SQLite storage
  tree.py       opening tree + key positions
  policy/       who picks the moves: maia3.py (Maia-3), habits.py (a player's real moves)
  players.py    set up both sides: how they play + their rating
  simulate.py   play many games from a position
  judge.py      score unfinished games: Stockfish or Maia
  compare.py    rank next-move options
  openings.py   compare whole openings
  popular.py    well-known openings to suggest
  mistakes.py   regular opening moves that cost you
  calibrate.py  rating fit, prediction accuracy, backtest
  cli.py        terminal commands
  ui/           the Streamlit app: app.py (pages), board.py (draggable board), charts.py
```
Move-picking (`MovePolicy`), judging (`Judge`) and game sources are small interfaces, so new
models, judges or sites plug in without touching the rest. Run the tests with `pytest`.

## Planned / tried

- Planned: fine-tuning Maia on one player's games, so their style carries past the opening.
  See [docs/fine-tuning.md](docs/fine-tuning.md).
- Tried, not kept: a "tactical filter" against long-shot blunders (it made no measurable
  difference). See [docs/tactical-filter.md](docs/tactical-filter.md).

## Credits & licenses

[Maia-3](https://github.com/CSSLab/maia3) (CSSLab, University of Toronto; AGPL-3.0) and
[Stockfish](https://stockfishchess.org/) (GPL-3.0) are installed as dependencies, not
included here. Games come from the public [Lichess](https://lichess.org/api) and
[Chess.com](https://www.chess.com/news/view/published-data-api) APIs.
