"""Set up the two sides of a simulation: who they are, how they play, and their rating.

Ratings come straight from the games (Chess.com or Lichess, whichever has the most
games) and every Side carries a plain-English note saying exactly where its rating
came from. Maia was trained on Lichess ratings; `openingsim calibrate` estimates
the Maia-equivalent rating if you want to override with --elo / --opp-elo.
"""

import statistics
from collections import Counter
from dataclasses import dataclass

import chess

from .db import GameDB
from .models import Game
from .policy import MovePolicy
from .policy.habits import HabitPolicy, Habits, habits_from_tree
from .tree import Node, build_tree

SITE_NAMES = {"chesscom": "Chess.com", "lichess": "Lichess"}
RECENT_GAMES = 50


@dataclass
class Side:
    name: str  # e.g. "ananduri123" or "your real opponents"
    color: chess.Color
    policy: MovePolicy
    rating: int
    rating_note: str  # where the rating came from, shown to the user
    style_note: str  # how this side picks moves, shown to the user
    habits: Habits


def load_you(
    db: GameDB, usernames: list[str], color: chess.Color, speeds, source, maia: MovePolicy,
    elo: int | None = None,
) -> tuple[Side, Node]:
    """You: your real moves (from your games as `color`) + Maia at your rating."""
    games = _games(db, usernames, color, speeds, source)
    tree = build_tree(games, _name(color))
    all_games = db.games(usernames, speeds=speeds, source=source)  # both colors, for the rating
    rating, note = _rating(all_games, lambda g: _own_elo(g, usernames), "your", elo)
    habits = habits_from_tree(tree, color)
    side = Side(usernames[0], color, HabitPolicy(habits, maia), rating, note,
                f"your real moves from {len(games)} games, then Maia", habits)
    return side, tree


TYPICAL = "maia"  # --opponent maia: a typical player at the rating (Maia only)


def load_opponent(
    db: GameDB, your_tree: Node, your_usernames: list[str], color: chess.Color, speeds, source,
    maia: MovePolicy, opponent: list[str] | None = None, opp_elo: int | None = None,
) -> Side:
    """The other side, playing `color`. Three options:
      - no opponent          -> your real opponents: the moves people actually played against you
      - opponent = ["maia"]  -> a typical player (Maia only)
      - opponent = [name...] -> that player's real moves (their games as `color`) + Maia
    `opp_elo` overrides the rating in every case.
    """
    if opponent and opponent != [TYPICAL]:
        games = _games(db, opponent, color, speeds, source)
        if not games:
            raise ValueError(f"No {_name(color)} games stored for {opponent[0]}. "
                             f"Run `openingsim fetch` for them first.")
        tree = build_tree(games, _name(color))
        all_games = db.games(opponent, speeds=speeds, source=source)
        rating, note = _rating(all_games, lambda g: _own_elo(g, opponent), "their", opp_elo)
        habits = habits_from_tree(tree, color)
        return Side(opponent[0], color, HabitPolicy(habits, maia), rating, note,
                    f"their real moves from {len(games)} games, then Maia", habits)

    your_games = _games(db, your_usernames, not color, speeds, source)
    rating, note = _rating(your_games, lambda g: _opp_elo(g, your_usernames), "your opponents'", opp_elo)
    if opponent == [TYPICAL]:
        return Side("a typical player", color, maia, rating, note, "Maia only", {})
    habits = habits_from_tree(your_tree, color)
    return Side("your real opponents", color, HabitPolicy(habits, maia), rating, note,
                f"moves your opponents played against you in {your_tree.games} games, then Maia", habits)


def _games(db: GameDB, usernames, color: chess.Color, speeds, source) -> list[Game]:
    return db.games(usernames, color=_name(color), speeds=speeds, source=source)


def _rating(games: list[Game], elo_of, whose: str, override: int | None) -> tuple[int, str]:
    """Median rating over the most recent games on the site with the most games."""
    if override is not None:
        return override, "set with --elo" if whose == "your" else "set with --opp-elo"
    if not games:
        return 1500, "no games found, using 1500"
    site = Counter(g.source for g in games).most_common(1)[0][0]
    recent = [e for g in games if g.source == site and (e := elo_of(g))][-RECENT_GAMES:]
    if not recent:
        return 1500, "no ratings found, using 1500"
    median = round(statistics.median(recent))
    return median, f"median of {whose} {SITE_NAMES.get(site, site)} ratings, last {len(recent)} games"


def _own_elo(game: Game, usernames: list[str]) -> int | None:
    color = next((c for u in usernames if (c := game.color_of(u))), None)
    return game.white_elo if color == "white" else game.black_elo


def _opp_elo(game: Game, usernames: list[str]) -> int | None:
    color = next((c for u in usernames if (c := game.color_of(u))), None)
    return game.black_elo if color == "white" else game.white_elo


def _name(color: chess.Color) -> str:
    return "white" if color == chess.WHITE else "black"


def load_sides(db: GameDB, usernames: list[str], color: chess.Color, speeds, source, maia: MovePolicy,
               opponent: str | None = None, opp_elo: int | None = None, elo: int | None = None,
               ) -> tuple[Side, Side, Node]:
    """You + your opponent for one color. Raises ValueError with a user-facing message."""
    if not db.games(usernames, color=_name(color), speeds=speeds, source=source):
        raise ValueError("No matching games stored. Run `openingsim fetch` first, or check the "
                         "time control / color.")
    you, root = load_you(db, usernames, color, speeds, source, maia, elo)
    opp = load_opponent(db, root, usernames, not color, speeds, source, maia,
                        [opponent] if opponent else None, opp_elo)
    return you, opp, root


def rating_warning(you: Side, opp: Side, username: str) -> str | None:
    """A plain-English note when ratings come from Chess.com and/or mix sites."""
    sites = {site for s in (you, opp) for site in ("Chess.com", "Lichess") if site in s.rating_note}
    if sites == {"Chess.com", "Lichess"}:
        return ("Warning: you're comparing a Chess.com rating with a Lichess rating. Lichess ratings "
                "usually run higher, so this matchup may look more lopsided than it is. "
                f"Run `openingsim calibrate {username}` and pass --elo to put you on the Lichess scale.")
    if "Chess.com" in sites:
        return ("Note: these are Chess.com ratings. Maia was trained on Lichess ratings, which usually "
                f"run higher. Run `openingsim calibrate {username}` to see your Maia-equivalent rating.")
    return None
