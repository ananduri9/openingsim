"""Game sources. To add a new one, write a module with `fetch_games(...)` and register it here.

Every source's `fetch_games(username, speeds, since_ms, max_games)` yields `Game`s, newest first.
"""

from . import chesscom, lichess
from ._http import SourceError

SOURCES = {
    "lichess": lichess.fetch_games,
    "chesscom": chesscom.fetch_games,
}

__all__ = ["SOURCES", "SourceError"]
