"""Download games from Chess.com: https://www.chess.com/news/view/published-data-api"""

import io
from collections.abc import Iterator
from datetime import UTC, datetime

import chess
import chess.pgn

from ..models import Game
from ._http import get

ARCHIVES_URL = "https://api.chess.com/pub/player/{username}/games/archives"
DRAW_RESULTS = {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}


def fetch_games(
    username: str,
    speeds: list[str] | None = None,
    since_ms: int | None = None,
    max_games: int | None = None,
) -> Iterator[Game]:
    """Yield a user's games, newest first. Chess.com serves one archive per month."""
    archives = get(ARCHIVES_URL.format(username=username.lower())).json()["archives"]
    if since_ms:
        since = datetime.fromtimestamp(since_ms / 1000, tz=UTC)
        archives = [url for url in archives if _archive_month(url) >= (since.year, since.month)]

    count = 0
    for url in reversed(archives):  # newest month first
        for raw in reversed(get(url).json()["games"]):
            # Cheap filters first: parsing the PGN is the slow part.
            if speeds and _speed(raw) not in speeds:
                continue
            if since_ms and raw["end_time"] * 1000 <= since_ms:
                continue
            game = parse_game(raw)
            if game is None:
                continue
            yield game
            count += 1
            if max_games and count >= max_games:
                return


def parse_game(raw: dict) -> Game | None:
    """Convert one Chess.com JSON game to a Game. Returns None for games we skip."""
    if raw.get("rules") != "chess":
        return None  # chess960, bughouse, ...
    if raw.get("initial_setup", chess.STARTING_FEN) != chess.STARTING_FEN:
        return None

    w, b = raw["white"], raw["black"]
    if w["result"] == "win":
        result = "1-0"
    elif b["result"] == "win":
        result = "0-1"
    elif w["result"] in DRAW_RESULTS:
        result = "1/2-1/2"
    else:
        return None

    pgn = chess.pgn.read_game(io.StringIO(raw["pgn"]))
    moves = " ".join(m.uci() for m in pgn.mainline_moves())

    tc = raw.get("time_control", "-")
    if tc.isdigit():
        tc += "+0"
    return Game(
        source="chesscom",
        game_id=raw.get("uuid") or raw["url"].rsplit("/", 1)[-1],
        white=w["username"],
        black=b["username"],
        white_elo=w.get("rating"),
        black_elo=b.get("rating"),
        result=result,
        speed=_speed(raw),
        time_control=tc,
        rated=bool(raw.get("rated")),
        played_at=raw["end_time"] * 1000,
        moves=moves,
        eco=pgn.headers.get("ECO"),
        opening=_opening_name(pgn.headers.get("ECOUrl", "")),
    )


def _speed(raw: dict) -> str:
    return "correspondence" if raw["time_class"] == "daily" else raw["time_class"]


def _archive_month(url: str) -> tuple[int, int]:
    """'.../games/2024/01' -> (2024, 1)"""
    year, month = url.rstrip("/").split("/")[-2:]
    return int(year), int(month)


def _opening_name(eco_url: str) -> str | None:
    """'.../openings/Caro-Kann-Defense-Advance-Variation-3...Bf5' -> 'Caro Kann Defense Advance Variation'"""
    if not eco_url:
        return None
    words = []
    for word in eco_url.rsplit("/", 1)[-1].split("-"):
        if word[:1].isdigit():  # move list starts, stop here
            break
        words.append(word)
    return " ".join(words) or None
