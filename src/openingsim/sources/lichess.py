"""Download games from Lichess: https://lichess.org/api#tag/Games/operation/apiGamesUser"""

import json
import os
from collections.abc import Iterator

import chess

from ..models import Game
from ._http import get

URL = "https://lichess.org/api/games/user/{username}"
UNFINISHED = {"created", "started", "aborted", "noStart", "unknownFinish"}


def fetch_games(
    username: str,
    speeds: list[str] | None = None,
    since_ms: int | None = None,
    max_games: int | None = None,
) -> Iterator[Game]:
    """Stream a user's games, newest first."""
    params = {"opening": "true", "moves": "true"}
    if speeds:
        params["perfType"] = ",".join(speeds)
    if since_ms:
        params["since"] = since_ms + 1
    if max_games:
        params["max"] = max_games

    headers = {"Accept": "application/x-ndjson"}
    if token := os.environ.get("LICHESS_TOKEN"):  # optional: slightly faster downloads
        headers["Authorization"] = f"Bearer {token}"

    resp = get(URL.format(username=username), params=params, headers=headers, stream=True)
    for line in resp.iter_lines():
        if line:
            game = parse_game(json.loads(line))
            if game:
                yield game


def parse_game(raw: dict) -> Game | None:
    """Convert one Lichess JSON game to a Game. Returns None for games we skip."""
    if raw.get("variant") != "standard" or raw.get("initialFen"):
        return None  # variants / games from a custom position
    if raw.get("status") in UNFINISHED:
        return None
    white, black = raw["players"]["white"], raw["players"]["black"]
    if "user" not in white or "user" not in black:
        return None  # games vs the Lichess computer or anonymous players

    winner = raw.get("winner")
    result = {"white": "1-0", "black": "0-1"}.get(winner, "1/2-1/2")

    board = chess.Board()
    uci = []
    for san in raw.get("moves", "").split():
        move = board.push_san(san)
        uci.append(move.uci())

    clock = raw.get("clock")
    time_control = f"{clock['initial']}+{clock['increment']}" if clock else "-"
    opening = raw.get("opening") or {}

    return Game(
        source="lichess",
        game_id=raw["id"],
        white=white["user"]["name"],
        black=black["user"]["name"],
        white_elo=white.get("rating"),
        black_elo=black.get("rating"),
        result=result,
        speed=raw["speed"],
        time_control=time_control,
        rated=bool(raw.get("rated")),
        played_at=raw["createdAt"],
        moves=" ".join(uci),
        eco=opening.get("eco"),
        opening=opening.get("name"),
    )
