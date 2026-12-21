"""Core data types shared by every part of the app."""

from dataclasses import dataclass

# Speeds we store. Lichess uses all of these; Chess.com has no "classical"
# and calls correspondence "daily" (we normalize that to "correspondence").
SPEEDS = ("ultraBullet", "bullet", "blitz", "rapid", "classical", "correspondence")


@dataclass
class Game:
    source: str  # "lichess" | "chesscom"
    game_id: str
    white: str
    black: str
    white_elo: int | None
    black_elo: int | None
    result: str  # "1-0" | "0-1" | "1/2-1/2"
    speed: str  # one of SPEEDS
    time_control: str  # e.g. "600+5"
    rated: bool
    played_at: int  # unix time in milliseconds
    moves: str  # space-separated UCI moves, e.g. "e2e4 c7c5"
    eco: str | None = None
    opening: str | None = None

    def color_of(self, *usernames: str) -> str | None:
        """Return "white"/"black" if any of `usernames` played this game, else None."""
        names = {u.lower() for u in usernames}
        if self.white.lower() in names:
            return "white"
        if self.black.lower() in names:
            return "black"
        return None

    def score_for(self, color: str) -> float:
        """1 for a win, 0.5 for a draw, 0 for a loss, from `color`'s point of view."""
        if self.result == "1/2-1/2":
            return 0.5
        white_won = self.result == "1-0"
        return 1.0 if white_won == (color == "white") else 0.0
