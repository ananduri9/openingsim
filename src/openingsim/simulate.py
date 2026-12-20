"""Monte Carlo simulation: play many human-like games from a position, then score them.

Two steps, kept separate so the same games can be scored by different judges:
  1. play_games  - both sides pick moves at random, weighted by their policy
  2. score_games - finished games count as-is; unfinished ones are scored by a judge
"""

import math
import random
from dataclasses import dataclass

import chess

from .judge import WDL, Judge
from .policy import MovePolicy


@dataclass
class SimGame:
    moves: list[chess.Move]  # moves played from the start position
    board: chess.Board  # final position
    end: str  # "checkmate", "stalemate", "threefold repetition", ..., or "move limit"
    result: WDL | None  # White's known result if the game ended, else None (needs a judge)


def play_games(
    start: chess.Board,
    white: MovePolicy,
    black: MovePolicy,
    white_elo: int,
    black_elo: int,
    n_games: int = 1000,
    until_move: int = 30,
    seed: int | None = None,
) -> list[SimGame]:
    """Play `n_games` from `start` until checkmate/draw or the end of move `until_move`."""
    rng = random.Random(seed)
    boards = [start.copy() for _ in range(n_games)]
    moves: list[list[chess.Move]] = [[] for _ in range(n_games)]
    done: dict[int, SimGame] = {}
    last_ply = until_move * 2  # board.ply() after Black's move `until_move`

    active = [i for i in range(n_games) if not _finish(i, boards[i], moves[i], last_ply, done)]
    while active:
        # Split by side to move *before* anyone moves, so each game moves once per round.
        groups = {color: [i for i in active if boards[i].turn == color] for color in chess.COLORS}
        for color, policy in ((chess.WHITE, white), (chess.BLACK, black)):
            ids = groups[color]
            if not ids:
                continue
            elos = (white_elo, black_elo) if color == chess.WHITE else (black_elo, white_elo)
            all_probs = policy.predict([boards[i] for i in ids], [elos] * len(ids))
            for i, probs in zip(ids, all_probs):
                move = rng.choices(list(probs), weights=list(probs.values()))[0]
                boards[i].push(move)
                moves[i].append(move)
        active = [i for i in active if not _finish(i, boards[i], moves[i], last_ply, done)]
    return [done[i] for i in range(n_games)]


def _finish(i, board, moves, last_ply, done) -> bool:
    """Record game i in `done` if it's over (or hit the move limit). Returns True if so."""
    # claim_draw=True is very slow (it tries every legal move), so check repetition directly.
    outcome = board.outcome()
    if outcome is None and board.is_repetition(3):
        outcome = chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    if outcome:
        result = {chess.WHITE: (1.0, 0.0, 0.0), chess.BLACK: (0.0, 0.0, 1.0), None: (0.0, 1.0, 0.0)}
        end = outcome.termination.name.lower().replace("_", " ")
        done[i] = SimGame(moves, board, end, result[outcome.winner])
        return True
    if board.ply() >= last_ply:
        done[i] = SimGame(moves, board, "move limit", None)
        return True
    return False


def score_games(games: list[SimGame], judge: Judge, white_elo: int, black_elo: int) -> list[WDL]:
    """White's win/draw/loss chances for every game."""
    unfinished = [g for g in games if g.result is None]
    judged = iter(judge.evaluate([g.board for g in unfinished], white_elo, black_elo))
    return [g.result if g.result is not None else next(judged) for g in games]


@dataclass
class Summary:
    """Results from one side's point of view (White unless `of(..., color=chess.BLACK)`)."""

    games: int
    score: float  # average score, 0..1
    margin: float  # 95% margin of error on score
    win: float
    draw: float
    loss: float

    @staticmethod
    def of(wdls: list[WDL], color: chess.Color = chess.WHITE) -> "Summary":
        if color == chess.BLACK:
            wdls = [(loss, d, w) for w, d, loss in wdls]
        n = len(wdls)
        scores = [w + 0.5 * d for w, d, _ in wdls]
        mean = sum(scores) / n
        variance = sum((s - mean) ** 2 for s in scores) / max(1, n - 1)
        return Summary(
            games=n,
            score=mean,
            margin=1.96 * math.sqrt(variance / n),
            win=sum(w for w, _, _ in wdls) / n,
            draw=sum(d for _, d, _ in wdls) / n,
            loss=sum(loss for _, _, loss in wdls) / n,
        )
