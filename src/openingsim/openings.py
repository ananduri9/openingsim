"""Compare whole openings: "London vs Queen's Gambit vs Italian, against this opponent".

An opening is a list of YOUR moves, e.g. London = ["d4", "Bf4", "e3", "Nf3", "c3"].
In each simulated game you play them in order while they're legal; the opponent replies
as they really do (their habits, then Maia), so their habits decide which variations
happen. Once the moves run out (or one isn't legal), you play as you usually do.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace

import chess

from .judge import Judge
from .models import Game
from .players import Side, play_matchup
from .policy import MovePolicy, MoveProbs
from .simulate import Summary


@dataclass
class Opening:
    name: str
    moves: list[str]  # your moves only, in SAN

    @staticmethod
    def parse(text: str) -> "Opening":
        """'London: d4 Bf4 e3' or just 'd4 Bf4 e3' (then the moves are the name)."""
        name, _, moves = text.rpartition(":")
        return Opening(name.strip() or moves.strip(), moves.split())


class OpeningPolicy:
    """Plays `opening`'s moves for `side` in order, then falls back to `base`."""

    def __init__(self, opening: Opening, side: chess.Color, base: MovePolicy, start_ply: int = 0):
        self.opening, self.side, self.base, self.start_ply = opening, side, base, start_ply

    def predict(self, boards: list[chess.Board], elos: list[tuple[int, int]]) -> list[MoveProbs]:
        out = self.base.predict(boards, elos)
        for i, board in enumerate(boards):
            if move := self.next_move(board):
                out[i] = {move: 1.0}
        return out

    def next_move(self, board: chess.Board) -> chess.Move | None:
        if board.turn != self.side or board.ply() - self.start_ply > 2 * len(self.opening.moves) + 1:
            return None  # cheap exit: long past the opening
        matched, yours = self.progress(board)
        if matched == yours < len(self.opening.moves):
            return _parse(board, self.opening.moves[matched])
        return None

    def progress(self, board: chess.Board) -> tuple[int, int]:
        """(opening moves you played in a row, your moves so far), counted from start_ply."""
        b, matched, yours = board.root(), 0, 0
        for ply, move in enumerate(board.move_stack):
            if ply >= self.start_ply and b.turn == self.side:
                if matched == yours < len(self.opening.moves) and _parse(b, self.opening.moves[matched]) == move:
                    matched += 1
                yours += 1
                if yours > len(self.opening.moves):
                    break
            b.push(move)
        return matched, yours


def _parse(board: chess.Board, san: str) -> chess.Move | None:
    try:
        return board.parse_san(san)
    except ValueError:  # not legal here
        return None


def check_opening(opening: Opening, start: chess.Board, side: chess.Color) -> None:
    """Raise ValueError if a move is a typo or impossible (ignoring the opponent's moves)."""
    board = start.copy()
    for san in opening.moves:
        if board.turn != side:
            board.push(chess.Move.null())  # let the opponent "pass"
        if _parse(board, san) is None:
            where = chess.Board().variation_san(start.move_stack) if start.move_stack else "the start"
            raise ValueError(f"{opening.name}: you can't play {san!r} at that point (starting from {where}). "
                             "List your moves only, in standard notation, e.g. 'London: d4 Bf4 e3 Nf3 c3'.")
        board.push_san(san)


def fit_to_position(opening: Opening, start: chess.Board, side: chess.Color) -> Opening:
    """Check the opening works from `start`. If it lists moves you've already played to get
    there (e.g. the London's d4, after 1. d4), leave those out. Raises ValueError if it can't work."""
    if not opening.moves:
        raise ValueError(f"{opening.name}: add your moves, e.g. 'London: d4 Bf4 e3 Nf3 c3'.")
    try:
        check_opening(opening, start, side)
        return opening
    except ValueError:
        board, yours = start.root(), []
        for move in start.move_stack:
            if board.turn == side:
                yours.append(move)
                if len(yours) > len(opening.moves) or _parse(board, opening.moves[len(yours) - 1]) != move:
                    raise
            board.push(move)
        rest = Opening(opening.name, opening.moves[len(yours):])
        if not yours or not rest.moves:
            raise
        check_opening(rest, start, side)
        return rest


@dataclass
class PlayedOpening:
    opening: Opening
    games: int  # how many of the player's real games started this way
    score: float  # the player's real score in those games


def from_history(games: list[Game], color: chess.Color, start: chess.Board, moves: int = 3,
                 limit: int = 5, min_games: int = 5) -> list[PlayedOpening]:
    """The openings a player really plays from `start`: their most common first `moves` moves.

    `games` are the player's games as `color`. Lines with a capture (e.g. d4 dxe5) are
    skipped: they only make sense against one reply, not as a plan. Each opening is named
    after the opening family the site gave most of those games (e.g. "Queen's Gambit").
    """
    prefix = [m.uci() for m in start.move_stack]
    groups: dict[tuple[str, ...], list[Game]] = defaultdict(list)
    for game in games:
        ucis = game.moves.split()
        if ucis[: len(prefix)] != prefix:
            continue  # didn't go through the start position
        board, mine = start.copy(), []
        for uci in ucis[len(prefix):]:
            move = chess.Move.from_uci(uci)
            if board.turn == color:
                mine.append(board.san(move))
                if len(mine) == moves:
                    groups[tuple(mine)].append(game)
                    break
            board.push(move)

    # The same moves in another order are the same plan: keep the order you use most.
    plans: dict[frozenset, tuple[tuple[str, ...], list[Game]]] = {}
    for sans, group in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        plans.setdefault(frozenset(sans), (sans, []))[1].extend(group)

    found, names = [], set()
    for sans, group in sorted(plans.values(), key=lambda plan: -len(plan[1])):
        if len(group) < min_games or len(found) == limit:
            break
        if any("x" in san for san in sans):
            continue
        families = Counter(_family(g.opening) for g in group if g.opening)
        name = families.most_common(1)[0][0] if families else " ".join(sans)
        if name in names:  # two lines in the same family: tell them apart
            name = f"{name} ({' '.join(sans)})"
        names.add(name)
        score = sum(g.score_for(chess.COLOR_NAMES[color]) for g in group) / len(group)
        found.append(PlayedOpening(Opening(name, list(sans)), len(group), score))
    return found


FAMILY_ENDS = {"Defense", "Defence", "Game", "Opening", "Gambit", "Attack", "System"}


def _family(name: str) -> str:
    """'Queens Gambit Accepted Central Variation' or "Queen's Gambit Accepted: ..." -> "Queen(')s Gambit"."""
    words = name.split(":")[0].split()
    for i, word in enumerate(words):
        if word in FAMILY_ENDS:
            return " ".join(words[: i + 1])
    return " ".join(words[:3])


@dataclass
class OpeningResult:
    name: str
    moves: list[str]
    result: Summary  # from your point of view
    followed: float  # share of games where you got to play every move of the opening
    gain: float | None = None  # vs how you usually play from here
    gain_margin: float | None = None


def compare_openings(
    start: chess.Board, you: Side, opponent: Side, judge: Judge, openings: list[Opening],
    games: int = 1000, until_move: int = 30, seed: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[OpeningResult], Summary]:
    """Each opening vs the opponent, plus how you do playing as usual. Best first."""
    for opening in openings:
        check_opening(opening, start, you.color)
    if progress:
        progress("your usual moves")
    _, wdls = play_matchup(start, you, opponent, judge, games, until_move, seed)
    usual = Summary.of(wdls, you.color)

    results = []
    for opening in openings:
        if progress:
            progress(opening.name)
        policy = OpeningPolicy(opening, you.color, you.policy, start_ply=len(start.move_stack))
        sims, wdls = play_matchup(start, replace(you, policy=policy), opponent, judge, games, until_move, seed)
        summary = Summary.of(wdls, you.color)
        followed = sum(policy.progress(g.board)[0] == len(opening.moves) for g in sims) / len(sims)
        results.append(OpeningResult(opening.name, opening.moves, summary, followed,
                                     summary.score - usual.score, math.hypot(summary.margin, usual.margin)))
    results.sort(key=lambda r: -r.result.score)
    return results, usual
