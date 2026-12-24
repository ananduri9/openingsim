"""Opening moves you play out of habit that cost you: which standard choices should you change?

  find_habits   - the moves you play again and again, from your real games
  find_mistakes - ask Stockfish what each one costs compared with the best move
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import chess

from .tree import Node, line_text

OPENING_MOVES = 12  # matches tree.DEFAULT_MAX_PLY
MIN_TIMES = 5
MIN_SHARE = 0.3
MIN_COST = 0.03
SCAN_DEPTH = 16  # deeper than the simulation judge: here single moves matter


@dataclass
class Habit:
    """A move you regularly play in one position (however you got there)."""

    fen: str
    line: list[str]  # your most common way to reach the position (UCI moves)
    line_text: str
    move: str  # UCI
    san: str
    visits: int  # times you moved from this position
    played: Node  # your real results after the move

    @property
    def times(self) -> int:
        return self.played.games

    @property
    def share(self) -> float:
        return self.times / self.visits

    @property
    def move_number(self) -> int:
        return len(self.line) // 2 + 1


@dataclass
class Mistake:
    habit: Habit
    best: str  # UCI
    best_san: str
    cost: float  # win chance lost compared with the best move, 0..1

    @property
    def priority(self) -> float:
        """Cost x how often you play it, with earlier moves counting more (1 at move 1, 0.5 at move 12)."""
        early = 1 - 0.5 * (self.habit.move_number - 1) / (OPENING_MOVES - 1)
        return self.cost * self.habit.times * early


class MoveJudge(Protocol):
    def compare_to_best(self, items: list[tuple[chess.Board, chess.Move]]
                        ) -> list[tuple[chess.Move, float]]: ...


def find_habits(root: Node, color: str, min_times: int = MIN_TIMES,
                min_share: float = MIN_SHARE) -> list[Habit]:
    """Your regular moves. Different move orders reaching the same position are counted together."""
    reached: dict[str, list[tuple[Node, list[Node]]]] = {}

    def walk(node: Node, line: list[Node]) -> None:
        if node.white_to_move == (color == "white") and node.children:
            epd = " ".join(node.fen.split()[:4])  # FEN minus move counters
            reached.setdefault(epd, []).append((node, line))
        for child in node.children.values():
            walk(child, line + [child])

    walk(root, [])
    habits = []
    for places in reached.values():
        node, line = max(places, key=lambda p: p[0].games)
        totals: dict[str, Node] = {}
        for place, _ in places:
            for uci, child in place.children.items():
                t = totals.setdefault(uci, Node(child.ply, child.fen, child.san, uci))
                t.wins += child.wins
                t.draws += child.draws
                t.losses += child.losses
        visits = sum(t.games for t in totals.values())
        for uci, t in totals.items():
            if t.games >= min_times and t.games / visits >= min_share:
                habits.append(Habit(node.fen, [n.uci for n in line], line_text(line), uci, t.san, visits, t))
    return habits


def find_mistakes(habits: list[Habit], judge: MoveJudge, min_cost: float = MIN_COST) -> list[Mistake]:
    """Habits that cost at least `min_cost`, most worth fixing first."""
    items = [(chess.Board(h.fen), chess.Move.from_uci(h.move)) for h in habits]
    found = [
        Mistake(h, best.uci(), board.san(best), cost)
        for h, (board, _), (best, cost) in zip(habits, items, judge.compare_to_best(items))
        if cost >= min_cost
    ]
    return sorted(found, key=lambda m: -m.priority)


def scan(root: Node, color: str, open_engine: Callable[[], object], min_cost: float = MIN_COST,
         min_times: int = MIN_TIMES) -> list[Mistake]:
    """find_habits + find_mistakes, opening the engine only if there's something to check."""
    habits = find_habits(root, color, min_times)
    if not habits:
        return []
    judge = open_engine()
    try:
        return find_mistakes(habits, judge, min_cost)
    finally:
        judge.close()
