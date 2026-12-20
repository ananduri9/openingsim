"""Play like a specific person: their real move counts, blended with a base policy (Maia).

The blend is a simple vote: each real game is one vote for the move played, and
the base policy gets `base_votes` votes spread over its probabilities.
  - a position you've reached 20 times -> your history is 20/25 = 80% of the decision
  - a position you've reached 2 times  -> 2/7 = 29%
  - a position you've never reached    -> pure base policy
So small samples fall back smoothly to Maia, with no special cases.
"""

import chess

from ..tree import Node
from . import MovePolicy, MoveProbs

Habits = dict[str, dict[str, int]]  # position (EPD) -> {move (UCI): times played}


def habits_from_tree(root: Node, side: chess.Color) -> Habits:
    """Moves played by `side` in this tree, counted per position.

    Keyed by position rather than move order, so transpositions count together.
    """
    habits: Habits = {}

    def walk(node: Node) -> None:
        if node.white_to_move == (side == chess.WHITE) and node.children:
            epd = " ".join(node.fen.split()[:4])  # FEN minus move counters
            counts = habits.setdefault(epd, {})
            for uci, child in node.children.items():
                counts[uci] = counts.get(uci, 0) + child.games
        for child in node.children.values():
            walk(child)

    walk(root)
    return habits


class HabitPolicy:
    def __init__(self, habits: Habits, base: MovePolicy, base_votes: float = 5.0):
        self.habits = habits
        self.base = base
        self.base_votes = base_votes

    def predict(self, boards: list[chess.Board], elos: list[tuple[int, int]]) -> list[MoveProbs]:
        out = []
        for board, base_probs in zip(boards, self.base.predict(boards, elos)):
            counts = self.habits.get(board.epd())
            if not counts:
                out.append(base_probs)
                continue
            total = sum(counts.values()) + self.base_votes
            out.append({
                move: (counts.get(move.uci(), 0) + self.base_votes * p) / total
                for move, p in base_probs.items()
            })
        return out
