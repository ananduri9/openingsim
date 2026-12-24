import shutil

import chess
import pytest

from openingsim.judge import StockfishJudge
from openingsim.mistakes import find_habits, find_mistakes, scan
from openingsim.models import Game
from openingsim.tree import build_tree


def tree(color, *lines):
    """lines: (SAN moves, times played, result)"""
    games = []
    for sans, times, result in lines:
        board = chess.Board()
        uci = " ".join(board.push_san(san).uci() for san in sans.split())
        games += [Game("lichess", f"{sans}{i}", "a", "b", 1500, 1500, result, "rapid", "", True, i, uci)
                  for i in range(times)]
    return build_tree(games, color)


class FakeEngine:
    """Every move costs what `costs` says (default 0)."""

    def __init__(self, costs):
        self.costs = costs

    def compare_to_best(self, items):
        return [(next(m for m in b.legal_moves if m != move), self.costs.get(b.san(move), 0.0))
                for b, move in items]


def test_only_regular_moves_count():
    root = tree("white", ("e4", 10, "1-0"), ("d4", 4, "1-0"), ("c4", 6, "0-1"), ("Nf3", 10, "1-0"))
    # d4: too few times. c4: only 20% of the time.
    assert {h.san for h in find_habits(root, "white")} == {"e4", "Nf3"}


def test_move_orders_are_merged():
    root = tree("white", ("Nf3 Nf6 d4 d5 c4", 3, "1-0"), ("d4 Nf6 Nf3 d5 c4", 4, "0-1"))
    habit = next(h for h in find_habits(root, "white") if h.san == "c4")
    assert (habit.times, habit.visits) == (7, 7)
    assert habit.played.score == pytest.approx(3 / 7)
    assert habit.line_text == "1. d4 Nf6 2. Nf3 d5"  # the more common way there


def test_only_your_own_moves_as_black():
    root = tree("black", ("e4 f6 d4 g5", 8, "0-1"))
    habits = find_habits(root, "black")
    assert [(h.san, h.move_number) for h in habits] == [("f6", 1), ("g5", 2)]
    assert habits[0].played.score == 1.0


def test_ranked_by_cost_frequency_and_earliness():
    root = tree("white", ("e4 e5 Nf3 Nc6 Bc4 Bc5", 10, "1-0"))
    habits = find_habits(root, "white")
    same = find_mistakes(habits, FakeEngine({"e4": 0.1, "Nf3": 0.1, "Bc4": 0.1}))
    assert [m.habit.san for m in same] == ["e4", "Nf3", "Bc4"]
    costly = find_mistakes(habits, FakeEngine({"e4": 0.04, "Nf3": 0.01, "Bc4": 0.2}))
    assert [m.habit.san for m in costly] == ["Bc4", "e4"]  # Nf3 is under the minimum


def test_no_engine_needed_without_habits():
    assert scan(tree("white", ("e4", 2, "1-0")), "white", lambda: pytest.fail("opened the engine")) == []


@pytest.mark.skipif(not shutil.which("stockfish"), reason="needs Stockfish")
@pytest.mark.parametrize("color,line,bad", [
    ("white", "f3 e5 g4 Qh4#", "g4"),
    ("black", "e4 e5 Qh5 Nc6 Bc4 Nf6 Qxf7#", "Nf6"),
])
def test_stockfish_finds_a_blunder(color, line, bad):
    found = scan(tree(color, (line, 6, "1-0")), color, lambda: StockfishJudge(10, workers=2))
    blunder = next(m for m in found if m.habit.san == bad)
    assert blunder.cost > 0.3
