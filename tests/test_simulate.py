"""Simulator tests with fake policies/judges, so they run fast without any model."""

import shutil

import chess
import pytest

from openingsim.judge import StockfishJudge
from openingsim.simulate import Summary, play_games, score_games


class UniformPolicy:
    """Every legal move equally likely."""

    def predict(self, boards, elos):
        return [{m: 1.0 for m in b.legal_moves} for b in boards]


class MateFirstPolicy:
    """Plays a checkmating move if there is one, else any move."""

    def predict(self, boards, elos):
        out = []
        for b in boards:
            probs = {m: 1.0 for m in b.legal_moves}
            for m in b.legal_moves:
                b.push(m)
                mate = b.is_checkmate()
                b.pop()
                if mate:
                    probs = {m: 1.0}
                    break
            out.append(probs)
        return out


class HalfJudge:
    def evaluate(self, boards, white_elo, black_elo):
        return [(0.25, 0.5, 0.25)] * len(boards)


def test_games_stop_at_move_limit():
    games = play_games(chess.Board(), UniformPolicy(), UniformPolicy(), 1500, 1500, 20, until_move=5, seed=1)
    assert len(games) == 20
    for g in games:
        assert len(g.moves) <= 10
        assert g.end == "move limit" or g.result is not None


def test_same_seed_same_games():
    a = play_games(chess.Board(), UniformPolicy(), UniformPolicy(), 1500, 1500, 10, 10, seed=7)
    b = play_games(chess.Board(), UniformPolicy(), UniformPolicy(), 1500, 1500, 10, 10, seed=7)
    c = play_games(chess.Board(), UniformPolicy(), UniformPolicy(), 1500, 1500, 10, 10, seed=8)
    assert [g.moves for g in a] == [g.moves for g in b]
    assert [g.moves for g in a] != [g.moves for g in c]


def test_checkmate_is_scored_exactly():
    board = chess.Board()
    for san in ["f3", "e5", "g4"]:  # Black to move has Qh4#
        board.push_san(san)
    games = play_games(board, UniformPolicy(), MateFirstPolicy(), 1500, 1500, 5, 30, seed=1)
    assert all(g.end == "checkmate" and g.result == (0.0, 0.0, 1.0) for g in games)


def test_score_uses_judge_only_for_unfinished_games():
    board = chess.Board()
    for san in ["f3", "e5", "g4"]:
        board.push_san(san)
    mates = play_games(board, UniformPolicy(), MateFirstPolicy(), 1500, 1500, 2, 30, seed=1)
    unfinished = play_games(chess.Board(), UniformPolicy(), UniformPolicy(), 1500, 1500, 2, 1, seed=1)
    wdls = score_games(mates + unfinished, HalfJudge(), 1500, 1500)
    assert wdls == [(0.0, 0.0, 1.0)] * 2 + [(0.25, 0.5, 0.25)] * 2


def test_summary_math():
    s = Summary.of([(1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (0.0, 1.0, 0.0)])
    assert s.white_score == 0.5 and s.win == 0.25 and s.draw == 0.5 and s.loss == 0.25
    assert s.margin > 0
    assert Summary.of([(0.5, 0.0, 0.5)] * 10).margin == 0


@pytest.mark.skipif(not shutil.which("stockfish"), reason="stockfish not installed")
def test_stockfish_judge():
    judge = StockfishJudge(depth=8, workers=2)
    try:
        queen_up = chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
        queen_down = chess.Board("3qk3/8/8/8/8/8/8/4K3 w - - 0 1")
        equal = chess.Board()
        up, down, eq = judge.evaluate([queen_up, queen_down, equal])
    finally:
        judge.close()
    assert up[0] > 0.95 and down[2] > 0.95
    assert eq[0] < 0.5 and eq[2] < 0.5  # start position is mostly a draw for Stockfish
