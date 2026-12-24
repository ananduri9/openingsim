"""Phase 3: habits, comparisons and calibration, with fake policies (no model needed)."""

import chess
import pytest

from openingsim.calibrate import evaluate_policy, player_moves, prediction_accuracy
from openingsim.compare import candidate_moves, compare_moves
from openingsim.models import Game
from openingsim.players import Side
from openingsim.policy.habits import HabitPolicy, habits_from_tree
from openingsim.tree import build_tree


class UniformPolicy:
    def predict(self, boards, elos):
        out = []
        for b in boards:
            moves = list(b.legal_moves)
            out.append({m: 1 / len(moves) for m in moves})
        return out


class FixedJudge:
    def evaluate(self, boards, white_elo, black_elo):
        return [(0.25, 0.5, 0.25)] * len(boards)

    def close(self):
        pass


def game(moves, result="1-0", white="me", black="them", t=0):
    return Game("lichess", f"{moves}{t}", white, black, 1500, 1500, result, "rapid", "600+0", True, t, moves)


# ---- habits -------------------------------------------------------------------

def test_habits_count_moves_per_position():
    games = [game("e2e4 e7e5"), game("e2e4 c7c5"), game("d2d4 d7d5")]
    root = build_tree(games, "white")
    mine = habits_from_tree(root, chess.WHITE)
    start = chess.Board().epd()
    assert mine[start] == {"e2e4": 2, "d2d4": 1}
    theirs = habits_from_tree(root, chess.BLACK)
    after_e4 = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").epd()
    assert theirs[after_e4] == {"e7e5": 1, "c7c5": 1}


def test_habits_merge_transpositions():
    # 1.Nf3 Nf6 2.d4 and 1.d4 Nf6 2.Nf3 reach the same position
    games = [game("g1f3 g8f6 d2d4 d7d5"), game("d2d4 g8f6 g1f3 e7e6")]
    habits = habits_from_tree(build_tree(games, "white"), chess.BLACK)
    board = chess.Board()
    for san in ["Nf3", "Nf6", "d4"]:
        board.push_san(san)
    assert habits[board.epd()] == {"d7d5": 1, "e7e6": 1}


def test_vote_blend():
    board = chess.Board()
    habits = {board.epd(): {"e2e4": 15}}  # 15 real votes for e4, the base policy gets 5
    probs = HabitPolicy(habits, UniformPolicy(), base_votes=5).predict([board], [(1500, 1500)])[0]
    uniform = 1 / 20
    assert probs[chess.Move.from_uci("e2e4")] == pytest.approx((15 + 5 * uniform) / 20)
    assert probs[chess.Move.from_uci("d2d4")] == pytest.approx(5 * uniform / 20)
    assert sum(probs.values()) == pytest.approx(1.0)


def test_unknown_position_uses_base_policy():
    board = chess.Board()
    board.push_san("a3")
    probs = HabitPolicy({}, UniformPolicy()).predict([board], [(1500, 1500)])[0]
    assert set(probs.values()) == {1 / 20}


# ---- compare ------------------------------------------------------------------

def fools_mate_setup():
    """Black to move after 1.f3 e5 2.g4, where Qh4 is checkmate. 'You' usually play d6."""
    board = chess.Board()
    for san in ["f3", "e5", "g4"]:
        board.push_san(san)
    habits = {board.epd(): {"d7d6": 3}}
    you = Side("me", chess.BLACK, HabitPolicy(habits, UniformPolicy()), 1500, "", "", habits)
    opp = Side("them", chess.WHITE, UniformPolicy(), 1500, "", "", {})
    return board, you, opp


def test_candidates_include_your_moves_plus_top_maia():
    board, you, _ = fools_mate_setup()
    moves = candidate_moves(board, you, UniformPolicy(), 1500, top=2)
    assert moves[0] == (chess.Move.from_uci("d7d6"), 1.0)
    assert len(moves) == 3  # d6 + two more


def test_winning_move_ranks_first_with_clear_gain():
    board, you, opp = fools_mate_setup()
    mate = chess.Move.from_uci("d8h4")
    cands = [(chess.Move.from_uci("d7d6"), 1.0), (mate, 0.0)]
    result = compare_moves(board, you, opp, FixedJudge(), cands, games=50, until_move=6, seed=1)
    best = result.candidates[0]
    assert best.move == mate and best.result.score == 1.0  # every game ends in checkmate
    assert best.clear_gain
    assert result.baseline == pytest.approx(result.candidates[1].result.score)  # you always play d6


# ---- calibrate ----------------------------------------------------------------

def test_player_moves_only_takes_the_players_moves():
    moves = player_moves([game("e2e4 e7e5 g1f3", white="them", black="me")], ["me"])
    assert [m.uci() for _, m in moves] == ["e7e5"]


def test_habits_predict_better_than_base():
    # "me" always plays the same opening; habits should predict it, uniform can't.
    games = [game("e2e4 e7e5 g1f3 b8c6", white="me", t=t) for t in range(10)]
    acc = prediction_accuracy(games, ["me"], UniformPolicy(), rating=1500)
    assert acc.habits.top1 == 1.0
    assert acc.maia.top1 < 0.5


def test_evaluate_policy_log_likelihood():
    board = chess.Board()
    fit = evaluate_policy(UniformPolicy(), [(board, chess.Move.from_uci("e2e4"))], 1500)
    assert fit.log_likelihood == pytest.approx(-2.9957, abs=1e-3)  # log(1/20)


def test_accuracy_top3_and_breakdown():
    games = [game("e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8c5 e1g1 e8g8", t=t) for t in range(10)]
    acc = prediction_accuracy(games, ["me"], UniformPolicy(), rating=1500)
    assert (acc.train_games, acc.test_games, acc.positions) == (8, 2, 10)
    assert acc.habits.top3 == 1.0 and acc.habits.margin == 0.0
    assert [(label, habits.positions) for label, _, habits in acc.by_move] == [("Moves 1-4", 8), ("Moves 5-8", 2)]
