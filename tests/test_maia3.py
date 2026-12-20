"""Checks our fast Maia-3 wrapper gives exactly what Maia-3's own code gives."""

import random
from collections import deque

import chess
import numpy as np
import pytest

maia3 = pytest.importorskip("maia3")
from maia3.dataset import get_historical_tokens, tokenize_board
from maia3.uci import Maia3UCIEngine

from openingsim.policy.maia3 import Maia3Policy, encode_board


def random_positions(n=30, seed=0):
    rng = random.Random(seed)
    boards = []
    for _ in range(n):
        b = chess.Board()
        for _ in range(rng.randint(0, 40)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if not b.is_game_over():
            boards.append(b)
    return boards


@pytest.fixture(scope="module")
def policy():
    return Maia3Policy("5m", device="cpu")


def test_encode_matches_maia3(policy):
    for b in random_positions():
        ours = encode_board(b, policy.cfg.history)
        ref = get_historical_tokens(deque([tokenize_board(b)]), policy.cfg, 0.0, 0.0, 0.0, 0.0).numpy()
        assert np.array_equal(ours, ref), b.fen()


def test_probabilities_match_maia3_engine(policy):
    engine = Maia3UCIEngine(policy.cfg)
    engine.model = policy.model
    for b in random_positions(10, seed=1):
        engine.board = b.copy()
        engine._reset_history()
        engine.self_elo, engine.oppo_elo = 1200, 1500
        _, top = engine.score_moves()
        ours = policy.predict([b], [(1200, 1500)])[0]
        for item in top:
            assert ours[item["move"]] == pytest.approx(item["policy"], abs=1e-4)


def test_probabilities_are_valid(policy):
    boards = random_positions(10, seed=2)
    for b, probs in zip(boards, policy.predict(boards, [(1500, 1500)] * len(boards))):
        assert set(probs) == set(b.legal_moves)
        assert sum(probs.values()) == pytest.approx(1.0, abs=1e-4)


def test_humans_open_e4_or_d4(policy):
    probs = policy.predict([chess.Board()], [(1000, 1000)])[0]
    top_two = sorted(probs, key=probs.get, reverse=True)[:2]
    assert {m.uci() for m in top_two} == {"e2e4", "d2d4"}
