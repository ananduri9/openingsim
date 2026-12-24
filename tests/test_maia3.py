"""Checks our fast Maia-3 wrapper gives exactly what Maia-3's own code gives."""

import random
from collections import deque

import chess
import numpy as np
import pytest
import torch

maia3 = pytest.importorskip("maia3")
from maia3.dataset import get_historical_tokens, tokenize_board
from maia3.uci import Maia3UCIEngine

from openingsim.policy.maia3 import Maia3Policy, best_device, encode_board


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



def test_full_cache_starts_over_without_losing_answers(policy):
    seen, new = random_positions(15, seed=3), random_positions(15, seed=4)
    batch = seen[:10] + new  # part already remembered, part not
    elos = [(1500, 1500)] * len(batch)
    expected = policy.predict(batch, elos)
    policy.cache.clear()
    policy.max_cache = 25
    try:
        policy.predict(seen, [(1500, 1500)] * len(seen))  # remember 15 positions
        assert policy.predict(batch, elos) == expected  # 15 + 15 new > 25: used to crash (KeyError)
    finally:
        policy.max_cache = 500_000


def test_gpu_crash_falls_back_to_cpu(policy):
    boards = random_positions(10, seed=5)
    elos = [(1500, 1500)] * len(boards)
    crashed = Maia3Policy("5m", device="cpu")
    crashed.device = "cuda"  # pretend, so this runs without an NVIDIA GPU

    def broken_forward(*args):
        raise getattr(torch, "AcceleratorError", RuntimeError)("CUDA error: an illegal memory access")

    crashed._forward = lambda *a: broken_forward() if crashed.device == "cuda" else Maia3Policy._forward(crashed, *a)
    with pytest.warns(RuntimeWarning, match="GPU failed"):
        results = crashed.predict(boards, elos)
    assert crashed.device == "cpu"
    assert results == policy.predict(boards, elos)


def test_errors_on_cpu_are_not_hidden():
    broken = Maia3Policy("5m", device="cpu")

    def fail(*args):
        raise RuntimeError("a real bug")

    broken.model = fail
    with pytest.raises(RuntimeError, match="a real bug"):
        broken.predict([chess.Board()], [(1500, 1500)])


def test_device_can_be_overridden(monkeypatch):
    monkeypatch.setenv("OPENINGSIM_DEVICE", "cpu")
    assert best_device() == "cpu"
