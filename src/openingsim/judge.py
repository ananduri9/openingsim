"""Judges score unfinished games: "from this position, how likely is White to win?"

To add one, write a class with this `evaluate` method.
"""

import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Protocol

import chess
import chess.engine

WDL = tuple[float, float, float]  # White's win, draw, loss probabilities


JUDGES = ("stockfish", "maia")


class Judge(Protocol):
    def evaluate(self, boards: list[chess.Board], white_elo: int, black_elo: int) -> list[WDL]: ...

    def close(self) -> None: ...


@contextmanager
def open_judge(name: str, maia, depth: int = 12) -> Iterator[Judge]:
    """`with open_judge("stockfish", maia) as judge: ...` (engines are closed afterwards)."""
    if name not in JUDGES:
        raise ValueError(f"judge must be one of: {', '.join(JUDGES)}")
    judge = StockfishJudge(depth) if name == "stockfish" else MaiaJudge(maia)
    try:
        yield judge
    finally:
        judge.close()


class EngineMissing(Exception):
    """Stockfish couldn't be started. The message is meant for the user."""


class StockfishJudge:
    """Stockfish at a fixed depth, several engines in parallel (one per CPU core)."""

    def __init__(self, depth: int = 12, workers: int | None = None, path: str = "stockfish"):
        self.depth = depth
        self.engines = []
        for _ in range(workers or max(1, (os.cpu_count() or 2) - 2)):
            try:
                engine = chess.engine.SimpleEngine.popen_uci(path)
            except FileNotFoundError:
                raise EngineMissing("Stockfish isn't installed, or isn't on your PATH. "
                                    "See Setup in the README.") from None
            engine.configure({"Threads": 1, "Hash": 16, "UCI_ShowWDL": True})
            self.engines.append(engine)

    def evaluate(self, boards: list[chess.Board], white_elo: int = 0, black_elo: int = 0) -> list[WDL]:
        return self._in_parallel(self._evaluate_slice, boards)

    def compare_to_best(self, items: list[tuple[chess.Board, chess.Move]]) -> list[tuple[chess.Move, float]]:
        """For each (position, move): the best move, and how much win chance the given move loses (0..1)."""
        return self._in_parallel(self._compare_slice, items)

    def _in_parallel(self, work, items: list) -> list:
        """Give each engine an equal slice of the items; results come back in the original order."""
        n = len(self.engines)
        slices = [items[i::n] for i in range(n)]
        with ThreadPoolExecutor(n) as pool:
            parts = list(pool.map(work, self.engines, slices))
        results = [None] * len(items)
        for i, part in enumerate(parts):
            results[i::n] = part
        return results

    def _evaluate_slice(self, engine: chess.engine.SimpleEngine, boards: list[chess.Board]) -> list[WDL]:
        out = []
        for board in boards:
            info = engine.analyse(board, chess.engine.Limit(depth=self.depth))
            wdl = info.get("wdl") or info["score"].wdl(ply=board.ply())  # Stockfish's own WDL model
            w = wdl.white()
            out.append((w.wins / 1000, w.draws / 1000, w.losses / 1000))
        return out

    def _compare_slice(self, engine: chess.engine.SimpleEngine, items) -> list[tuple[chess.Move, float]]:
        limit = chess.engine.Limit(depth=self.depth)
        out = []
        for board, move in items:
            top = engine.analyse(board, limit)
            best = top["pv"][0]
            cost = 0.0
            if best != move:
                yours = engine.analyse(board, limit, root_moves=[move])
                cost = max(0.0, _win_chance(top, board) - _win_chance(yours, board))
            out.append((best, cost))
        return out

    def close(self) -> None:
        for engine in self.engines:
            engine.quit()


def _win_chance(info, board: chess.Board) -> float:
    """Win chance for the side to move, on Lichess's scale. It's based on human games;
    Stockfish's own win/draw/loss numbers assume near-perfect play from here on."""
    return info["score"].pov(board.turn).wdl(model="lichess").expectation()


class MaiaJudge:
    """Maia's own estimate of the result, for humans at these ratings."""

    def __init__(self, policy):  # a Maia3Policy
        self.policy = policy

    def evaluate(self, boards: list[chess.Board], white_elo: int, black_elo: int) -> list[WDL]:
        elos = [(white_elo, black_elo) if b.turn == chess.WHITE else (black_elo, white_elo) for b in boards]
        results = []
        for board, (_, (win, draw, loss)) in zip(boards, self.policy.evaluate(boards, elos)):
            # Maia answers for the side to move; flip to White's point of view.
            results.append((win, draw, loss) if board.turn == chess.WHITE else (loss, draw, win))
        return results

    def close(self) -> None:
        pass
