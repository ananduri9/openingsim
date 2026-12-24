"""Maia-3: a neural network that predicts the moves humans of a given rating play.

https://github.com/CSSLab/maia3 (AGPL-3.0). Maia-3 only documents a UCI engine,
so we call its model directly to score many boards in one batch.
"""

import os
import threading
import warnings

import chess
import numpy as np
import torch
from maia3.model_registry import ModelResolutionError, resolve_checkpoint_path
from maia3.uci import load_model, parse_args
from maia3.utils import get_all_possible_moves, mirror_move

from . import MoveProbs

WDL = tuple[float, float, float]  # win, draw, loss for the side to move
MAX_CACHE = 500_000


def best_device() -> str:
    if device := os.environ.get("OPENINGSIM_DEVICE"):  # e.g. "cpu", to avoid a misbehaving GPU
        return device
    if torch.backends.mps.is_available():
        return "mps"  # Apple GPU
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _checkpoint(spec) -> str:
    """Path to the model file: the downloaded copy if we have one, else download it (once)."""
    try:
        return resolve_checkpoint_path(spec, local_files_only=True)
    except ModelResolutionError:  # not downloaded yet
        return resolve_checkpoint_path(spec)


class Maia3Policy:
    def __init__(self, model: str = "5m", device: str | None = None, batch_size: int = 1024):
        self.device = device or best_device()
        self.cfg = parse_args(["--model", model, "--device", self.device, "--no-use-amp"])
        self.cfg.checkpoint_path = _checkpoint(self.cfg.model_spec)
        self.model = load_model(self.cfg)
        assert not self.cfg.include_time_info, "encode_board assumes models without clock inputs"
        self.batch_size = batch_size
        self.move_index = {m: i for i, m in enumerate(get_all_possible_moves())}
        # Same position + same ratings always gives the same answer, so remember answers.
        # Early in simulations most games share positions, so this saves a lot of work.
        self.cache: dict[tuple, tuple[MoveProbs, WDL]] = {}
        self.max_cache = MAX_CACHE
        self._lock = threading.Lock()  # the app shares one policy between browser sessions

    def predict(self, boards: list[chess.Board], elos: list[tuple[int, int]]) -> list[MoveProbs]:
        return [probs for probs, _ in self.evaluate(boards, elos)]

    def evaluate(self, boards: list[chess.Board], elos: list[tuple[int, int]]) -> list[tuple[MoveProbs, WDL]]:
        """Move probabilities plus Maia's win/draw/loss estimate, for the side to move."""
        with self._lock:
            return self._evaluate(boards, elos)

    def _evaluate(self, boards: list[chess.Board], elos: list[tuple[int, int]]) -> list[tuple[MoveProbs, WDL]]:
        keys = [(b.epd(), e[0], e[1]) for b, e in zip(boards, elos)]
        todo = {k: (b, e) for k, b, e in zip(keys, boards, elos) if k not in self.cache}
        if len(self.cache) + len(todo) > self.max_cache:  # full: start over (and redo this whole batch)
            self.cache.clear()
            todo = dict(zip(keys, zip(boards, elos)))

        items = list(todo.items())
        for start in range(0, len(items), self.batch_size):
            chunk = items[start : start + self.batch_size]
            results = self._run_model([b for _, (b, _) in chunk], [e for _, (_, e) in chunk])
            for (key, _), result in zip(chunk, results):
                self.cache[key] = result
        return [self.cache[k] for k in keys]

    @torch.no_grad()
    def _run_model(self, boards: list[chess.Board], elos: list[tuple[int, int]]) -> list[tuple[MoveProbs, WDL]]:
        tokens = np.stack([encode_board(b, self.cfg.history) for b in boards])
        legal = [list(b.legal_moves) for b in boards]
        indices = [[self.move_index[_maia_uci(b, m)] for m in moves] for b, moves in zip(boards, legal)]
        masks = np.zeros((len(boards), len(self.move_index)), dtype=bool)
        for row, idx in enumerate(indices):
            masks[row, idx] = True

        try:
            probs, values = self._forward(tokens, elos, masks)
        except RuntimeError as error:  # includes torch.AcceleratorError
            if not self.device.startswith("cuda"):
                raise
            self._switch_to_cpu(error)
            probs, values = self._forward(tokens, elos, masks)

        results = []
        for row, (moves, idx, (loss, draw, win)) in enumerate(zip(legal, indices, values)):
            move_probs = dict(zip(moves, probs[row, idx].tolist()))
            results.append((move_probs, (win, draw, loss)))
        return results

    def _forward(self, tokens: np.ndarray, elos: list[tuple[int, int]], masks: np.ndarray):
        """Run the network: move probabilities and [loss, draw, win] for each board."""
        move_logits, value_logits, _ = self.model(
            torch.from_numpy(tokens).to(self.device),
            torch.tensor([e[0] for e in elos], dtype=torch.long, device=self.device),
            torch.tensor([e[1] for e in elos], dtype=torch.long, device=self.device),
        )
        masks_t = torch.from_numpy(masks).to(self.device)
        probs = torch.softmax(move_logits.float().masked_fill(~masks_t, float("-inf")), dim=-1).cpu().numpy()
        values = torch.softmax(value_logits.float(), dim=-1).cpu().tolist()
        return probs, values

    def _switch_to_cpu(self, error: RuntimeError) -> None:
        """After a CUDA crash the GPU is unusable until the program restarts, so carry on
        without it. Reload the model from disk: its GPU copy can't be read any more."""
        warnings.warn(
            f"The GPU failed, so Maia now runs on the CPU (slower). Restart to try the GPU again, "
            f"or set OPENINGSIM_DEVICE=cpu to always skip it. GPU error: {error}",
            RuntimeWarning,
            stacklevel=2,
        )
        self.device = self.cfg.device = "cpu"
        self.model = load_model(self.cfg)


def _maia_uci(board: chess.Board, move: chess.Move) -> str:
    """Maia sees every position from the mover's side, so Black's moves are mirrored."""
    return move.uci() if board.turn == chess.WHITE else mirror_move(move.uci())


def encode_board(board: chess.Board, history: int = 8) -> np.ndarray:
    """Model input for one board: a fast version of maia3's tokenize_board + get_historical_tokens.

    Each square gets 12 one-hot piece channels (mover's pieces first, board flipped when
    Black is to move), repeated `history` times (we don't use past positions), plus one
    clock channel that is always 0. tests/test_maia3.py checks this matches maia3 exactly.
    """
    planes = np.zeros((64, 12), dtype=np.float32)
    flip = board.turn == chess.BLACK
    for color in chess.COLORS:
        offset = 0 if color == board.turn else 6
        for piece_type in chess.PIECE_TYPES:
            squares = list(chess.scan_forward(board.pieces_mask(piece_type, color)))
            if flip:
                squares = [s ^ 56 for s in squares]  # mirror ranks
            planes[squares, offset + piece_type - 1] = 1.0
    return np.concatenate([np.tile(planes, (1, history)), np.zeros((64, 1), np.float32)], axis=1)
