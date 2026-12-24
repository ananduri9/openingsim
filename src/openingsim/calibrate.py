"""How much to trust the simulator, checked against a player's real games.

  fit_rating          - the rating at which Maia best predicts the player's moves
  prediction_accuracy - does adding their habits predict their opening moves better than Maia alone?
  backtest            - in lines they play often: simulated score vs their real score
"""

import math
from dataclasses import dataclass

import chess

from .judge import Judge
from .models import Game
from .players import Side, play_matchup
from .policy import MovePolicy
from .policy.habits import HabitPolicy, habits_from_tree
from .simulate import Summary
from .tree import Node, build_tree, line_text


def player_moves(games: list[Game], usernames: list[str], max_ply: int | None = None,
                 limit: int = 3000) -> list[tuple[chess.Board, chess.Move]]:
    """(position, move the player chose) for the player's moves, most recent games first."""
    out = []
    for game in reversed(games):
        side = chess.WHITE if game.color_of(*usernames) == "white" else chess.BLACK
        board = chess.Board()
        for ply, uci in enumerate(game.moves.split()):
            if max_ply is not None and ply >= max_ply:
                break
            move = chess.Move.from_uci(uci)
            if board.turn == side:
                out.append((board.copy(stack=False), move))
                if len(out) >= limit:
                    return out
            board.push(move)
    return out


@dataclass
class Fit:
    rating: int
    top1: float  # how often the player's move was the policy's most likely move
    log_likelihood: float  # average log-probability of the player's move (higher = better)
    top3: float  # how often the player's move was among the policy's 3 most likely
    positions: int

    @property
    def margin(self) -> float:
        """95% margin of error on `top1`."""
        return 1.96 * math.sqrt(self.top1 * (1 - self.top1) / self.positions)


def evaluate_policy(policy: MovePolicy, positions, elo: int, opp_elo: int | None = None) -> Fit:
    boards = [b for b, _ in positions]
    probs = policy.predict(boards, [(elo, opp_elo or elo)] * len(boards))
    ranked = [sorted(p, key=p.get, reverse=True) for p in probs]
    top1 = sum(r[0] == m for r, (_, m) in zip(ranked, positions)) / len(positions)
    top3 = sum(m in r[:3] for r, (_, m) in zip(ranked, positions)) / len(positions)
    ll = sum(math.log(max(p.get(m, 0.0), 1e-6)) for p, (_, m) in zip(probs, positions)) / len(positions)
    return Fit(elo, top1, ll, top3, len(positions))


def fit_rating(games: list[Game], usernames: list[str], maia: MovePolicy,
               ratings=range(400, 2401, 100)) -> list[Fit]:
    """How well Maia predicts the player's moves at each rating."""
    positions = player_moves(games, usernames)
    return [evaluate_policy(maia, positions, r) for r in ratings]


MOVE_RANGES = ((1, 4), (5, 8), (9, 12))
FEW_POSITIONS = 200  # with fewer test moves than this, accuracy is only a rough guide


@dataclass
class Accuracy:
    positions: int
    maia: Fit
    habits: Fit
    by_move: list[tuple[str, Fit, Fit]]  # ("Moves 1-4", Maia alone, habits + Maia)
    train_games: int
    test_games: int


def prediction_accuracy(games: list[Game], usernames: list[str], maia: MovePolicy, rating: int,
                        max_ply: int = 24, train_share: float = 0.8) -> Accuracy | None:
    """Learn habits from the older games, test on the newest ones (opening moves only)."""
    split = int(len(games) * train_share)
    train, test = games[:split], games[split:]
    habits = {}
    for color in ("white", "black"):
        played = [g for g in train if g.color_of(*usernames) == color]
        side = chess.WHITE if color == "white" else chess.BLACK
        habits |= habits_from_tree(build_tree(played, color, max_ply), side)

    positions = player_moves(test, usernames, max_ply=max_ply)
    if not positions:
        return None

    personal = HabitPolicy(habits, maia)

    def both(tested) -> tuple[Fit, Fit]:
        return evaluate_policy(maia, tested, rating), evaluate_policy(personal, tested, rating)

    by_move = []
    for first, last in MOVE_RANGES:
        part = [(b, m) for b, m in positions if first <= b.fullmove_number <= last]
        if part:
            by_move.append((f"Moves {first}-{last}", *both(part)))
    return Accuracy(len(positions), *both(positions), by_move, len(train), len(test))


@dataclass
class BacktestRow:
    line: str
    games: int
    real: float  # your real score in these games
    real_margin: float
    sim: Summary

    @property
    def agrees(self) -> bool:
        """Is the gap within the combined margin of error?"""
        return abs(self.sim.score - self.real) <= math.hypot(self.real_margin, self.sim.margin)


def frequent_positions(root: Node, min_games: int, max_ply: int = 16, limit: int = 8):
    """Most-played positions, skipping ones that are almost the same games as their parent."""
    found = []

    def walk(node: Node, line: list[Node]) -> None:
        for child in node.children.values():
            if child.games < min_games or child.ply > max_ply:
                continue
            if child.games < 0.9 * node.games or node.ply == 0:
                found.append((child, line + [child]))
            walk(child, line + [child])

    walk(root, [])
    found.sort(key=lambda x: -x[0].games)
    return found[:limit]


def backtest(root: Node, you: Side, opponent: Side, judge: Judge, min_games: int = 15,
             positions: int = 8, games: int = 500, until_move: int = 30, seed: int | None = None,
             progress=None) -> list[BacktestRow]:
    rows = []
    for node, line in frequent_positions(root, min_games, limit=positions):
        text = line_text(line)
        if progress:
            progress(text)
        _, wdls = play_matchup(chess.Board(node.fen), you, opponent, judge, games, until_move, seed)
        summary = Summary.of(wdls, you.color)
        rows.append(BacktestRow(text, node.games, node.score, node.margin, summary))
    return rows
