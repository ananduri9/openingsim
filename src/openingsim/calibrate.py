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
from .players import Side
from .policy import MovePolicy
from .policy.habits import HabitPolicy, habits_from_tree
from .simulate import Summary, play_games, score_games
from .tree import Node, build_tree, line_text


def player_moves(games: list[Game], usernames: list[str], max_ply: int | None = None,
                 limit: int = 3000) -> list[tuple[chess.Board, chess.Move]]:
    """(position, move the player chose) for the player's moves, most recent games first."""
    out = []
    for game in reversed(games):
        color = next((c for u in usernames if (c := game.color_of(u))), None)
        side = chess.WHITE if color == "white" else chess.BLACK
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


def evaluate_policy(policy: MovePolicy, positions, elo: int, opp_elo: int | None = None) -> Fit:
    boards = [b for b, _ in positions]
    probs = policy.predict(boards, [(elo, opp_elo or elo)] * len(boards))
    top1 = sum(max(p, key=p.get) == m for p, (_, m) in zip(probs, positions)) / len(positions)
    ll = sum(math.log(max(p.get(m, 0.0), 1e-6)) for p, (_, m) in zip(probs, positions)) / len(positions)
    return Fit(elo, top1, ll)


def fit_rating(games: list[Game], usernames: list[str], maia: MovePolicy,
               ratings=range(400, 2401, 100)) -> list[Fit]:
    """How well Maia predicts the player's moves at each rating."""
    positions = player_moves(games, usernames)
    return [evaluate_policy(maia, positions, r) for r in ratings]


@dataclass
class Accuracy:
    positions: int
    maia: Fit
    habits: Fit


def prediction_accuracy(games: list[Game], usernames: list[str], maia: MovePolicy, rating: int,
                        max_ply: int = 24, train_share: float = 0.8) -> Accuracy | None:
    """Learn habits from the older games, test on the newest ones (opening moves only)."""
    split = int(len(games) * train_share)
    train, test = games[:split], games[split:]
    habits = {}
    for color in ("white", "black"):
        played = [g for g in train if any(g.color_of(u) == color for u in usernames)]
        side = chess.WHITE if color == "white" else chess.BLACK
        habits |= habits_from_tree(build_tree(played, color, max_ply), side)

    positions = player_moves(test, usernames, max_ply=max_ply)
    if not positions:
        return None
    return Accuracy(
        len(positions),
        evaluate_policy(maia, positions, rating),
        evaluate_policy(HabitPolicy(habits, maia), positions, rating),
    )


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
    white, black = (you, opponent) if you.color == chess.WHITE else (opponent, you)
    rows = []
    for node, line in frequent_positions(root, min_games, limit=positions):
        text = line_text(line)
        if progress:
            progress(text)
        board = chess.Board(node.fen)
        sims = play_games(board, white.policy, black.policy, white.rating, black.rating,
                          games, until_move, seed)
        summary = Summary.of(score_games(sims, judge, white.rating, black.rating), you.color)
        rows.append(BacktestRow(text, node.games, node.score, _real_margin(node), summary))
    return rows


def _real_margin(node: Node) -> float:
    n, s = node.games, node.score
    variance = (node.wins * (1 - s) ** 2 + node.draws * (0.5 - s) ** 2 + node.losses * s ** 2) / max(1, n - 1)
    return 1.96 * math.sqrt(variance / n)
