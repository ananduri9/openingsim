"""Opening tree: every move sequence a player has played, with their results.

Later phases reuse this: `Node.children` gives the real move frequencies a
player (or opponent) uses in each position.
"""

import math
from dataclasses import dataclass, field

import chess

from .models import Game

DEFAULT_MAX_PLY = 24  # 12 full moves


@dataclass
class Node:
    ply: int  # number of half-moves played to reach this position
    fen: str
    san: str | None = None  # the move that led here (None for the start position)
    uci: str | None = None
    wins: int = 0
    draws: int = 0
    losses: int = 0
    children: dict[str, "Node"] = field(default_factory=dict)  # keyed by UCI move

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score(self) -> float:
        """Average score from the player's point of view (1 = always wins)."""
        return (self.wins + 0.5 * self.draws) / self.games if self.games else 0.0

    @property
    def margin(self) -> float:
        """95% margin of error on `score` (real results from few games are noisy)."""
        n, s = self.games, self.score
        if n < 2:
            return 1.0
        variance = (self.wins * (1 - s) ** 2 + self.draws * (0.5 - s) ** 2 + self.losses * s ** 2) / (n - 1)
        return 1.96 * math.sqrt(variance / n)

    @property
    def white_to_move(self) -> bool:
        return self.ply % 2 == 0

    @property
    def label(self) -> str:
        """Move in book notation, e.g. '1. e4' or '1... c5'."""
        number = (self.ply - 1) // 2 + 1
        return f"{number}. {self.san}" if self.ply % 2 == 1 else f"{number}... {self.san}"

    def sorted_children(self) -> list["Node"]:
        return sorted(self.children.values(), key=lambda n: n.games, reverse=True)

    def find(self, san_moves: list[str]) -> "Node | None":
        """Follow a line of SAN moves from this node, e.g. ['e4', 'c5']."""
        node = self
        for san in san_moves:
            node = next((c for c in node.children.values() if c.san == san), None)
            if node is None:
                return None
        return node

    def to_dict(self) -> dict:
        return {
            "san": self.san,
            "uci": self.uci,
            "fen": self.fen,
            "games": self.games,
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "score": round(self.score, 4),
            "children": [c.to_dict() for c in self.sorted_children()],
        }


def build_tree(games: list[Game], color: str, max_ply: int = DEFAULT_MAX_PLY) -> Node:
    """Build the tree of `games`, all played by the player as `color`."""
    root = Node(ply=0, fen=chess.STARTING_FEN)
    for game in games:
        score = game.score_for(color)
        board = chess.Board()
        node = root
        _record(node, score)
        for uci in game.moves.split()[:max_ply]:
            child = node.children.get(uci)
            if child is None:
                move = chess.Move.from_uci(uci)
                san = board.san(move)
                board.push(move)
                child = Node(ply=node.ply + 1, fen=board.fen(), san=san, uci=uci)
                node.children[uci] = child
            else:
                board.push_uci(uci)
            node = child
            _record(node, score)
    return root


def _record(node: Node, score: float) -> None:
    if score == 1.0:
        node.wins += 1
    elif score == 0.5:
        node.draws += 1
    else:
        node.losses += 1


@dataclass
class KeyPosition:
    node: Node
    line: list[Node]  # moves from the start position to here
    reasons: list[str]

    @property
    def line_text(self) -> str:
        return line_text(self.line)


def line_text(line: list[Node]) -> str:
    """Standard notation for a path of nodes, e.g. '1. e4 e5 2. Nf3'."""
    parts = [n.label if (n.ply % 2 == 1 or i == 0) else n.san for i, n in enumerate(line)]
    return " ".join(parts) or "(start position)"


def key_positions(
    root: Node,
    color: str,
    min_games: int = 10,
    weak_margin: float = 0.05,
    split_share: float = 0.2,
) -> list[KeyPosition]:
    """Positions worth simulating from, most frequent first.

    A position is "key" when it has at least `min_games` games and:
      - it's your move and you score `weak_margin` below your average, or
      - it's your move and you play 2+ different moves (each >= `split_share`), or
      - it's their move and opponents reply in 2+ different ways (each >= `split_share`).
    """
    baseline = root.score
    found: list[KeyPosition] = []

    def walk(node: Node, line: list[Node]) -> None:
        if node.games < min_games:
            return  # children have even fewer games
        your_move = node.white_to_move == (color == "white")
        reasons = []

        if your_move and node.ply > 0 and node.score < baseline - weak_margin:
            reasons.append(f"you score {node.score:.0%} here vs {baseline:.0%} on average")

        common = [c for c in node.sorted_children() if c.games / node.games >= split_share]
        if len(common) >= 2:
            who = "you play" if your_move else "opponents play"
            split = ", ".join(f"{c.san} {c.games / node.games:.0%}" for c in common)
            reasons.append(f"{who}: {split}")

        if reasons:
            found.append(KeyPosition(node, line, reasons))
        for child in node.sorted_children():
            walk(child, line + [child])

    walk(root, [])
    return sorted(found, key=lambda k: k.node.games, reverse=True)
