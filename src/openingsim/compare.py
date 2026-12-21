"""Compare candidate moves in a position, and turn that into recommendations.

compare_moves: for each candidate, make the move, simulate games, and score them.
The baseline is your usual mix (e.g. 73% x your e4 score + 27% x your Nc3 score),
so "gain" means: how much better you'd do by always playing this move instead.
"""

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import chess

from .judge import Judge
from .players import Side
from .policy import MovePolicy
from .simulate import Summary, play_games, score_games

SAMPLE_GAMES = 5


@dataclass
class Candidate:
    move: chess.Move
    san: str
    share: float  # how often you play it here, 0..1
    result: Summary  # from your point of view
    gain: float | None = None  # vs your usual moves (None if you've never been here)
    gain_margin: float | None = None
    samples: list[dict] = field(default_factory=list)  # a few simulated games, for viewing

    @property
    def clear_gain(self) -> bool:
        """True if the gain is bigger than its margin of error."""
        return self.gain is not None and self.gain - self.gain_margin > 0


@dataclass
class Comparison:
    board: chess.Board
    candidates: list[Candidate]  # best first
    baseline: float | None  # your expected score with your usual moves
    baseline_margin: float | None

    def to_dict(self) -> dict:
        """Plain data (JSON-friendly), used to save runs and by the UI."""
        return {
            "fen": self.board.fen(),
            "baseline": self.baseline,
            "baseline_margin": self.baseline_margin,
            "candidates": [
                {"uci": c.move.uci(), "san": c.san, "share": c.share, **asdict(c.result),
                 "gain": c.gain, "gain_margin": c.gain_margin, "clear_gain": c.clear_gain,
                 "samples": c.samples}
                for c in self.candidates
            ],
        }


def candidate_moves(board: chess.Board, you: Side, maia: MovePolicy, opp_rating: int,
                    top: int = 3) -> list[tuple[chess.Move, float]]:
    """Moves you've played here, plus Maia's top `top` at your rating. Returns (move, your share)."""
    counts = you.habits.get(board.epd(), {})
    total = sum(counts.values())
    shares = {chess.Move.from_uci(uci): n / total for uci, n in counts.items()} if total else {}

    probs = maia.predict([board], [(you.rating, opp_rating)])[0]
    for move in sorted(probs, key=probs.get, reverse=True)[:top]:
        shares.setdefault(move, 0.0)
    return sorted(shares.items(), key=lambda kv: -kv[1])


def compare_moves(
    board: chess.Board, you: Side, opponent: Side, judge: Judge,
    candidates: list[tuple[chess.Move, float]],
    games: int = 1000, until_move: int = 30, seed: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> Comparison:
    white, black = (you, opponent) if you.color == chess.WHITE else (opponent, you)
    results = []
    for move, share in candidates:
        san = board.san(move)
        if progress:
            progress(san)
        start = board.copy()
        start.push(move)
        sims = play_games(start, white.policy, black.policy, white.rating, black.rating,
                          games, until_move, seed)
        wdls = score_games(sims, judge, white.rating, black.rating)
        samples = [
            {"moves": [m.uci() for m in g.moves], "end": g.end,
             "score": Summary.of([wdl], you.color).score}
            for g, wdl in list(zip(sims, wdls))[:SAMPLE_GAMES]
        ]
        results.append(Candidate(move, san, share, Summary.of(wdls, you.color), samples=samples))

    baseline = baseline_margin = None
    if any(c.share for c in results):
        baseline = sum(c.share * c.result.score for c in results)
        baseline_margin = math.sqrt(sum((c.share * c.result.margin) ** 2 for c in results))
        for c in results:
            c.gain = c.result.score - baseline
            c.gain_margin = math.sqrt(c.result.margin ** 2 + baseline_margin ** 2)

    results.sort(key=lambda c: -c.result.score)
    return Comparison(board, results, baseline, baseline_margin)


@dataclass
class Recommendation:
    line: str  # e.g. "1. d4 d5 2. c4 dxc4"
    reach: float  # share of your games that reach this position
    comparison: Comparison

    @property
    def best(self) -> Candidate:
        return self.comparison.candidates[0]

    @property
    def points_per_100(self) -> float:
        """Extra points per 100 games from switching to the best move here."""
        gain = self.best.gain or 0.0
        return 100 * self.reach * max(0.0, gain)


def save_comparison(db, comparison: Comparison, you: Side, opponent: Side, line: str,
                    settings: dict, moves: list[str] | None = None) -> int:
    """Save a comparison as a run, so the UI can show it again without re-simulating."""
    color = "White" if you.color == chess.WHITE else "Black"
    title = f"{you.name} ({color}) · {line} · vs {opponent.name}"
    params = {
        "line": line,
        "moves": moves,  # UCI moves from the start position, if known (lets the UI reopen the line)
        "you": _side_info(you),
        "opponent": _side_info(opponent),
        **settings,
    }
    return db.save_run("compare", title, params, comparison.to_dict())


def _side_info(side: Side) -> dict:
    return {"name": side.name, "color": "white" if side.color == chess.WHITE else "black",
            "rating": side.rating, "rating_note": side.rating_note, "style_note": side.style_note}
