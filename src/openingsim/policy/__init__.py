"""Move policies decide which moves get played in a simulation.

A policy answers one question: "in these positions, how likely is each legal move?"
To add a new one (e.g. a player's real move habits), write a class with this
`predict` method; the simulator doesn't care how it works inside.
"""

from typing import Protocol

import chess

MoveProbs = dict[chess.Move, float]


class MovePolicy(Protocol):
    def predict(self, boards: list[chess.Board], elos: list[tuple[int, int]]) -> list[MoveProbs]:
        """Move probabilities for each board.

        elos[i] is (rating of the side to move, rating of their opponent) for boards[i].
        """
        ...
