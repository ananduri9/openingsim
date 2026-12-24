"""Well-known openings to suggest, whatever you've played before."""

from dataclasses import dataclass

import chess

from .openings import Opening, fit_to_position


@dataclass
class Popular:
    name: str
    moves: str  # your moves only
    vs: str = ""  # the opponent's first moves it's meant for ("" = any)
    only_then: bool = False  # don't suggest it until the opponent has played `vs`


WHITE = [
    Popular("London", "d4 Bf4 e3 Nf3 c3"),
    Popular("Queen's Gambit", "d4 c4 Nc3"),
    Popular("Italian", "e4 Nf3 Bc4", "e5"),
    Popular("Ruy Lopez", "e4 Nf3 Bb5", "e5 Nc6"),
    Popular("Scotch", "e4 Nf3 d4", "e5 Nc6"),
    Popular("Vienna", "e4 Nc3 f4", "e5"),
    Popular("King's Gambit", "e4 f4 Nf3", "e5"),
    Popular("Four Knights", "e4 Nf3 Nc3", "e5 Nc6"),
    Popular("Catalan", "d4 c4 g3 Bg2"),
    Popular("Colle", "d4 Nf3 e3 Bd3"),
    Popular("Jobava London", "d4 Nc3 Bf4"),
    Popular("English", "c4 Nc3 g3 Bg2"),
    Popular("King's Indian Attack", "Nf3 g3 Bg2 O-O d3"),
    Popular("Open Sicilian", "e4 Nf3 d4", "c5", True),
    Popular("Alapin", "e4 c3 d4", "c5", True),
    Popular("Closed Sicilian", "e4 Nc3 g3 Bg2", "c5", True),
    Popular("Advance Caro-Kann", "e4 d4 e5", "c6 d5", True),
    Popular("Two Knights Caro-Kann", "e4 Nc3 Nf3", "c6 d5", True),
    Popular("Advance French", "e4 d4 e5 c3", "e6 d5", True),
    Popular("Classical French", "e4 d4 Nc3", "e6 d5", True),
    Popular("Austrian Attack", "e4 d4 Nc3 f4", "d6", True),
]
BLACK = [
    Popular("Caro-Kann", "c6 d5", "e4"),
    Popular("Sicilian", "c5 d6 Nf6", "e4"),
    Popular("French", "e6 d5", "e4"),
    Popular("Classical (1...e5)", "e5 Nc6 Nf6", "e4"),
    Popular("Petrov", "e5 Nf6", "e4 Nf3"),
    Popular("Scandinavian", "d5", "e4"),
    Popular("Pirc", "d6 Nf6 g6 Bg7", "e4"),
    Popular("King's Indian", "Nf6 g6 Bg7 d6", "d4"),
    Popular("Queen's Gambit Declined", "d5 e6 Nf6 Be7", "d4"),
    Popular("Slav", "d5 c6 Nf6", "d4"),
    Popular("Nimzo-Indian", "Nf6 e6 Bb4", "d4 c4 Nc3"),
    Popular("Queen's Indian", "Nf6 e6 b6 Bb7", "d4"),
    Popular("Grünfeld", "Nf6 g6 d5", "d4 c4"),
    Popular("Dutch", "f5 Nf6 e6", "d4"),
    Popular("Benoni", "Nf6 c5 e6", "d4 c4"),
    Popular("Modern", "g6 Bg7 d6"),
]


def popular_openings(start: chess.Board, side: chess.Color) -> list[Opening]:
    """The popular openings that still make sense from `start`, with only the moves left to play."""
    board, played = start.root(), {chess.WHITE: [], chess.BLACK: []}
    for move in start.move_stack:
        played[board.turn].append(board.san(move))
        board.push(move)
    yours, theirs = played[side], played[not side]

    found = []
    for p in WHITE if side == chess.WHITE else BLACK:
        moves, vs = p.moves.split(), p.vs.split()
        if moves[: len(yours)] != yours or len(moves) == len(yours):
            continue  # you've gone another way, or already finished it
        shared = min(len(vs), len(theirs))
        if vs[:shared] != theirs[:shared] or (p.only_then and len(theirs) < len(vs)):
            continue
        try:
            found.append(fit_to_position(Opening(p.name, moves[len(yours):]), start, side))
        except ValueError:  # a move isn't possible here
            continue
    return found
