import chess
import pytest

from openingsim.models import Game
from openingsim.openings import (
    Opening,
    OpeningPolicy,
    check_opening,
    compare_openings,
    fit_to_position,
    from_history,
)
from openingsim.players import Side
from openingsim.popular import BLACK, WHITE, popular_openings
from openingsim.simulate import play_games


class UniformPolicy:
    def predict(self, boards, elos):
        return [{m: 1.0 / b.legal_moves.count() for m in b.legal_moves} for b in boards]


class HalfJudge:
    def evaluate(self, boards, white_elo, black_elo):
        return [(0.25, 0.5, 0.25)] * len(boards)


LONDON = Opening.parse("London: d4 Bf4 e3 Nf3 c3")


def test_parse():
    assert LONDON == Opening("London", ["d4", "Bf4", "e3", "Nf3", "c3"])
    assert Opening.parse("e4 Nf3") == Opening("e4 Nf3", ["e4", "Nf3"])


def test_plays_the_opening_then_falls_back():
    policy = OpeningPolicy(LONDON, chess.WHITE, UniformPolicy())
    games = play_games(chess.Board(), policy, UniformPolicy(), 1500, 1500, n_games=50, until_move=8, seed=1)
    for g in games:
        b = chess.Board()
        played = []
        for m in g.moves:
            if b.turn == chess.WHITE:
                played.append(b.san(m))
            b.push(m)
        matched, _ = policy.progress(g.board)
        # Every scripted move that was legal got played, in order:
        assert played[:matched] == LONDON.moves[:matched]
    assert sum(policy.progress(g.board)[0] == 5 for g in games) > 25  # usually completes it


def test_skips_rest_if_a_move_is_illegal():
    opening = Opening("x", ["e4", "e5"])  # 2. e5 is impossible once Black plays 1...e5
    policy = OpeningPolicy(opening, chess.WHITE, UniformPolicy())
    board = chess.Board()
    board.push_san("e4")
    board.push_san("e5")
    assert policy.next_move(board) is None  # e5 blocked -> play normally from here on
    board = chess.Board()
    board.push_san("e4")
    board.push_san("c5")
    assert policy.next_move(board) == chess.Move.from_uci("e4e5")


def test_check_opening_catches_typos():
    check_opening(LONDON, chess.Board(), chess.WHITE)
    with pytest.raises(ValueError, match="Bf5"):
        check_opening(Opening("bad", ["d4", "Bf5"]), chess.Board(), chess.WHITE)
    black = chess.Board()
    black.push_san("e4")
    check_opening(Opening.parse("Caro: c6 d5"), black, chess.BLACK)


def test_compare_openings_runs():
    you = Side("me", chess.WHITE, UniformPolicy(), 1500, "", "", {})
    opp = Side("them", chess.BLACK, UniformPolicy(), 1500, "", "", {})
    results, usual = compare_openings(chess.Board(), you, opp, HalfJudge(),
                                      [LONDON, Opening.parse("QG: d4 c4")], games=40, until_move=6, seed=1)
    assert {r.name for r in results} == {"London", "QG"}
    assert usual.games == 40
    assert all(0 <= r.followed <= 1 and r.gain is not None for r in results)


def _game(sans: str, result: str = "1-0", opening: str | None = None) -> Game:
    board, ucis = chess.Board(), []
    for san in sans.split():
        ucis.append(board.push_san(san).uci())
    return Game("lichess", sans, "me", "them", 1500, 1500, result, "rapid", "600+0", True, 0,
                " ".join(ucis), None, opening)


def test_from_history():
    games = (
        [_game("d4 d5 c4 e6 Nc3", opening="Queen's Gambit Declined: Normal")] * 4
        + [_game("d4 Nf6 c4 g6 Nc3", "0-1", opening="Queens Gambit Accepted Old")] * 2  # same plan for me
        + [_game("d4 e5 dxe5 d6 Nf3")] * 9  # has a capture: skipped
        + [_game("e4 e5 Nf3 Nc6 Bc4")]  # too few games
    )
    played = from_history(games, chess.WHITE, chess.Board(), min_games=5)
    assert len(played) == 1
    p = played[0]
    assert p.opening == Opening("Queen's Gambit", ["d4", "c4", "Nc3"])
    assert p.games == 6 and p.score == pytest.approx(4 / 6)
    # From a later position, only games through it count (and only your moves after it):
    after_e4 = chess.Board()
    after_e4.push_san("e4")
    assert from_history(games, chess.BLACK, after_e4, moves=2, min_games=1)[0].opening.moves == ["e5", "Nc6"]


def after(sans: str) -> chess.Board:
    board = chess.Board()
    for san in sans.split():
        board.push_san(san)
    return board


def test_same_moves_in_another_order_are_one_opening():
    games = [_game("d4 d5 c4 e6 Nc3")] * 4 + [_game("c4 e6 d4 d5 Nc3")] * 3
    played = from_history(games, chess.WHITE, chess.Board())
    assert [(p.opening.moves, p.games) for p in played] == [(["d4", "c4", "Nc3"], 7)]


def test_fit_drops_moves_already_played():
    assert fit_to_position(LONDON, chess.Board(), chess.WHITE) == LONDON
    assert fit_to_position(LONDON, after("d4 d5"), chess.WHITE).moves == ["Bf4", "e3", "Nf3", "c3"]
    with pytest.raises(ValueError, match="1. e4 e5"):  # says where it was starting from
        fit_to_position(Opening("bad", ["e4", "Bf5"]), after("e4 e5"), chess.WHITE)
    with pytest.raises(ValueError, match="add your moves"):
        fit_to_position(Opening.parse("London:"), chess.Board(), chess.WHITE)


@pytest.mark.parametrize("side,entries", [(chess.WHITE, WHITE), (chess.BLACK, BLACK)])
def test_every_popular_opening_is_playable(side, entries):
    for p in entries:
        # Play it out against the replies it's meant for, then let the opponent pass.
        board, mine, theirs = chess.Board(), p.moves.split(), p.vs.split()
        while mine:
            if board.turn == side:
                board.push_san(mine.pop(0))
            elif theirs:
                board.push_san(theirs.pop(0))
            else:
                board.push(chess.Move.null())


def test_popular_openings_fit_the_position():
    def names(sans, side):
        return {o.name for o in popular_openings(after(sans), side)}

    assert {"London", "Italian"} <= names("", chess.WHITE)
    assert "Alapin" not in names("", chess.WHITE)  # only once they've played the Sicilian
    assert names("e4 c5", chess.WHITE) == {"Open Sicilian", "Alapin", "Closed Sicilian"}
    london = next(o for o in popular_openings(after("d4 d5"), chess.WHITE) if o.name == "London")
    assert london.moves == ["Bf4", "e3", "Nf3", "c3"]
    assert "Caro-Kann" in names("e4", chess.BLACK) and "Slav" not in names("e4", chess.BLACK)
    assert "Slav" in names("d4", chess.BLACK) and "Caro-Kann" not in names("d4", chess.BLACK)
