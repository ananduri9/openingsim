from openingsim.models import Game
from openingsim.tree import build_tree, key_positions


def game(moves: str, result: str, white="me", black="them") -> Game:
    return Game("lichess", f"{moves}|{result}|{id(moves)}", white, black, 1500, 1500,
                result, "rapid", "600+0", True, 0, moves)


def test_counts_and_scores():
    games = [
        game("e2e4 c7c5", "1-0"),
        game("e2e4 c7c5", "0-1"),
        game("e2e4 e7e5", "1/2-1/2"),
        game("d2d4 d7d5", "1-0"),
    ]
    root = build_tree(games, "white")
    assert root.games == 4 and root.score == (2 + 0.5) / 4

    e4 = root.find(["e4"])
    assert (e4.games, e4.wins, e4.draws, e4.losses) == (3, 1, 1, 1)
    assert e4.label == "1. e4"
    c5 = root.find(["e4", "c5"])
    assert c5.games == 2 and c5.score == 0.5 and c5.label == "1... c5"
    assert [c.san for c in e4.sorted_children()] == ["c5", "e5"]
    assert root.find(["e4", "Nf6"]) is None


def test_scores_from_black_side():
    root = build_tree([game("e2e4 c7c5", "0-1", white="them", black="me")], "black")
    assert root.score == 1.0


def test_max_ply_cuts_tree():
    root = build_tree([game("e2e4 c7c5 g1f3 d7d6", "1-0")], "white", max_ply=2)
    assert root.find(["e4", "c5"]).children == {}


def test_key_positions():
    # 10 games after 1.e4: opponents split between c5 and e5, and we score badly vs c5.
    games = [game("e2e4 c7c5 g1f3", "0-1") for _ in range(5)]
    games += [game("e2e4 e7e5 g1f3", "1-0") for _ in range(5)]
    games += [game("d2d4 d7d5", "1-0") for _ in range(10)]
    root = build_tree(games, "white")

    found = {kp.line_text: kp for kp in key_positions(root, "white", min_games=5)}
    assert "opponents play: c5 50%, e5 50%" in found["1. e4"].reasons
    assert any("you score 0%" in r for r in found["1. e4 c5"].reasons)
    assert "1. e4 e5" not in found  # we score well there, nothing to flag
