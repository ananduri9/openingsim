from openingsim.db import GameDB
from openingsim.models import Game


def make(game_id, white="Me", black="Them", speed="rapid", played_at=1):
    return Game("lichess", game_id, white, black, 1500, 1600, "1-0", speed, "600+0", True,
                played_at, "e2e4 e7e5")


def test_add_and_query(tmp_path):
    db = GameDB(tmp_path / "t.db")
    assert db.add_games([make("a"), make("b", white="Them", black="Me", played_at=5)]) == 2
    assert db.add_games([make("a")]) == 0  # duplicates ignored

    assert len(db.games(["me"])) == 2  # usernames are case-insensitive
    assert [g.game_id for g in db.games(["me"], color="black")] == ["b"]
    assert db.games(["me"], speeds=["blitz"]) == []
    assert db.games(["me"])[0].rated is True


def test_fetch_log(tmp_path):
    db = GameDB(tmp_path / "t.db")
    db.add_games([make("a", played_at=5)])
    assert db.last_fetched("lichess", "me", None) is None  # stored games alone don't count
    db.record_fetch("lichess", "Me", ["rapid"], 5)
    db.record_fetch("lichess", "me", ["rapid"], 3)  # older mark never moves it back
    assert db.last_fetched("lichess", "ME", ["rapid"]) == 5
    assert db.last_fetched("lichess", "me", ["blitz"]) is None
