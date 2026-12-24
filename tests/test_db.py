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
    assert db.fetched_period("lichess", "me", None) is None  # stored games alone don't count
    db.record_fetch("lichess", "Me", ["rapid"], 5)
    db.record_fetch("lichess", "me", ["rapid"], 3)  # older mark never moves it back
    assert db.fetched_period("lichess", "ME", ["rapid"]) == (0, 5)
    assert db.fetched_period("lichess", "me", ["blitz"]) is None


def test_runs(tmp_path):
    db = GameDB(tmp_path / "t.db")
    first = db.save_run("compare", "a", {"x": 1}, {"y": [1, 2]})
    db.save_run("backtest", "b", {}, {})
    assert [r["title"] for r in db.runs()] == ["b", "a"]  # newest first
    assert db.runs(kind="compare")[0]["result"] == {"y": [1, 2]}
    assert db.run(first)["params"] == {"x": 1}
    assert db.run(999) is None
