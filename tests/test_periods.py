"""Downloading and analysing only recent games."""

import sqlite3
import time

import chess
import pytest
from typer.testing import CliRunner

from openingsim import cli
from openingsim.db import DAY_MS, GameDB, period_start
from openingsim.models import Game
from openingsim.players import load_sides

NOW = int(time.time() * 1000)


def game(days_ago, white="me", black="them", elo=1500):
    t = NOW - days_ago * DAY_MS
    return Game("lichess", f"{white}{days_ago}", white, black, elo, elo + 100, "1-0", "rapid", "600+0", True, t,
                "e2e4 e7e5")


@pytest.fixture
def fetch(tmp_path, monkeypatch):
    """Run `openingsim fetch` against a fake site with games 1, 100 and 800 days old."""
    path = tmp_path / "t.db"
    asked = []

    def site(username, speeds, since_ms, max_games):
        asked.append(since_ms)
        games = [g for g in (game(1), game(100), game(800)) if g.played_at > (since_ms or 0)]
        yield from games[:max_games]

    monkeypatch.setitem(cli.SOURCES, "lichess", site)
    monkeypatch.setattr(cli, "GameDB", lambda **kw: GameDB(path, **kw))

    def run(*args):
        result = CliRunner().invoke(cli.app, ["fetch", "lichess", "me", *args])
        assert result.exit_code == 0, result.output
        return asked[-1], len(GameDB(path).games(["me"]))

    return run


def test_fetch_gets_the_last_year_by_default(fetch):
    since, stored = fetch()
    assert since == pytest.approx(NOW - 365 * DAY_MS, abs=60_000)
    assert stored == 2


def test_all_time_after_a_year_goes_further_back(fetch):
    fetch()
    assert fetch() == (game(1).played_at, 2)  # already covered: newer games only
    assert fetch("--all-time") == (None, 3)
    assert fetch("--all-time") == (game(1).played_at, 3)
    assert fetch() == (game(1).played_at, 3)  # a year is part of all time


def test_max_does_not_count_as_a_complete_download(fetch):
    assert fetch("--max", "1")[1] == 1
    assert fetch()[1] == 2


def test_a_gap_is_not_counted_as_downloaded(tmp_path):
    db = GameDB(tmp_path / "t.db")
    db.record_fetch("lichess", "me", None, newest=100, oldest=0)
    db.record_fetch("lichess", "me", None, newest=300, oldest=200)
    assert db.fetched_period("lichess", "me", None) == (200, 300)


def test_old_databases_are_upgraded(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE fetch_log (source TEXT NOT NULL, username TEXT NOT NULL COLLATE NOCASE, "
                 "speeds TEXT NOT NULL, newest INTEGER NOT NULL, PRIMARY KEY (source, username, speeds))")
    conn.execute("INSERT INTO fetch_log VALUES ('lichess', 'me', 'all', 7)")
    conn.commit()
    assert GameDB(path).fetched_period("lichess", "me", None) == (0, 7)
    assert GameDB(path).fetched_period("lichess", "me", None) == (0, 7)  # opening it again is fine


def test_period_applies_to_you_and_your_opponent(tmp_path):
    path = tmp_path / "t.db"
    GameDB(path).add_games([game(1, elo=1800), game(800, elo=1000),
                            game(2, "foe", "me", 1900), game(900, "foe", "me", 900)])
    db = GameDB(path, since_ms=period_start("year"))
    you, _, root = load_sides(db, ["me"], chess.WHITE, None, None, None)
    assert root.games == 1
    assert you.rating == 1900  # median of 1800 (White) and 2000 (Black), not the old games
    you, foe, _ = load_sides(db, ["me"], chess.BLACK, None, None, None, opponent="foe")
    assert foe.rating == 1900


def test_message_when_only_older_games_exist(tmp_path):
    path = tmp_path / "t.db"
    GameDB(path).add_games([game(800)])
    recent = GameDB(path, since_ms=period_start("year"))
    assert recent.games(["me"]) == []
    assert "1 older ones" in recent.why_no_games(["me"])
    assert "fetch" in recent.why_no_games(["nobody"])
