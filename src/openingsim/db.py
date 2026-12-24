"""SQLite storage for downloaded games, so we never download the same game twice."""

import json
import os
import sqlite3
import time
from collections.abc import Iterable
from dataclasses import astuple, fields
from pathlib import Path

from .models import Game

# Always the project's data/ folder (not the current directory), so the
# command works from anywhere. Override with OPENINGSIM_DB.
PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PATH = Path(os.environ.get("OPENINGSIM_DB", PROJECT_DIR / "data" / "openingsim.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS games (
    source       TEXT NOT NULL,
    game_id      TEXT NOT NULL,
    white        TEXT NOT NULL COLLATE NOCASE,
    black        TEXT NOT NULL COLLATE NOCASE,
    white_elo    INTEGER,
    black_elo    INTEGER,
    result       TEXT NOT NULL,
    speed        TEXT NOT NULL,
    time_control TEXT,
    rated        INTEGER,
    played_at    INTEGER NOT NULL,
    moves        TEXT NOT NULL,
    eco          TEXT,
    opening      TEXT,
    PRIMARY KEY (source, game_id)
);
CREATE INDEX IF NOT EXISTS games_white ON games(white);
CREATE INDEX IF NOT EXISTS games_black ON games(black);

-- What each `fetch` downloaded, so re-runs only pull newer games. (We can't just look
-- at stored games: an opponent's one game vs you doesn't mean we have their history.)
CREATE TABLE IF NOT EXISTS fetch_log (
    source   TEXT NOT NULL,
    username TEXT NOT NULL COLLATE NOCASE,
    speeds   TEXT NOT NULL,
    newest   INTEGER NOT NULL,
    oldest   INTEGER NOT NULL DEFAULT 0,  -- start of the period we have (0 = all time)
    PRIMARY KEY (source, username, speeds)
);

-- Saved simulation results (they take minutes to compute), shown again in the UI.
CREATE TABLE IF NOT EXISTS runs (
    id         INTEGER PRIMARY KEY,
    created_at INTEGER NOT NULL,
    kind       TEXT NOT NULL,
    title      TEXT NOT NULL,
    params     TEXT NOT NULL,
    result     TEXT NOT NULL
);

-- Small things the app remembers between visits, like your username.
CREATE TABLE IF NOT EXISTS settings (
    name  TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

DAY_MS = 24 * 60 * 60 * 1000
PERIODS = {"year": 365, "2years": 730, "all": None}  # name -> days


def period_start(period: str) -> int | None:
    """When a period began, in unix milliseconds (None = no limit)."""
    days = PERIODS[period]
    return int(time.time() * 1000) - days * DAY_MS if days else None

COLUMNS = [f.name for f in fields(Game)]


class GameDB:
    """`since_ms` hides older games from every query (they stay stored)."""

    def __init__(self, path: Path | str = DEFAULT_PATH, since_ms: int | None = None):
        self.since_ms = since_ms
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.executescript(SCHEMA)
        columns = [row[1] for row in self.conn.execute("PRAGMA table_info(fetch_log)")]
        if "oldest" not in columns:  # database from an older version, which always fetched everything
            self.conn.execute("ALTER TABLE fetch_log ADD COLUMN oldest INTEGER NOT NULL DEFAULT 0")
            self.conn.commit()

    def add_games(self, games: Iterable[Game]) -> int:
        """Insert games, skipping ones we already have. Returns how many were new."""
        before = self.conn.total_changes
        sql = f"INSERT OR IGNORE INTO games ({','.join(COLUMNS)}) VALUES ({','.join('?' * len(COLUMNS))})"
        self.conn.executemany(sql, (astuple(g) for g in games))
        self.conn.commit()
        return self.conn.total_changes - before

    def fetched_period(self, source: str, username: str, speeds: list[str] | None) -> tuple[int, int] | None:
        """(start, newest game) of what earlier fetches of this user + time controls cover."""
        return self.conn.execute(
            "SELECT oldest, newest FROM fetch_log WHERE source = ? AND username = ? AND speeds = ?",
            (source, username, _speeds_key(speeds)),
        ).fetchone()

    def record_fetch(self, source: str, username: str, speeds: list[str] | None, newest: int,
                     oldest: int = 0) -> None:
        """Remember that we have every game from `oldest` to `newest`."""
        self.conn.execute(
            "INSERT INTO fetch_log (source, username, speeds, newest, oldest) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT DO UPDATE SET newest = MAX(newest, excluded.newest), "
            # If the new period starts after the old one ended, there's a gap: only the new one counts.
            "oldest = CASE WHEN excluded.oldest > newest THEN excluded.oldest ELSE MIN(oldest, excluded.oldest) END",
            (source, username, _speeds_key(speeds), newest, oldest),
        )
        self.conn.commit()

    def setting(self, name: str, default: str = "") -> str:
        row = self.conn.execute("SELECT value FROM settings WHERE name = ?", (name,)).fetchone()
        return row[0] if row else default

    def save_setting(self, name: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (name, value))
        self.conn.commit()

    def save_run(self, kind: str, title: str, params: dict, result: dict) -> int:
        cur = self.conn.execute(
            "INSERT INTO runs (created_at, kind, title, params, result) VALUES (?, ?, ?, ?, ?)",
            (int(time.time() * 1000), kind, title, json.dumps(params), json.dumps(result)),
        )
        self.conn.commit()
        return cur.lastrowid

    def run(self, run_id: int) -> dict | None:
        found = self.runs(run_id=run_id)
        return found[0] if found else None

    def runs(self, kind: str | None = None, limit: int = 50, run_id: int | None = None) -> list[dict]:
        """Saved runs, newest first."""
        sql = "SELECT id, created_at, kind, title, params, result FROM runs WHERE 1=1"
        args: list = []
        if kind:
            sql += " AND kind = ?"
            args.append(kind)
        if run_id is not None:
            sql += " AND id = ?"
            args.append(run_id)
        rows = self.conn.execute(sql + " ORDER BY id DESC LIMIT ?", [*args, limit])
        return [
            {"id": r[0], "created_at": r[1], "kind": r[2], "title": r[3],
             "params": json.loads(r[4]), "result": json.loads(r[5])}
            for r in rows
        ]

    def games(
        self,
        usernames: list[str],
        color: str | None = None,
        speeds: list[str] | None = None,
        source: str | None = None,
    ) -> list[Game]:
        """All stored games played by any of `usernames`, optionally filtered."""
        where, args = self._where(usernames, color=color, speeds=speeds, source=source)
        if self.since_ms:
            where += " AND played_at >= ?"
            args.append(self.since_ms)
        rows = self.conn.execute(
            f"SELECT {','.join(COLUMNS)} FROM games WHERE {where} ORDER BY played_at", args
        )
        games = [Game(*row) for row in rows]
        for g in games:
            g.rated = bool(g.rated)  # SQLite stores booleans as 0/1
        return games

    def why_no_games(self, usernames: list[str], color=None, speeds=None, source=None) -> str:
        """A message for when `games(...)` finds nothing."""
        who = ", ".join(usernames)
        if self.since_ms:
            where, args = self._where(usernames, color=color, speeds=speeds, source=source)
            older = self.conn.execute(f"SELECT COUNT(*) FROM games WHERE {where}", args).fetchone()[0]
            if older:
                return (f"No games for {who} in the chosen period, but {older} older ones are stored. "
                        "Choose a longer period to use them (`--period all` in the terminal).")
        return (f"No matching {color + ' ' if color else ''}games stored for {who}. Run `openingsim fetch` "
                "first, or check the time control / color.")

    @staticmethod
    def _where(usernames, color=None, speeds=None, source=None) -> tuple[str, list]:
        marks = ",".join("?" * len(usernames))
        player_cols = {"white": ["white"], "black": ["black"], None: ["white", "black"]}[color]
        clauses = ["(" + " OR ".join(f"{c} IN ({marks})" for c in player_cols) + ")"]
        args = list(usernames) * len(player_cols)
        if speeds:
            clauses.append(f"speed IN ({','.join('?' * len(speeds))})")
            args += speeds
        if source:
            clauses.append("source = ?")
            args.append(source)
        return " AND ".join(clauses), args


def _speeds_key(speeds: list[str] | None) -> str:
    return ",".join(sorted(speeds)) if speeds else "all"
