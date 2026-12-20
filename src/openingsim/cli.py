"""Command line interface: `openingsim --help`."""

import json
from collections import defaultdict
from datetime import UTC, datetime
from typing import Annotated

import typer

from .db import GameDB
from .models import SPEEDS
from .sources import SOURCES, SourceError
from .tree import DEFAULT_MAX_PLY, Node, build_tree, key_positions

app = typer.Typer(help="Personalized chess opening simulator.", no_args_is_help=True)

# Shared options
TcOpt = Annotated[str, typer.Option("--tc", help="Time control(s): rapid, blitz,rapid, or all")]
ColorOpt = Annotated[str, typer.Option(help="Which side you played: white or black")]
SourceOpt = Annotated[str | None, typer.Option(help="Only games from: lichess or chesscom")]
Usernames = Annotated[list[str], typer.Argument(help="One or more usernames (same person)")]


def parse_tc(tc: str) -> list[str] | None:
    """'rapid' -> ['rapid'];  'blitz,rapid' -> [...];  'all' -> None (no filter)."""
    if tc.lower() == "all":
        return None
    aliases = {s.lower(): s for s in SPEEDS} | {"daily": "correspondence"}
    speeds = []
    for part in tc.split(","):
        key = part.strip().lower()
        if key not in aliases:
            raise typer.BadParameter(f"unknown time control {part!r}; use one of {', '.join(SPEEDS)}")
        speeds.append(aliases[key])
    return speeds


def check_color(color: str) -> str:
    if color not in ("white", "black"):
        raise typer.BadParameter("color must be 'white' or 'black'")
    return color


@app.command()
def fetch(
    source: Annotated[str, typer.Argument(help="lichess or chesscom")],
    username: str,
    tc: TcOpt = "rapid",
    since: Annotated[str | None, typer.Option(help="Only games after this date, YYYY-MM-DD")] = None,
    max_games: Annotated[int | None, typer.Option("--max", help="Stop after this many games")] = None,
    full: Annotated[bool, typer.Option(help="Re-download everything, not just new games")] = False,
):
    """Download a player's games and save them locally."""
    if source not in SOURCES:
        raise typer.BadParameter(f"source must be one of {', '.join(SOURCES)}")
    speeds = parse_tc(tc)
    db = GameDB()

    since_ms = None
    if since:
        since_ms = int(datetime.strptime(since, "%Y-%m-%d").replace(tzinfo=UTC).timestamp() * 1000)
    if not full:  # only download games newer than what we already have
        latest = db.latest_played_at(source, username, speeds)
        if latest and (since_ms is None or latest > since_ms):
            since_ms = latest
            typer.echo(f"Already have games up to {_date(latest)}; downloading newer ones.")

    seen = added = 0
    batch = []
    try:
        for game in SOURCES[source](username, speeds, since_ms, max_games):
            batch.append(game)
            seen += 1
            if len(batch) >= 200:
                added += db.add_games(batch)
                batch.clear()
                typer.echo(f"  ...{seen} games")
    except SourceError as e:
        typer.secho(f"Error: {e}", fg="red", err=True)
        raise typer.Exit(1)
    finally:
        added += db.add_games(batch)  # keep what we got, even if interrupted
    typer.echo(f"Done: {seen} games downloaded, {added} new.")


@app.command()
def stats(usernames: Usernames, source: SourceOpt = None):
    """Show how many games are stored, per time control and color."""
    groups = defaultdict(list)
    for g in GameDB().games(usernames, source=source):
        color = next(c for u in usernames if (c := g.color_of(u)))
        groups[(g.source, g.speed, color)].append(g)
    if not groups:
        typer.echo("No games stored. Run `openingsim fetch` first.")
        return

    typer.echo(f"{'source':<9} {'speed':<15} {'color':<6} {'games':>6} {'score':>6} {'avg elo':>8}  dates")
    for (src, speed, color), games in sorted(groups.items()):
        score = sum(g.score_for(color) for g in games) / len(games)
        elos = [e for g in games if (e := g.white_elo if color == "white" else g.black_elo)]
        avg = f"{sum(elos) / len(elos):.0f}" if elos else "-"
        dates = f"{_date(games[0].played_at)} .. {_date(games[-1].played_at)}"
        typer.echo(f"{src:<9} {speed:<15} {color:<6} {len(games):>6} {score:>6.0%} {avg:>8}  {dates}")


@app.command()
def tree(
    usernames: Usernames,
    color: ColorOpt = "white",
    tc: TcOpt = "rapid",
    source: SourceOpt = None,
    depth: Annotated[int, typer.Option(help="How many full moves to show")] = 6,
    min_games: Annotated[int, typer.Option(help="Hide lines with fewer games")] = 3,
    start: Annotated[str, typer.Option(help="Start from a line, e.g. 'e4 c5 Nf3'")] = "",
    json_out: Annotated[str | None, typer.Option("--json", help="Also save the full tree here")] = None,
):
    """Print the opening tree: your moves, the replies you face, and your score."""
    root = _load_tree(usernames, check_color(color), tc, source)
    node = root.find(start.split())
    if node is None:
        typer.secho(f"Line {start!r} not found in these games.", fg="red", err=True)
        raise typer.Exit(1)

    typer.echo(f"{node.games} games as {color}, score {node.score:.0%}\n")
    _print_tree(node, max_ply=depth * 2, min_games=min_games, indent=0)
    if json_out:
        with open(json_out, "w") as f:
            json.dump(root.to_dict(), f, indent=1)
        typer.echo(f"\nSaved full tree to {json_out}")


@app.command()
def positions(
    usernames: Usernames,
    color: ColorOpt = "white",
    tc: TcOpt = "rapid",
    source: SourceOpt = None,
    min_games: Annotated[int, typer.Option(help="Ignore positions with fewer games")] = 10,
    limit: Annotated[int, typer.Option(help="How many to show")] = 20,
    json_out: Annotated[str | None, typer.Option("--json", help="Also save them here")] = None,
):
    """List key positions to simulate from (weak spots and branching points)."""
    root = _load_tree(usernames, check_color(color), tc, source)
    found = key_positions(root, color, min_games=min_games)
    if not found:
        typer.echo("No key positions found. Try a lower --min-games.")
        return

    typer.echo(f"{len(found)} key positions ({root.games} games as {color}, average score {root.score:.0%})\n")
    for i, kp in enumerate(found[:limit], 1):
        n = kp.node
        typer.echo(f"{i:>2}. {kp.line_text}")
        typer.echo(f"    {n.games} games, score {n.score:.0%}  |  " + "; ".join(kp.reasons))
        typer.echo(f"    FEN: {n.fen}")
    if json_out:
        rows = [
            {"line": [n.san for n in kp.line], "fen": kp.node.fen, "games": kp.node.games,
             "score": round(kp.node.score, 4), "reasons": kp.reasons}
            for kp in found
        ]
        with open(json_out, "w") as f:
            json.dump(rows, f, indent=1)
        typer.echo(f"\nSaved {len(rows)} positions to {json_out}")


def _load_tree(usernames: list[str], color: str, tc: str, source: str | None) -> Node:
    games = GameDB().games(usernames, color=color, speeds=parse_tc(tc), source=source)
    if not games:
        typer.secho("No matching games stored. Run `openingsim fetch` first, or check --tc/--color.",
                    fg="red", err=True)
        raise typer.Exit(1)
    return build_tree(games, color, max_ply=DEFAULT_MAX_PLY)


def _print_tree(node: Node, max_ply: int, min_games: int, indent: int) -> None:
    for child in node.sorted_children():
        if child.games < min_games or child.ply > max_ply:
            continue
        share = child.games / node.games
        typer.echo(
            f"{'  ' * indent}{child.label:<14} {child.games:>5} games ({share:>4.0%})  "
            f"score {child.score:>4.0%}  +{child.wins} ={child.draws} -{child.losses}"
        )
        _print_tree(child, max_ply, min_games, indent + 1)


def _date(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=UTC).strftime("%Y-%m-%d")
