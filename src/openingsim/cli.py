"""Command line interface: `openingsim --help`."""

import json
import time
from collections import defaultdict
from datetime import UTC, datetime
from typing import Annotated

import chess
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


LineOpt = Annotated[str, typer.Option(help="Start after these moves, e.g. 'd4 d5 c4 dxc4'")]
FenOpt = Annotated[str | None, typer.Option(help="Or start from this FEN position")]
ModelOpt = Annotated[str, typer.Option(help="Maia-3 model size: 5m (fast) or 23m (more accurate)")]


@app.command()
def predict(
    line: LineOpt = "",
    fen: FenOpt = None,
    elo: Annotated[int, typer.Option(help="Rating of the player to move")] = 1500,
    opp_elo: Annotated[int | None, typer.Option(help="Opponent's rating (default: same)")] = None,
    model: ModelOpt = "5m",
    top: Annotated[int, typer.Option(help="How many moves to show")] = 10,
):
    """Show which moves a human of a given rating would play in a position."""
    from .policy.maia3 import Maia3Policy

    board = _start_board(line, fen)
    policy = Maia3Policy(model)
    probs, (win, draw, loss) = policy.evaluate([board], [(elo, opp_elo or elo)])[0]

    side = "White" if board.turn == chess.WHITE else "Black"
    typer.echo(f"{_describe(board, line, fen)}: {side} ({elo}) to move vs {opp_elo or elo}\n")
    for move, p in sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:top]:
        typer.echo(f"  {board.san(move):<8} {p:6.1%}  {'#' * round(p * 40)}")
    typer.echo(f"\nMaia's outlook for {side}: win {win:.0%}  draw {draw:.0%}  loss {loss:.0%}")


@app.command()
def simulate(
    line: LineOpt = "",
    fen: FenOpt = None,
    white_elo: Annotated[int, typer.Option(help="White's rating")] = 1500,
    black_elo: Annotated[int, typer.Option(help="Black's rating")] = 1500,
    games: Annotated[int, typer.Option(help="How many games to play")] = 1000,
    until_move: Annotated[int, typer.Option(help="Stop and judge at this move number")] = 30,
    judge: Annotated[str, typer.Option(help="Who scores unfinished games: stockfish, maia, or both")] = "stockfish",
    depth: Annotated[int, typer.Option(help="Stockfish search depth")] = 12,
    model: ModelOpt = "5m",
    seed: Annotated[int | None, typer.Option(help="Random seed, for repeatable results")] = None,
    show: Annotated[int, typer.Option(help="How many sample games to print")] = 3,
):
    """Play many human-like games from a position and report the expected score."""
    from .judge import MaiaJudge, StockfishJudge
    from .policy.maia3 import Maia3Policy
    from .simulate import Summary, play_games, score_games

    if judge not in ("stockfish", "maia", "both"):
        raise typer.BadParameter("judge must be stockfish, maia, or both")
    board = _start_board(line, fen)
    if board.fullmove_number > until_move:
        raise typer.BadParameter(f"the position is already past move {until_move}; raise --until-move")

    t0 = time.perf_counter()
    maia = Maia3Policy(model)
    t1 = time.perf_counter()
    sims = play_games(board, maia, maia, white_elo, black_elo, games, until_move, seed)
    t2 = time.perf_counter()

    judges = {"stockfish": lambda: StockfishJudge(depth), "maia": lambda: MaiaJudge(maia)}
    names = list(judges) if judge == "both" else [judge]
    summaries, timings = {}, [f"load {t1 - t0:.1f}s", f"play {t2 - t1:.1f}s"]
    for name in names:
        start = time.perf_counter()
        j = judges[name]()
        try:
            summaries[name] = Summary.of(score_games(sims, j, white_elo, black_elo))
        finally:
            j.close()
        timings.append(f"{name} {time.perf_counter() - start:.1f}s")

    typer.echo(f"{games} games from {_describe(board, line, fen)} (White {white_elo} vs Black {black_elo})\n")
    for name, s in summaries.items():
        typer.echo(
            f"  {name:<9} White scores {s.white_score:5.1%} ± {s.margin:.1%}   "
            f"(win {s.win:.0%}  draw {s.draw:.0%}  loss {s.loss:.0%})"
        )
    ends = defaultdict(int)
    for g in sims:
        ends[g.end] += 1
    typer.echo("\nHow games ended: " + ", ".join(f"{n} {end}" for end, n in sorted(ends.items(), key=lambda kv: -kv[1])))
    typer.echo("Time: " + " · ".join(timings))

    for g in sims[:show]:
        result = {(1.0, 0.0, 0.0): "1-0", (0.0, 0.0, 1.0): "0-1", (0.0, 1.0, 0.0): "½-½"}.get(g.result, "judged")
        typer.echo(f"\n[{g.end}, {result}] {board.variation_san(g.moves)}")


def _start_board(line: str, fen: str | None) -> chess.Board:
    try:
        board = chess.Board(fen) if fen else chess.Board()
        for san in line.split():
            board.push_san(san)
    except ValueError as e:
        raise typer.BadParameter(f"bad position or move: {e}")
    return board


def _describe(board: chess.Board, line: str, fen: str | None) -> str:
    """'1. d4 d5 2. c4 dxc4', 'FEN ...', or 'the start position'."""
    if fen:
        return f"FEN {board.fen()}"
    if line:
        return chess.Board().variation_san(board.move_stack)
    return "the start position"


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
