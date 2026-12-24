"""Command line interface: `openingsim --help`."""

import json
import time
from collections import defaultdict
from datetime import UTC, datetime
from typing import Annotated

import chess
import typer

from .db import PERIODS, GameDB, period_start
from .models import SPEEDS
from .sources import SOURCES, SourceError
from .tree import DEFAULT_MAX_PLY, Node, build_tree, key_positions

app = typer.Typer(help="Personalized chess opening simulator.", no_args_is_help=True)

# Shared options
TcOpt = Annotated[str, typer.Option("--tc", help="Time control(s): rapid, blitz,rapid, or all")]
ColorOpt = Annotated[str, typer.Option(help="Which side you played: white or black")]
SourceOpt = Annotated[str | None, typer.Option(help="Only games from: lichess or chesscom")]
PeriodOpt = Annotated[str, typer.Option(help="Use games from the last: year, 2years, or all")]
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


def open_db(period: str) -> GameDB:
    """The stored games, limited to a period."""
    if period not in PERIODS:
        raise typer.BadParameter(f"period must be one of: {', '.join(PERIODS)}")
    return GameDB(since_ms=period_start(period))


def check_judge(name: str) -> str:
    if name not in ("stockfish", "maia"):
        raise typer.BadParameter("judge must be stockfish or maia")
    return name


@app.command()
def fetch(
    source: Annotated[str, typer.Argument(help="lichess or chesscom")],
    username: str,
    tc: TcOpt = "rapid",
    since: Annotated[str | None, typer.Option(
        help="Only games after this date, YYYY-MM-DD (default: the last year)")] = None,
    all_time: Annotated[bool, typer.Option("--all-time", help="Download every game, not just the last year")] = False,
    max_games: Annotated[int | None, typer.Option("--max", help="Stop after this many games")] = None,
    full: Annotated[bool, typer.Option(help="Re-download games we already have, too")] = False,
):
    """Download a player's games and save them locally."""
    if source not in SOURCES:
        raise typer.BadParameter(f"source must be one of {', '.join(SOURCES)}")
    speeds = parse_tc(tc)
    db = GameDB()

    if since and all_time:
        raise typer.BadParameter("use either --since or --all-time, not both")
    if all_time:
        start = 0
    elif since:
        try:
            start = int(datetime.strptime(since, "%Y-%m-%d").replace(tzinfo=UTC).timestamp() * 1000)
        except ValueError:
            raise typer.BadParameter("--since must be a date like 2025-06-30")
    else:
        start = period_start("year")
    have = db.fetched_period(source, username, speeds)
    if have and have[0] <= start and not full:  # we have this period: only get games since then
        start = have[1]
        typer.echo(f"Already have games up to {_date(start)}; downloading newer ones.")
    elif start:
        typer.echo(f"Downloading games since {_date(start)}." + ("" if since else " Use --all-time for older ones."))

    seen = added = 0
    newest = None
    batch = []
    try:
        for game in SOURCES[source](username, speeds, start or None, max_games):
            batch.append(game)
            seen += 1
            newest = max(newest or 0, game.played_at)
            if len(batch) >= 200:
                added += db.add_games(batch)
                batch.clear()
                typer.echo(f"  ...{seen} games")
    except SourceError as e:
        typer.secho(f"Error: {e}", fg="red", err=True)
        raise typer.Exit(1)
    finally:
        added += db.add_games(batch)  # keep what we got, even if interrupted
    # Only remember complete downloads, so one that was interrupted or cut short by --max gets retried.
    complete = not (max_games and seen >= max_games)
    if complete and (newest or have):
        db.record_fetch(source, username, speeds, newest or have[1], start)
    typer.echo(f"Done: {seen} games downloaded, {added} new.")


@app.command()
def stats(usernames: Usernames, source: SourceOpt = None):
    """Show how many games are stored, per time control and color."""
    groups = defaultdict(list)
    for g in GameDB().games(usernames, source=source):
        color = g.color_of(*usernames)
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
    period: PeriodOpt = "year",
    depth: Annotated[int, typer.Option(help="How many full moves to show")] = 6,
    min_games: Annotated[int, typer.Option(help="Hide lines with fewer games")] = 3,
    start: Annotated[str, typer.Option(help="Start from a line, e.g. 'e4 c5 Nf3'")] = "",
    json_out: Annotated[str | None, typer.Option("--json", help="Also save the full tree here")] = None,
):
    """Print the opening tree: your moves, the replies you face, and your score."""
    root = _load_tree(usernames, check_color(color), tc, source, period)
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
    period: PeriodOpt = "year",
    min_games: Annotated[int, typer.Option(help="Ignore positions with fewer games")] = 10,
    limit: Annotated[int, typer.Option(help="How many to show")] = 20,
    json_out: Annotated[str | None, typer.Option("--json", help="Also save them here")] = None,
):
    """List key positions to simulate from (weak spots and branching points)."""
    root = _load_tree(usernames, check_color(color), tc, source, period)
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


@app.command()
def mistakes(
    usernames: Usernames,
    color: ColorOpt = "white",
    tc: TcOpt = "rapid",
    source: SourceOpt = None,
    period: PeriodOpt = "year",
    min_times: Annotated[int, typer.Option(help="Only moves you've played this often in a position")] = 5,
    min_cost: Annotated[float, typer.Option(help="Only moves that lose at least this many points of win chance")] = 3,
    limit: Annotated[int, typer.Option(help="How many to show")] = 15,
):
    """Opening moves you play regularly that cost you, according to Stockfish."""
    from .judge import EngineMissing, StockfishJudge
    from .mistakes import SCAN_DEPTH, scan

    root = _load_tree(usernames, check_color(color), tc, source, period)
    typer.echo(f"Checking your regular opening moves in {root.games} games as {color} ...", err=True)
    try:
        found = scan(root, color, lambda: StockfishJudge(SCAN_DEPTH), min_cost / 100, min_times)
    except EngineMissing as e:
        typer.secho(str(e), fg="red", err=True)
        raise typer.Exit(1)
    if not found:
        typer.echo("None of your regular opening moves cost that much. Try a lower --min-cost or --min-times.")
        return

    typer.echo(f"\n{len(found)} moves to fix, most important first (your average score: {root.score:.0%})\n")
    for i, m in enumerate(found[:limit], 1):
        h = m.habit
        typer.echo(f"{i:>2}. {h.line_text}\n"
                   f"    Play {m.best_san} instead of {h.san}: {h.san} loses {m.cost * 100:.0f} points of win chance\n"
                   f"    You chose it {h.times} of {h.visits} times and scored {h.played.score:.0%} ± {h.played.margin:.0%}")
    typer.echo("\nRanked by cost x how often you play it, with earlier moves counting more.")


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
    from .judge import JUDGES, open_judge
    from .policy.maia3 import Maia3Policy
    from .simulate import Summary, play_games, score_games

    if judge != "both":
        check_judge(judge)
    board = _start_board(line, fen)
    if board.fullmove_number > until_move:
        raise typer.BadParameter(f"the position is already past move {until_move}; raise --until-move")

    t0 = time.perf_counter()
    maia = Maia3Policy(model)
    t1 = time.perf_counter()
    sims = play_games(board, maia, maia, white_elo, black_elo, games, until_move, seed)
    t2 = time.perf_counter()

    summaries, timings = {}, [f"load {t1 - t0:.1f}s", f"play {t2 - t1:.1f}s"]
    for name in JUDGES if judge == "both" else [judge]:
        start = time.perf_counter()
        with open_judge(name, maia, depth) as j:
            summaries[name] = Summary.of(score_games(sims, j, white_elo, black_elo))
        timings.append(f"{name} {time.perf_counter() - start:.1f}s")

    typer.echo(f"{games} games from {_describe(board, line, fen)} (White {white_elo} vs Black {black_elo})\n")
    for name, s in summaries.items():
        typer.echo(
            f"  {name:<9} White scores {s.score:5.1%} ± {s.margin:.1%}   "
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


# ---- Phase 3: personalized comparisons ---------------------------------------

OpponentOpt = Annotated[str | None, typer.Option(
    help="Opponent: a username (fetch their games first), or 'maia' for a typical player. "
         "Default: your real opponents (the moves people actually played against you)")]
OppEloOpt = Annotated[int | None, typer.Option(help="Override the opponent's rating")]
EloOpt = Annotated[int | None, typer.Option(help="Override your rating (default: your Chess.com/Lichess rating)")]
GamesOpt = Annotated[int, typer.Option(help="Games to simulate per move")]
JudgeOpt = Annotated[str, typer.Option(help="Who scores unfinished games: stockfish or maia")]
SeedOpt = Annotated[int | None, typer.Option(help="Random seed, for repeatable results")]


@app.command()
def compare(
    usernames: Usernames,
    color: ColorOpt = "white",
    line: LineOpt = "",
    fen: FenOpt = None,
    opponent: OpponentOpt = None,
    opp_elo: OppEloOpt = None,
    elo: EloOpt = None,
    tc: TcOpt = "rapid",
    source: SourceOpt = None,
    period: PeriodOpt = "year",
    games: GamesOpt = 1000,
    candidates: Annotated[int, typer.Option(help="How many of Maia's top moves to add to yours")] = 3,
    until_move: Annotated[int, typer.Option(help="Stop and judge at this move number")] = 30,
    judge: JudgeOpt = "stockfish",
    model: ModelOpt = "5m",
    seed: SeedOpt = 1,
):
    """Which move should you play here? Simulates each option and ranks them."""
    from .compare import candidate_moves, compare_moves, save_comparison
    from .judge import open_judge

    board = _start_board(line, fen)
    maia, you, opp, _ = _setup(usernames, color, tc, source, opponent, opp_elo, elo, model, period)
    if board.turn != you.color:
        raise typer.BadParameter(f"it's not {color}'s move after this line")

    moves = candidate_moves(board, you, maia, opp.rating, top=candidates)
    typer.echo(f"Position: {_describe(board, line, fen)}  ({len(moves)} candidate moves, {games} games each)")
    with open_judge(check_judge(judge), maia) as j:
        result = compare_moves(board, you, opp, j, moves, games, until_move, seed,
                               progress=lambda san: typer.echo(f"  simulating {san} ...", err=True))
    _print_comparison(result)
    settings = {"games": games, "until_move": until_move, "judge": judge, "seed": seed}
    moves = None if fen else [m.uci() for m in board.move_stack]
    run_id = save_comparison(GameDB(), result, you, opp, _describe(board, line, fen), settings, moves)
    typer.echo(f"Saved as run #{run_id} (view it with `openingsim ui`).")


@app.command()
def recommend(
    usernames: Usernames,
    color: ColorOpt = "white",
    opponent: OpponentOpt = None,
    opp_elo: OppEloOpt = None,
    elo: EloOpt = None,
    tc: TcOpt = "rapid",
    source: SourceOpt = None,
    period: PeriodOpt = "year",
    positions: Annotated[int, typer.Option(help="How many of your key positions to check")] = 3,
    min_games: Annotated[int, typer.Option(help="Only positions you've reached this often")] = 10,
    games: Annotated[int, typer.Option(help="Games per move in the first, quick check")] = 500,
    confirm_games: Annotated[int, typer.Option(help="Games per move when re-checking a promising move")] = 2000,
    candidates: Annotated[int, typer.Option(help="How many of Maia's top moves to add to yours")] = 3,
    until_move: Annotated[int, typer.Option(help="Stop and judge at this move number")] = 30,
    judge: JudgeOpt = "stockfish",
    model: ModelOpt = "5m",
    seed: SeedOpt = 1,
):
    """Check your key positions and rank the best opening changes.

    Two steps, to avoid being fooled by luck: a quick check of every candidate, then any
    move that looks better is re-checked with a fresh random seed and more games.
    """
    from .compare import Recommendation, candidate_moves, compare_moves, save_comparison
    from .judge import open_judge

    maia, you, opp, root = _setup(usernames, color, tc, source, opponent, opp_elo, elo, model, period)
    spots = [kp for kp in key_positions(root, color, min_games=min_games)
             if kp.node.white_to_move == (you.color == chess.WHITE)][:positions]
    if not spots:
        typer.echo("No key positions where it's your move. Try a lower --min-games.")
        return

    recs = []
    with open_judge(check_judge(judge), maia) as j:
        for i, kp in enumerate(spots, 1):
            board = chess.Board(kp.node.fen)
            moves = candidate_moves(board, you, maia, opp.rating, top=candidates)
            typer.echo(f"[{i}/{len(spots)}] {kp.line_text}  ({kp.node.games} games, {len(moves)} moves to try)")
            show = lambda san: typer.echo(f"  simulating {san} ...", err=True)
            result = compare_moves(board, you, opp, j, moves, games, until_move, seed, show)
            _print_comparison(result, indent="  ")
            best = result.candidates[0]
            if best.clear_gain:
                # Re-check the promising move against your usual moves, with fresh randomness.
                typer.echo(f"  {best.san} looks better. Re-checking with {confirm_games} games and a new seed ...")
                recheck = [(c.move, c.share) for c in result.candidates if c is best or c.share > 0]
                result = compare_moves(board, you, opp, j, recheck, confirm_games, until_move,
                                       (seed or 0) + 1000, show)
                _print_comparison(result, indent="  ")
                verdict = "confirmed ✅" if result.candidates[0].clear_gain else "not confirmed (probably luck)"
                typer.echo(f"  Re-check: {verdict}\n")
            settings = {"games": games, "until_move": until_move, "judge": judge, "seed": seed}
            save_comparison(GameDB(), result, you, opp, kp.line_text, settings, [n.uci for n in kp.line])
            recs.append(Recommendation(kp.line_text, kp.node.games / root.games, result))

    typer.echo("\n=== Summary: best alternative in each position (biggest impact first) ===")
    for r in sorted(recs, key=lambda r: -r.points_per_100):
        best, main = r.best, max(r.comparison.candidates, key=lambda c: c.share)
        where = f"After {r.line} ({r.reach:.0%} of your games):"
        if best is main or best.gain is None or best.gain <= 0:
            typer.echo(f"  {where} keep {main.san}, nothing scored better\n")
            continue
        if best.clear_gain:
            label = "✅ confirmed: better beyond the margin of error, twice"
        else:
            label = "not proven: could be luck, try `compare --games 2000`"
        typer.echo(f"  {where} {best.san} instead of {main.san}\n"
                   f"      {best.gain:+.1%} ± {best.gain_margin:.1%} here = about +{r.points_per_100:.1f} "
                   f"points per 100 games  [{label}]\n")


@app.command()
def openings(
    usernames: Usernames,
    tries: Annotated[list[str] | None, typer.Option("--try", help=(
        "An opening to try: a name and YOUR moves, e.g. --try 'London: d4 Bf4 e3 Nf3 c3'. Repeat for more. "
        "Default: your most-played openings from this position."))] = None,
    color: ColorOpt = "white",
    line: Annotated[str, typer.Option(help="Start after these moves, e.g. 'e4' to try Black defenses vs 1. e4")] = "",
    opponent: OpponentOpt = None,
    opp_elo: OppEloOpt = None,
    elo: EloOpt = None,
    tc: TcOpt = "rapid",
    source: SourceOpt = None,
    period: PeriodOpt = "year",
    games: GamesOpt = 1000,
    until_move: Annotated[int, typer.Option(help="Stop and judge at this move number")] = 30,
    judge: JudgeOpt = "stockfish",
    model: ModelOpt = "5m",
    seed: SeedOpt = 1,
):
    """Which opening should you play? Simulates each one (you stick to its moves) and ranks them."""
    from .judge import open_judge
    from .openings import Opening, compare_openings, fit_to_position, from_history

    board = _start_board(line, None)
    maia, you, opp, _ = _setup(usernames, color, tc, source, opponent, opp_elo, elo, model, period)
    if tries:
        to_try = [Opening.parse(t) for t in tries]
    else:
        played = from_history(open_db(period).games(usernames, color=color, speeds=parse_tc(tc), source=source),
                              you.color, board)
        if not played:
            raise typer.BadParameter("not enough of your games from this position to suggest openings; "
                                     "pass some with --try")
        typer.echo("Your most-played openings from here:")
        for p in played:
            typer.echo(f"  {p.opening.name}: {' '.join(p.opening.moves)}  ({p.games} games, you scored {p.score:.0%})")
        typer.echo()
        to_try = [p.opening for p in played]
    try:
        to_try = [fit_to_position(o, board, you.color) for o in to_try]
    except ValueError as e:
        raise typer.BadParameter(str(e))

    typer.echo(f"From {_describe(board, line, None)}: {len(to_try)} openings, {games} games each")
    with open_judge(check_judge(judge), maia) as j:
        results, usual = compare_openings(board, you, opp, j, to_try, games, until_move, seed,
                                          progress=lambda name: typer.echo(f"  simulating {name} ...", err=True))

    w = max(20, *(len(r.name) for r in results)) + 2
    typer.echo(f"\n{'Opening':<{w}} {'Your score':<14} {'vs. your usual':<16} {'Fully played':>12}")
    for r in results:
        mark = " ✅" if r.gain - r.gain_margin > 0 else ""
        typer.echo(f"{r.name:<{w}} {r.result.score:5.1%} ± {r.result.margin:.1%}   "
                   f"{r.gain:+.1%} ± {r.gain_margin:.1%}   {r.followed:>11.0%}{mark}")
    typer.echo(f"{'(your usual moves)':<{w}} {usual.score:5.1%} ± {usual.margin:.1%}")
    typer.echo("\n✅ = better than how you usually play, beyond the margin of error. 'Fully played' = games "
               "where the opponent's replies let you play every move of the opening.")


@app.command()
def calibrate(
    usernames: Usernames,
    tc: TcOpt = "rapid",
    source: SourceOpt = None,
    period: PeriodOpt = "year",
    model: ModelOpt = "5m",
):
    """How well does Maia predict you? Finds your Maia-equivalent rating."""
    from .calibrate import FEW_POSITIONS, fit_rating, prediction_accuracy
    from .players import load_you
    from .policy.maia3 import Maia3Policy

    db = open_db(period)
    games = db.games(usernames, speeds=parse_tc(tc), source=source)
    if not games:
        typer.secho(db.why_no_games(usernames, None, parse_tc(tc), source), fg="red", err=True)
        raise typer.Exit(1)
    maia = Maia3Policy(model)
    you, _ = load_you(db, usernames, chess.WHITE, parse_tc(tc), source, maia)
    typer.echo(f"Your rating: {you.rating} ({you.rating_note})\n")

    fits = fit_rating(games, usernames, maia)
    best = max(fits, key=lambda f: f.log_likelihood)
    typer.echo(f"How well Maia predicts your moves at each rating ({len(games)} games):")
    for f in fits:
        if f.rating % 200 == 0 or f is best:
            mark = "  ← best fit" if f is best else ""
            typer.echo(f"  {f.rating:>5}   guesses your exact move {f.top1:5.1%}{mark}")

    acc = prediction_accuracy(games, usernames, maia, you.rating)
    if acc:
        typer.echo(f"\nOpening moves (first 12), tested on your newest 20% of games ({acc.positions} moves),"
                   f"\nwith habits learned from the older 80%:")
        typer.echo(f"  Maia alone (at {you.rating}):    {acc.maia.top1:5.1%} ± {acc.maia.margin:.1%} guessed exactly, "
                   f"{acc.maia.top3:.1%} in its top 3")
        typer.echo(f"  Your habits + Maia:      {acc.habits.top1:5.1%} ± {acc.habits.margin:.1%} guessed exactly, "
                   f"{acc.habits.top3:.1%} in its top 3")
        for label, base, personal in acc.by_move:
            typer.echo(f"    {label:<12} {base.top1:5.1%} Maia alone, {personal.top1:5.1%} with your habits "
                       f"({base.positions} moves)")
        if acc.positions < FEW_POSITIONS:
            typer.echo("  That's few moves to test on, so treat these as rough.")

    diff = best.rating - you.rating
    typer.echo(f"\nMaia plays most like you at {best.rating}, {abs(diff)} points "
               f"{'above' if diff >= 0 else 'below'} your {you.rating}.")
    typer.echo("Simulations use your site rating by default. To use the calibrated one instead,"
               f"\nadd --elo {best.rating} (and shift opponents the same way with --opp-elo).")


@app.command()
def backtest(
    usernames: Usernames,
    color: ColorOpt = "white",
    tc: TcOpt = "rapid",
    source: SourceOpt = None,
    period: PeriodOpt = "year",
    elo: EloOpt = None,
    opp_elo: OppEloOpt = None,
    positions: Annotated[int, typer.Option(help="How many of your most-played positions to test")] = 8,
    min_games: Annotated[int, typer.Option(help="Only positions you've reached this often")] = 15,
    games: GamesOpt = 500,
    until_move: Annotated[int, typer.Option(help="Stop and judge at this move number")] = 30,
    judge: JudgeOpt = "stockfish",
    model: ModelOpt = "5m",
    seed: SeedOpt = 1,
):
    """Trust check: simulated score vs your real score in lines you play often."""
    from .calibrate import backtest as run_backtest
    from .judge import open_judge

    maia, you, opp, root = _setup(usernames, color, tc, source, None, opp_elo, elo, model, period)
    with open_judge(check_judge(judge), maia) as j:
        rows = run_backtest(root, you, opp, j, min_games, positions, games, until_move, seed,
                            progress=lambda text: typer.echo(f"  simulating {text} ...", err=True))
    if not rows:
        typer.echo("No positions with enough games. Try a lower --min-games.")
        return

    typer.echo(f"\n{'Line':<34} {'Games':>5}   {'Real score':<13} {'Simulated':<13}")
    for r in rows:
        mark = "✓" if r.agrees else "✗"
        typer.echo(f"{r.line:<34} {r.games:>5}   {r.real:4.0%} ± {r.real_margin:3.0%}    "
                   f"{r.sim.score:4.0%} ± {r.sim.margin:3.0%}   {mark}")
    gap = sum(r.sim.score - r.real for r in rows) / len(rows)
    agree = sum(r.agrees for r in rows)
    typer.echo(f"\n{agree} of {len(rows)} agree within the margin of error (✓). "
               f"On average the simulation is {gap:+.1%} vs your real results.")
    typer.echo("Note: real scores from few games are noisy, so expect rough agreement, not exact.")


@app.command()
def ui(port: Annotated[int, typer.Option(help="Port for the local web app")] = 8501):
    """Open the visual app in your browser."""
    import subprocess
    import sys
    import threading
    import webbrowser
    from pathlib import Path

    app_path = Path(__file__).parent / "ui" / "app.py"
    url = f"http://localhost:{port}"
    typer.echo(f"Starting the app at {url} (Ctrl+C to stop) ...")
    threading.Timer(3, webbrowser.open, [url]).start()  # headless mode doesn't open it for us
    # Headless skips Streamlit's first-run email prompt, so this also works without a terminal.
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(port),
                    "--server.headless", "true", "--server.address", "localhost",
                    "--browser.gatherUsageStats", "false"], check=False)


def _setup(usernames, color, tc, source, opponent, opp_elo, elo, model, period):
    """Load Maia, you and the opponent, and print exactly who plays and at what rating."""
    from .players import load_sides, rating_warning
    from .policy.maia3 import Maia3Policy

    your_color = chess.WHITE if check_color(color) == "white" else chess.BLACK
    maia = Maia3Policy(model)
    try:
        you, opp, root = load_sides(open_db(period), usernames, your_color, parse_tc(tc), source, maia,
                                    opponent, opp_elo, elo)
    except ValueError as e:
        typer.secho(str(e), fg="red", err=True)
        raise typer.Exit(1)

    for label, side in (("You", you), ("Opponent", opp)):
        side_color = chess.COLOR_NAMES[side.color].title()
        typer.echo(f"{label + ' (' + side_color + '):':<18} {side.name} · rating {side.rating} ({side.rating_note})")
        typer.echo(f"{'':<18} plays: {side.style_note}")
    if warning := rating_warning(you, opp, usernames[0]):
        typer.secho(warning, fg="yellow" if warning.startswith("Warning") else None)
    typer.echo()
    return maia, you, opp, root


def _print_comparison(result, indent: str = "") -> None:
    board = result.board
    number = f"{board.fullmove_number}{'.' if board.turn == chess.WHITE else '...'}"
    typer.echo(f"\n{indent}{'Move':<12} {'You play':>8}   {'Your score':<14} {'vs. your usual':<16}")
    for c in result.candidates:
        gain = f"{c.gain:+.1%} ± {c.gain_margin:.1%}" if c.gain is not None else "-"
        mark = " ✅" if c.clear_gain else ""
        typer.echo(f"{indent}{number + ' ' + c.san:<12} {c.share:>8.0%}   "
                   f"{c.result.score:5.1%} ± {c.result.margin:.1%}   {gain}{mark}")
    if result.baseline is not None:
        typer.echo(f"{indent}Your usual moves score {result.baseline:.1%} ± {result.baseline_margin:.1%}. "
                   "✅ = better than your usual, beyond the margin of error.")
    else:
        typer.echo(f"{indent}You haven't reached this position in your games, so there's no 'usual' to compare.")
    typer.echo()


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


def _load_tree(usernames: list[str], color: str, tc: str, source: str | None, period: str) -> Node:
    db = open_db(period)
    games = db.games(usernames, color=color, speeds=parse_tc(tc), source=source)
    if not games:
        typer.secho(db.why_no_games(usernames, color, parse_tc(tc), source), fg="red", err=True)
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
