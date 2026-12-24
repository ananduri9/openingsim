"""openingsim's visual app. Launch with `openingsim ui`.

Pages share one "current position" (st.session_state.line, a list of UCI moves):
  My openings  - your opening tree on a board
  Compare      - simulate your options (next move) in the current position
  Try openings - simulate whole openings (a series of your moves) against the opponent
  Moves to fix - moves you play regularly that Stockfish says cost you
  Accuracy     - how well the app predicts your moves
"""

import inspect
from dataclasses import asdict
from datetime import datetime

import chess
import pandas as pd
import streamlit as st

from openingsim.calibrate import FEW_POSITIONS, prediction_accuracy
from openingsim.compare import candidate_moves, compare_moves, save_comparison
from openingsim.db import GameDB, period_start
from openingsim.judge import EngineMissing, StockfishJudge, open_judge
from openingsim.mistakes import MIN_TIMES, SCAN_DEPTH, scan
from openingsim.openings import Opening, compare_openings, fit_to_position, from_history
from openingsim.players import load_sides, load_you, rating_warning
from openingsim.policy.maia3 import Maia3Policy
from openingsim.popular import popular_openings
from openingsim.tree import Node, build_tree, key_positions
from openingsim.ui.board import chessboard
from openingsim.ui.charts import (
    VERDICTS,
    arrow,
    candidates_chart,
    verdict,
)

st.set_page_config(page_title="openingsim", page_icon="♟️", layout="wide")


# ---- shared state & data ------------------------------------------------------

@st.cache_resource
def maia() -> Maia3Policy:
    return Maia3Policy()


@st.cache_data(ttl=300)
def load_games(usernames: tuple, color: str | None, speeds: tuple | None, period: str) -> list:
    return GameDB(since_ms=period_start(period)).games(list(usernames), color=color, speeds=list(speeds) if speeds else None)


@st.cache_data(ttl=300)
def load_tree(usernames: tuple, color: str, speeds: tuple | None, period: str) -> Node | None:
    games = load_games(usernames, color, speeds, period)
    return build_tree(games, color) if games else None


PERIOD_NAMES = {"year": "Last year", "2years": "Last 2 years", "all": "All time"}


def draw_settings() -> None:
    """Sidebar settings shared by every page. Drawn once by the main script, not by each page:
    Streamlit forgets a page's own inputs when you leave it."""
    sb = st.sidebar
    if "usernames" not in st.session_state:
        st.session_state.usernames = GameDB().setting("usernames")
    names = sb.text_input("Username(s)", key="usernames", placeholder="your Chess.com or Lichess name",
                          help="Comma-separated if you use several")
    if names != GameDB().setting("usernames"):
        GameDB().save_setting("usernames", names)  # remembered next time you open the app
    color = sb.radio("You play as", ["white", "black"], horizontal=True, key="color")
    tc = sb.selectbox("Time control", ["rapid", "blitz", "bullet", "classical", "all"], key="tc")
    period = sb.selectbox("Games from", list(PERIOD_NAMES), format_func=PERIOD_NAMES.get, key="period")
    sb.caption("To download new games: `openingsim fetch chesscom <user>` in a terminal. "
               "It gets the last year; add `--all-time` for everything.")
    if sb.button("Reload games"):
        st.cache_data.clear()  # games, trees and suggestions
        sides.clear()
        st.session_state.pop("mistakes", None)
    usernames = tuple(u.strip() for u in names.split(",") if u.strip())
    st.session_state.settings = {
        "usernames": usernames, "color": color, "speeds": None if tc == "all" else (tc,), "period": period,
        "your_color": chess.WHITE if color == "white" else chess.BLACK}


def settings() -> dict:
    return st.session_state.settings


def no_games(s: dict, color: str | None) -> None:
    st.info(GameDB(since_ms=period_start(s["period"])).why_no_games(list(s["usernames"]), color, s["speeds"]))


def line() -> list[str]:
    return st.session_state.setdefault("line", [])


def set_line(moves: list[str]) -> None:
    st.session_state.line = list(moves)


def current_board() -> chess.Board:
    board = chess.Board()
    for uci in line():
        board.push_uci(uci)
    return board


def node_at(root: Node | None, moves: list[str]) -> Node | None:
    node = root
    for uci in moves:
        node = node.children.get(uci) if node else None
    return node


def breadcrumbs() -> None:
    """The current line as clickable moves, plus back / start buttons."""
    board, labels = chess.Board(), []
    for uci in line():
        move = chess.Move.from_uci(uci)
        number = f"{board.fullmove_number}." if board.turn == chess.WHITE else f"{board.fullmove_number}..."
        labels.append(f"{number} {board.san(move)}")
        board.push(move)
    row = st.container(horizontal=True)
    if row.button("⟲ Start", type="tertiary"):
        set_line([])
        st.rerun()
    if row.button("◀ Back", type="tertiary", disabled=not line()):
        set_line(line()[:-1])
        st.rerun()
    for i, label in enumerate(labels):
        if row.button(label, key=f"crumb{i}", type="secondary" if i == len(labels) - 1 else "tertiary"):
            set_line(line()[: i + 1])
            st.rerun()


def board_with_moves(board: chess.Board, arrows, flipped: bool, key: str) -> None:
    """Board where dragging a piece plays the move and updates the current line."""
    move = chessboard(board, arrows, flipped=flipped, key=key)
    if move:
        set_line(line() + [move.uci()])
        st.rerun()


# ---- page 1: my openings ------------------------------------------------------

def openings_page():
    s = settings()
    st.title("My openings")
    root = load_tree(s["usernames"], s["color"], s["speeds"], s["period"])
    if root is None:
        no_games(s, s["color"])
        return

    breadcrumbs()
    board = current_board()
    node = node_at(root, line())
    left, right = st.columns([1.05, 1], gap="large")

    with right:
        your_move = board.turn == s["your_color"]
        st.markdown(f"**{'Your' if your_move else 'Opponent'} move** · "
                    + (f"{node.games} of your games reached this position, you scored **{node.score:.0%}** "
                       f"(your average: {root.score:.0%})" if node else "you've never reached this position"))
        children = node.sorted_children() if node else []
        if children:
            df = pd.DataFrame([{
                "Move": c.label, "Games": c.games, "Played": c.games / node.games, "Your score": c.score,
                "W / D / L": f"{c.wins} / {c.draws} / {c.losses}",
                "vs. your average": VERDICTS[verdict(c.score - root.score, c.margin)],
            } for c in children])
            picked = st.dataframe(
                df, hide_index=True, on_select="rerun", selection_mode="single-row", key=f"moves-{len(line())}",
                column_config={
                    "Played": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                    "Your score": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                })
            st.caption("Click a row (or drag a piece) to play the move. Arrow colors: your score after the "
                       "move vs your average, beyond the margin of error: blue better, gray about the "
                       "same, red worse.")
            if picked.selection.rows:
                set_line(line() + [children[picked.selection.rows[0]].uci])
                st.rerun()
        if your_move and st.button("Compare my options here →", type="primary"):
            st.switch_page(PAGES["compare"])

    with left:
        arrows = [arrow(c.uci, verdict(c.score - root.score, c.margin)) for c in children[:5]]
        board_with_moves(board, arrows, flipped=s["color"] == "black", key="openings-board")

    with st.expander("Key positions: weak spots and branching points"):
        for i, kp in enumerate(key_positions(root, s["color"], min_games=8)[:12]):
            label = f"{kp.line_text} · {kp.node.games} games, {kp.node.score:.0%} · {'; '.join(kp.reasons)}"
            if st.button(label, key=f"kp{i}", type="tertiary"):
                set_line([n.uci for n in kp.line])
                st.rerun()


# ---- page 2: compare -----------------------------------------------------------

@st.cache_resource(max_entries=8)
def sides(usernames, your_color, speeds, period, opponent, opp_elo, elo):
    return load_sides(GameDB(since_ms=period_start(period)), list(usernames), your_color, list(speeds) if speeds else None, None,
                      maia(), opponent, opp_elo, elo)


def matchup_controls(s: dict, games_label: str):
    """Opponent, ratings, games and judge pickers + who plays at what rating. Returns
    (you, opponent, games, judge name); stops the page if the opponent can't be loaded."""
    mode = st.radio("Opponent", ["My real opponents", "A specific player", "A typical player (Maia)"],
                    help="Real opponents = the moves people actually played against you.")
    opponent = {"My real opponents": None, "A typical player (Maia)": "maia"}.get(mode)
    if mode == "A specific player":
        opponent = st.text_input("Their username", placeholder="e.g. mihburkov") or None
        st.caption("Download their games first: `openingsim fetch lichess <user> --tc rapid`.")
    c1, c2 = st.columns(2)
    elo = c1.number_input("Your rating (blank = from your games)", value=None, step=50)
    opp_elo = c2.number_input("Their rating (blank = from games)", value=None, step=50)
    games = st.select_slider(games_label, [250, 500, 1000, 2000], value=1000,
                             help="More games = smaller margin of error, but slower (~25s per 1000).")
    judge_name = st.radio("Judge for unfinished games", ["stockfish", "maia"], horizontal=True)

    if mode == "A specific player" and not opponent:
        st.stop()
    try:
        you, opp, _ = sides(s["usernames"], s["your_color"], s["speeds"], s["period"], opponent,
                            int(opp_elo) if opp_elo else None, int(elo) if elo else None)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    for label, side in (("You", you), ("Opponent", opp)):
        st.markdown(f"**{label}:** {side.name} · rating **{side.rating}** ({side.rating_note})  \n"
                    f"plays: {side.style_note}")
    if warning := rating_warning(you, opp, s["usernames"][0]):
        (st.warning if warning.startswith("Warning") else st.info)(warning)
    return you, opp, games, judge_name


def compare_page():
    s = settings()
    st.title("Compare my options")
    breadcrumbs()
    board = current_board()
    run = st.session_state.get("run")
    showing = run if run and run["result"]["fen"] == board.fen() else None
    left, right = st.columns([1.05, 1], gap="large")

    with right:
        you, opp, games, judge_name = matchup_controls(s, "Games per move")
        if board.turn != you.color:
            st.info("It's your opponent's move here. Drag their reply on the board to get to your move.")
        elif st.button("Run simulation", type="primary"):
            moves = candidate_moves(board, you, maia(), opp.rating)
            with st.status(f"Simulating {len(moves)} moves × {games} games ...", expanded=True) as status:
                with open_judge(judge_name, maia()) as judge:
                    result = compare_moves(board, you, opp, judge, moves, games, seed=1,
                                           progress=lambda san: status.write(f"simulating {san} ..."))
                settings_ = {"games": games, "until_move": 30, "judge": judge_name, "seed": 1}
                text = chess.Board().variation_san(board.move_stack) or "start position"
                run_id = save_comparison(GameDB(), result, you, opp, text, settings_, line())
                status.update(label="Done", state="complete")
            st.session_state.run = GameDB().run(run_id)
            st.rerun()

    with left:
        arrows = []
        if showing:
            arrows = [arrow(c["uci"], verdict(c["gain"], c["gain_margin"])) for c in showing["result"]["candidates"]]
        board_with_moves(board, arrows, flipped=s["color"] == "black", key="compare-board")

    if showing:
        show_run(showing)
    past_runs("compare", "run")


def show_run(run: dict) -> None:
    res, params = run["result"], run["params"]
    st.subheader("Results")
    st.caption(f"{run['title']} · {params['games']} games per move · judged by {params['judge']} · "
               f"{datetime.fromtimestamp(run['created_at'] / 1000):%b %d %H:%M}")
    st.altair_chart(candidates_chart(res["candidates"], res["baseline"]), width="stretch")
    df = pd.DataFrame([{
        "Move": c["san"], "You play": c["share"],
        "Your score": f"{c['score']:.1%} ± {c['margin']:.1%}",
        "vs. your usual": f"{c['gain']:+.1%} ± {c['gain_margin']:.1%}" if c["gain"] is not None else "-",
        "Verdict": VERDICTS[verdict(c["gain"], c["gain_margin"])],
        "W / D / L": f"{c['win']:.0%} / {c['draw']:.0%} / {c['loss']:.0%}",
    } for c in res["candidates"]])
    st.dataframe(df, hide_index=True, column_config={
        "You play": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
    if res["baseline"] is not None:
        st.markdown(f"Your usual moves score **{res['baseline']:.1%} ± {res['baseline_margin']:.1%}**. "
                    "A move is only *better* if it beats that by more than the margin of error; "
                    "with 1000 games, differences under ~3% are usually luck.")


def past_runs(kind: str, state_key: str) -> None:
    """Saved runs of this kind; clicking one shows it again (and jumps to its position)."""
    runs = GameDB().runs(kind=kind, limit=30)
    if not runs:
        return
    with st.expander(f"Past runs ({len(runs)})"):
        for r in runs:
            when = datetime.fromtimestamp(r["created_at"] / 1000)
            if st.button(f"{when:%b %d %H:%M} · {r['title']}", key=f"run{r['id']}", type="tertiary"):
                st.session_state[state_key] = r
                if r["params"].get("moves") is not None:
                    set_line(r["params"]["moves"])
                st.rerun()


# ---- page 3: try whole openings -------------------------------------------------

@st.cache_data(ttl=300)
def suggested_openings(usernames: tuple, color: str, speeds: tuple | None, period: str,
                       moves: tuple) -> tuple[dict[str, str], bool]:
    """Your most-played openings from this position, as {"name: moves": chip label}, and whether
    we had to look at older games than `period` to find any."""
    start = chess.Board()
    for uci in moves:
        start.push_uci(uci)
    side = chess.WHITE if color == "white" else chess.BLACK
    for games_from in dict.fromkeys((period, "all")):
        played = from_history(load_games(usernames, color, speeds, games_from), side, start)
        if played:
            break
    return {opening_text(p.opening): f"{p.opening.name} · {p.games} games, scored {p.score:.0%}"
            for p in played}, bool(played) and games_from != period


def opening_text(opening: Opening) -> str:
    return f"{opening.name}: {' '.join(opening.moves)}"


# Newer Streamlit versions cut long rows of chips off unless told to wrap; older ones lack the option.
WRAP = {"wrap": True} if "wrap" in inspect.signature(st.pills).parameters else {}


def chips(title: str, options: dict[str, str], key: str, default: list[str]) -> list[str]:
    """Clickable chips ({value: label}). Remembers what's picked when you visit another page."""
    memory = st.session_state.setdefault("chips", {})
    if key not in st.session_state:
        st.session_state[key] = [v for v in memory.get(key, default) if v in options]
    memory[key] = st.pills(title, list(options), format_func=options.get, selection_mode="multi", key=key,
                           **WRAP)
    return memory[key]


def pick_openings(s: dict, board: chess.Board) -> list[Opening]:
    """Choose what to simulate: your own openings, popular ones, or anything you type."""
    here = f"{s['usernames']}-{s['color']}-{s['speeds']}-{s['period']}-{'.'.join(line())}"
    side = s["your_color"]
    picked = []

    mine, older = suggested_openings(s["usernames"], s["color"], s["speeds"], s["period"], tuple(line()))
    if mine:
        picked += chips("From your games" + (" (older ones: too few in the chosen period)" if older else ""),
                        mine, f"mine-{here}", default=list(mine)[:3])
    else:
        st.caption("You haven't played any opening 5+ times from this position, so pick from the popular ones.")

    known = {frozenset(Opening.parse(text).moves) for text in mine}
    popular = {opening_text(o): o.name for o in popular_openings(board, side)
               if frozenset(o.moves) not in known}
    if popular:
        picked += chips("Popular openings", popular, f"popular-{here}", default=[])

    added = st.session_state.setdefault("added_openings", {}).setdefault(here, {})
    if added:
        picked += chips("Added by you", added, f"added-{here}", default=list(added))

    def add() -> None:
        text = st.session_state["new-opening"].strip()
        st.session_state.pop("add-error", None)
        if not text:
            return
        try:
            opening = fit_to_position(Opening.parse(text), board, side)
        except ValueError as e:
            st.session_state["add-error"] = (here, str(e))
            return
        value = opening_text(opening)
        added[value] = opening.name
        key = f"added-{here}"
        st.session_state[key] = list(dict.fromkeys([*st.session_state.get(key, []), value]))
        st.session_state["new-opening"] = ""

    row = st.container(horizontal=True, vertical_alignment="bottom")
    row.text_input("Add your own (name, colon, your moves)", key="new-opening", on_change=add,
                   placeholder="e.g. London: d4 Bf4 e3 Nf3 c3")
    row.button("Add")  # clicking it leaves the text box, which adds the opening
    failed_at, message = st.session_state.get("add-error", (None, ""))
    if failed_at == here:
        st.error(message)

    openings = [Opening.parse(text) for text in dict.fromkeys(picked)]
    if openings:
        st.caption("Your moves in each: " + " · ".join(f"**{o.name}** {' '.join(o.moves)}" for o in openings))
    return openings


def try_openings_page():
    s = settings()
    st.title("Try whole openings")
    st.caption("Each opening is a list of *your* moves. In every simulated game you play them in order "
               "while they're legal; your opponent replies the way they really do, then both of you play "
               "as usual. Starts from the position on the board (e.g. after 1. e4 to try Black defenses).")
    breadcrumbs()
    board = current_board()
    run = st.session_state.get("openings_run")
    left, right = st.columns([1.05, 1], gap="large")

    with right:
        to_try = pick_openings(s, board)
        you, opp, games, judge_name = matchup_controls(s, "Games per opening")
        label = f"Run simulation ({len(to_try)} openings + your usual moves)" if to_try else "Pick an opening to run"
        if st.button(label, type="primary", disabled=not to_try):
            with st.status(f"Simulating {len(to_try) + 1} × {games} games ...", expanded=True) as status:
                with open_judge(judge_name, maia()) as judge:
                    results, usual = compare_openings(board, you, opp, judge, to_try, games, seed=1,
                                                      progress=lambda n: status.write(f"simulating {n} ..."))
                status.update(label="Done", state="complete")
            start = chess.Board().variation_san(board.move_stack) or "start position"
            title = f"{you.name} ({s['color'].title()}) · from {start} · vs {opp.name}"
            params = {"games": games, "judge": judge_name, "moves": line(), "you": you.name, "opponent": opp.name}
            result = {"usual": asdict(usual), "openings": [asdict(r) for r in results]}
            run_id = GameDB().save_run("openings", title, params, result)
            st.session_state.openings_run = GameDB().run(run_id)
            st.rerun()

    with left:
        board_with_moves(board, [], flipped=s["color"] == "black", key="openings-try-board")

    if run:
        show_openings_run(run)
    past_runs("openings", "openings_run")


def show_openings_run(run: dict) -> None:
    res, usual = run["result"], run["result"]["usual"]
    st.subheader("Results")
    st.caption(f"{run['title']} · {run['params']['games']} games per opening · judged by "
               f"{run['params']['judge']} · {datetime.fromtimestamp(run['created_at'] / 1000):%b %d %H:%M}")
    rows = [{"san": r["name"], **r["result"], "gain": r["gain"], "gain_margin": r["gain_margin"]}
            for r in res["openings"]]
    st.altair_chart(candidates_chart(rows, usual["score"]), width="stretch")
    st.dataframe(pd.DataFrame([{
        "Opening": r["name"], "Your moves": " ".join(r["moves"]),
        "Your score": f"{r['result']['score']:.1%} ± {r['result']['margin']:.1%}",
        "vs. your usual": f"{r['gain']:+.1%} ± {r['gain_margin']:.1%}",
        "Verdict": VERDICTS[verdict(r["gain"], r["gain_margin"])],
        "Fully played": r["followed"],
        "W / D / L": f"{r['result']['win']:.0%} / {r['result']['draw']:.0%} / {r['result']['loss']:.0%}",
    } for r in res["openings"]]), hide_index=True, column_config={
        "Fully played": st.column_config.ProgressColumn(
            format="percent", min_value=0, max_value=1,
            help="Games where the opponent's replies let you play every move of the opening")})
    st.markdown(f"Playing as you usually do scores **{usual['score']:.1%} ± {usual['margin']:.1%}** "
                "(dashed line). An opening is only *better* if it beats that by more than the margin of error.")


# ---- page 4: moves to fix --------------------------------------------------------

def mistakes_page():
    s = settings()
    st.title("Moves to fix")
    st.caption("Opening moves you play again and again that cost you win chance, compared with the best move. "
               "Most important first: cost × how often you play it, with earlier moves counting more.")
    root = load_tree(s["usernames"], s["color"], s["speeds"], s["period"])
    if root is None:
        no_games(s, s["color"])
        return

    scanned_for = (s["usernames"], s["color"], s["speeds"], s["period"])
    if st.button(f"Check my openings ({root.games} games)", type="primary"):
        try:
            with st.spinner("Stockfish is checking your regular moves ..."):
                # Keep every cost, so the filters below work without checking again.
                found = scan(root, s["color"], lambda: StockfishJudge(SCAN_DEPTH), min_cost=0.001)
        except EngineMissing as e:
            st.error(str(e))
            return
        st.session_state.mistakes = (scanned_for, found)
    saved_for, found = st.session_state.get("mistakes", (None, []))
    if saved_for != scanned_for:
        return

    c1, c2 = st.columns(2)
    min_cost = c1.slider("Hide moves that cost less than (points of win chance)", 1, 20, 3)
    min_times = c2.slider("Hide moves played fewer times than", MIN_TIMES, 50, MIN_TIMES)
    shown = [m for m in found if m.cost * 100 >= min_cost and m.habit.times >= min_times]
    if not shown:
        st.success("None of your regular opening moves cost that much. Lower the filters to see smaller ones.")
        return

    st.dataframe(pd.DataFrame([{
        "Position": m.habit.line_text, "You play": m.habit.san, "Better": m.best_san,
        "Win chance lost": m.cost * 100, "Times played": f"{m.habit.times} of {m.habit.visits}",
        "Your real score after it": f"{m.habit.played.score:.0%} ± {m.habit.played.margin:.0%}",
    } for m in shown]), hide_index=True, column_config={
        "Win chance lost": st.column_config.NumberColumn(format="%.0f points")})
    st.caption(f"Your average score is {root.score:.0%}. Cost comes from Stockfish; your real score is there "
               "for context, and is noisy when you've only played a move a few times.")

    pick = st.selectbox("Show on the board", range(len(shown)),
                        format_func=lambda i: f"{shown[i].habit.line_text}: {shown[i].best_san} "
                                              f"instead of {shown[i].habit.san}")
    m = shown[pick]
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        chessboard(chess.Board(m.habit.fen), [arrow(m.habit.move, "worse"), arrow(m.best, "better")],
                   flipped=s["color"] == "black", draggable=False, key="mistakes-board")
    with right:
        st.markdown(f"**Red:** {m.habit.san}, your usual move. **Blue:** {m.best_san}, Stockfish's choice.")
        st.markdown("Stockfish picks the *best* move, which isn't always the easiest to play. "
                    "Compare simulates both at your level.")
        if st.button("Compare my options here →", type="primary"):
            set_line(m.habit.line)
            st.switch_page(PAGES["compare"])


# ---- page 5: accuracy -------------------------------------------------------------

@st.cache_data(ttl=3600, show_spinner="Predicting your moves ...")
def accuracy(usernames: tuple, speeds: tuple | None, period: str):
    db = GameDB(since_ms=period_start(period))
    you, _ = load_you(db, list(usernames), chess.WHITE, list(speeds) if speeds else None, None, maia())
    games = load_games(usernames, None, speeds, period)
    return you.rating, prediction_accuracy(games, list(usernames), maia(), you.rating)


def accuracy_page():
    s = settings()
    st.title("Accuracy")
    st.caption("How well does the app predict *your* opening moves? It learns your habits from your older "
               "games, then guesses each move in your newest ones, which it hasn't seen. "
               "Covers your first 12 moves, as both colors.")
    if not load_games(s["usernames"], None, s["speeds"], s["period"]):
        no_games(s, None)
        return
    rating, acc = accuracy(s["usernames"], s["speeds"], s["period"])
    if acc is None:
        st.info("Not enough games to test on. Choose a longer period or download more.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Guesses your exact move", f"{acc.habits.top1:.0%}",
              f"{(acc.habits.top1 - acc.maia.top1) * 100:+.0f} points vs Maia alone")
    c2.metric("Your move is in its top 3", f"{acc.habits.top3:.0%}",
              f"{(acc.habits.top3 - acc.maia.top3) * 100:+.0f} points vs Maia alone")
    c3.metric("Moves tested", f"{acc.positions:,}")
    st.markdown(f"Learned from **{acc.train_games}** games, tested on the newest **{acc.test_games}**. "
                f"*Maia alone* is a typical player rated {rating}, without your habits.")
    if acc.positions < FEW_POSITIONS:
        st.warning("That's few moves to test on, so treat these numbers as rough.")
    rows = [*acc.by_move, ("All", acc.maia, acc.habits)]
    st.dataframe(pd.DataFrame([{
        "Part of the game": label, "Moves tested": personal.positions,
        "Your habits + Maia": f"{personal.top1:.0%} ± {personal.margin:.0%}",
        "Maia alone": f"{base.top1:.0%} ± {base.margin:.0%}",
        "Top 3 (habits + Maia)": f"{personal.top3:.0%}",
    } for label, base, personal in rows]), hide_index=True)
    st.caption("People don't always play the same move in the same position, so 100% isn't possible.")


# ---- navigation -----------------------------------------------------------------

PAGES = {
    "openings": st.Page(openings_page, title="My openings", icon=":material/account_tree:", default=True),
    "compare": st.Page(compare_page, title="Compare", icon=":material/compare_arrows:"),
    "openings_try": st.Page(try_openings_page, title="Try openings", icon=":material/route:"),
    "mistakes": st.Page(mistakes_page, title="Moves to fix", icon=":material/build:"),
    "accuracy": st.Page(accuracy_page, title="Accuracy", icon=":material/target:"),
}
page = st.navigation(list(PAGES.values()))
draw_settings()
if settings()["usernames"]:
    page.run()
else:
    st.title("Welcome to openingsim")
    st.info("Enter your username in the sidebar to start. If you haven't downloaded your games yet, "
            "run `openingsim fetch chesscom <user>` (or `lichess`) in a terminal first.")
