"""openingsim's visual app. Launch with `openingsim ui`.

Four pages that share one "current position" (st.session_state.line, a list of UCI moves):
  My openings  - your opening tree on a board
  Compare      - simulate your options in the current position
  Sample games - step through simulated games
  Trust check  - rating fit and backtest
"""

from dataclasses import asdict
from datetime import datetime

import chess
import pandas as pd
import streamlit as st

from openingsim.calibrate import backtest, fit_rating, prediction_accuracy
from openingsim.compare import candidate_moves, compare_moves, save_comparison
from openingsim.db import GameDB
from openingsim.judge import MaiaJudge, StockfishJudge
from openingsim.players import load_sides, rating_warning
from openingsim.policy.maia3 import Maia3Policy
from openingsim.tree import Node, build_tree, key_positions, line_text
from openingsim.ui.board import chessboard
from openingsim.ui.charts import (
    VERDICTS,
    arrow,
    backtest_chart,
    candidates_chart,
    rating_fit_chart,
    verdict,
)

st.set_page_config(page_title="openingsim", page_icon="♟️", layout="wide")


# ---- shared state & data ------------------------------------------------------

@st.cache_resource
def maia() -> Maia3Policy:
    return Maia3Policy()


@st.cache_data(ttl=300)
def load_tree(usernames: tuple, color: str, speeds: tuple | None) -> Node | None:
    games = GameDB().games(list(usernames), color=color, speeds=list(speeds) if speeds else None)
    return build_tree(games, color) if games else None


def settings() -> dict:
    """Sidebar settings shared by every page."""
    sb = st.sidebar
    names = sb.text_input("Username(s)", value="ananduri123", help="Comma-separated if you use several")
    color = sb.radio("You play as", ["white", "black"], horizontal=True, key="color")
    tc = sb.selectbox("Time control", ["rapid", "blitz", "bullet", "classical", "all"])
    sb.caption("To download new games: `openingsim fetch chesscom <user>` in a terminal.")
    if sb.button("Reload games"):
        load_tree.clear()
    usernames = tuple(u.strip() for u in names.split(",") if u.strip())
    return {"usernames": usernames, "color": color, "speeds": None if tc == "all" else (tc,),
            "your_color": chess.WHITE if color == "white" else chess.BLACK}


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
    root = load_tree(s["usernames"], s["color"], s["speeds"])
    if root is None:
        st.info("No games stored for these settings. Download them first, e.g. "
                "`openingsim fetch chesscom ananduri123 --tc rapid`.")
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
def sides(usernames, your_color, speeds, opponent, opp_elo, elo):
    return load_sides(GameDB(), list(usernames), your_color, list(speeds) if speeds else None, None,
                      maia(), opponent, opp_elo, elo)


def compare_page():
    s = settings()
    st.title("Compare my options")
    breadcrumbs()
    board = current_board()
    run = st.session_state.get("run")
    showing = run if run and run["result"]["fen"] == board.fen() else None
    left, right = st.columns([1.05, 1], gap="large")

    with right:
        mode = st.radio("Opponent", ["My real opponents", "A specific player", "A typical player (Maia)"],
                        help="Real opponents = the moves people actually played against you.")
        opponent = {"My real opponents": None, "A typical player (Maia)": "maia"}.get(mode)
        if mode == "A specific player":
            opponent = st.text_input("Their username", placeholder="e.g. mihburkov") or None
            st.caption("Download their games first: `openingsim fetch lichess <user> --tc rapid`.")
        c1, c2 = st.columns(2)
        elo = c1.number_input("Your rating (blank = from your games)", value=None, step=50)
        opp_elo = c2.number_input("Their rating (blank = from games)", value=None, step=50)
        games = st.select_slider("Games per move", [250, 500, 1000, 2000], value=1000,
                                 help="More games = smaller margin of error, but slower (~25s per 1000).")
        judge_name = st.radio("Judge for unfinished games", ["stockfish", "maia"], horizontal=True)

        if mode == "A specific player" and not opponent:
            st.stop()
        try:
            you, opp, _ = sides(s["usernames"], s["your_color"], s["speeds"], opponent,
                                int(opp_elo) if opp_elo else None, int(elo) if elo else None)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        for label, side in (("You", you), ("Opponent", opp)):
            st.markdown(f"**{label}:** {side.name} · rating **{side.rating}** ({side.rating_note})  \n"
                        f"plays: {side.style_note}")
        if warning := rating_warning(you, opp, s["usernames"][0]):
            (st.warning if warning.startswith("Warning") else st.info)(warning)

        if board.turn != you.color:
            st.info("It's your opponent's move here. Drag their reply on the board to get to your move.")
        elif st.button("Run simulation", type="primary"):
            moves = candidate_moves(board, you, maia(), opp.rating)
            with st.status(f"Simulating {len(moves)} moves × {games} games ...", expanded=True) as status:
                judge = StockfishJudge() if judge_name == "stockfish" else MaiaJudge(maia())
                try:
                    result = compare_moves(board, you, opp, judge, moves, games, seed=1,
                                           progress=lambda san: status.write(f"simulating {san} ..."))
                finally:
                    judge.close()
                settings_ = {"games": games, "until_move": 30, "judge": judge_name, "seed": 1}
                run_id = save_comparison(GameDB(), result, you, opp, line_text_of(line()) or "start position",
                                         settings_, line())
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
    past_runs()


def line_text_of(moves: list[str]) -> str:
    board, nodes = chess.Board(), []
    for uci in moves:
        move = chess.Move.from_uci(uci)
        nodes.append(Node(ply=board.ply() + 1, fen="", san=board.san(move), uci=uci))
        board.push(move)
    return line_text(nodes) if nodes else ""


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
    if st.button("Watch sample games →"):
        st.switch_page(PAGES["samples"])


def past_runs() -> None:
    runs = GameDB().runs(kind="compare", limit=30)
    if not runs:
        return
    with st.expander(f"Past runs ({len(runs)})"):
        for r in runs:
            when = datetime.fromtimestamp(r["created_at"] / 1000)
            if st.button(f"{when:%b %d %H:%M} · {r['title']}", key=f"run{r['id']}", type="tertiary"):
                st.session_state.run = r
                if r["params"].get("moves") is not None:
                    set_line(r["params"]["moves"])
                st.rerun()


# ---- page 3: sample games -----------------------------------------------------

def samples_page():
    s = settings()
    st.title("Sample games")
    run = st.session_state.get("run") or next(iter(GameDB().runs(kind="compare", limit=1)), None)
    if not run:
        st.info("Run a comparison first (Compare page); its sample games show up here.")
        return
    st.caption(run["title"])
    cands = run["result"]["candidates"]
    c1, c2 = st.columns([2, 1])
    pick = c1.radio("Move", [c["san"] for c in cands], horizontal=True)
    cand = next(c for c in cands if c["san"] == pick)
    number = c2.selectbox("Game", range(1, len(cand["samples"]) + 1), format_func=lambda i: f"Game {i}")
    game = cand["samples"][number - 1]

    start = chess.Board(run["result"]["fen"])
    start.push_uci(cand["uci"])
    total = len(game["moves"])
    key = f"ply-{run['id']}-{pick}-{number}"
    st.session_state.setdefault(key, 0)
    nav = st.container(horizontal=True)
    if nav.button("◀◀"):
        st.session_state[key] = 0
    if nav.button("◀"):
        st.session_state[key] = max(0, st.session_state[key] - 1)
    if nav.button("▶"):
        st.session_state[key] = min(total, st.session_state[key] + 1)
    if nav.button("▶▶"):
        st.session_state[key] = total
    ply = st.slider("Move", 0, total, key=key)

    board = start.copy()
    for uci in game["moves"][:ply]:
        board.push_uci(uci)
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        chessboard(board, flipped=s["color"] == "black", draggable=False, key="sample-board")
    with right:
        if game["end"] == "move limit":
            ended = (f"stopped at move {run['params']['until_move']} and judged by {run['params']['judge']}: "
                     f"your expected score **{game['score']:.0%}**")
        else:
            ended = f"{game['end']}, " + {1.0: "you won", 0.0: "you lost"}.get(game["score"], "draw")
        st.markdown(f"**How it ended:** {ended}")
        first = chess.Board(run["result"]["fen"])
        moves = [chess.Move.from_uci(u) for u in [cand["uci"], *game["moves"]]]
        st.markdown(first.variation_san(moves))


# ---- page 4: trust check ------------------------------------------------------

def trust_page():
    s = settings()
    st.title("Trust check")
    db = GameDB()
    names = list(s["usernames"])
    speeds = list(s["speeds"]) if s["speeds"] else None

    st.subheader("How well does Maia predict you?")
    saved = _latest(db, "calibrate", names, None)
    if st.button("Run rating fit (~30 seconds)"):
        with st.spinner("Testing Maia at each rating on your moves ..."):
            games = db.games(names, speeds=speeds)
            you, _, _ = sides(s["usernames"], chess.WHITE, s["speeds"], None, None, None)
            fits = fit_rating(games, names, maia())
            acc = prediction_accuracy(games, names, maia(), you.rating)
            result = {"fits": [asdict(f) for f in fits], "accuracy": asdict(acc) if acc else None,
                      "rating": you.rating, "rating_note": you.rating_note}
            db.save_run("calibrate", f"{names[0]} rating fit", {"usernames": names}, result)
            saved = result
    if saved:
        best = max(saved["fits"], key=lambda f: f["log_likelihood"])["rating"]
        st.altair_chart(rating_fit_chart(saved["fits"], best, saved["rating"]), width="stretch")
        st.markdown(f"Maia plays most like you at **{best}**. Your site rating is **{saved['rating']}** "
                    f"({saved['rating_note']}). Simulations use your site rating unless you enter "
                    f"another one on the Compare page.")
        if acc := saved["accuracy"]:
            c1, c2 = st.columns(2)
            c1.metric("Maia alone guesses your opening move", f"{acc['maia']['top1']:.0%}")
            c2.metric("With your habits", f"{acc['habits']['top1']:.0%}",
                      delta=f"{acc['habits']['top1'] - acc['maia']['top1']:+.0%}")
            st.caption(f"Tested on your newest 20% of games ({acc['positions']} opening moves); "
                       "habits learned from the older 80%.")

    st.subheader(f"Simulated vs real results ({s['color']})")
    saved = _latest(db, "backtest", names, s["color"])
    if st.button("Run backtest (~1–2 minutes)"):
        you, opp, root = sides(s["usernames"], s["your_color"], s["speeds"], None, None, None)
        with st.status("Simulating your most-played lines ...", expanded=True) as status:
            judge = StockfishJudge()
            try:
                rows = backtest(root, you, opp, judge, min_games=10, games=500, seed=1,
                                progress=lambda text: status.write(f"simulating {text} ..."))
            finally:
                judge.close()
            status.update(label="Done", state="complete")
        result = {"rows": [asdict(r) | {"agrees": r.agrees} for r in rows]}
        db.save_run("backtest", f"{names[0]} {s['color']} backtest", {"usernames": names, "color": s["color"]}, result)
        saved = result
    if saved and saved["rows"]:
        rows = saved["rows"]
        st.altair_chart(backtest_chart(rows), width="stretch")
        agree = sum(r["agrees"] for r in rows)
        st.markdown(f"**{agree} of {len(rows)}** lines agree within the margin of error. Real scores from "
                    "few games are noisy (wide blue ranges), so look for rough agreement.")
        st.dataframe(pd.DataFrame([{
            "Line": r["line"], "Games": r["games"],
            "Real": f"{r['real']:.0%} ± {r['real_margin']:.0%}",
            "Simulated": f"{r['sim']['score']:.0%} ± {r['sim']['margin']:.0%}",
            "Agree?": "yes" if r["agrees"] else "no",
        } for r in rows]), hide_index=True)


def _latest(db: GameDB, kind: str, usernames: list[str], color: str | None) -> dict | None:
    for r in db.runs(kind=kind, limit=20):
        if r["params"].get("usernames") == usernames and r["params"].get("color") == color:
            return r["result"]
    return None


# ---- navigation -----------------------------------------------------------------

PAGES = {
    "openings": st.Page(openings_page, title="My openings", icon=":material/account_tree:", default=True),
    "compare": st.Page(compare_page, title="Compare", icon=":material/compare_arrows:"),
    "samples": st.Page(samples_page, title="Sample games", icon=":material/play_circle:"),
    "trust": st.Page(trust_page, title="Trust check", icon=":material/verified:"),
}
st.navigation(list(PAGES.values())).run()
