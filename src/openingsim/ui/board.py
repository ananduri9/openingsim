"""A chessboard for Streamlit: drag pieces to make moves; arrows show ideas.

python-chess draws the board (squares, coordinates, arrows) as SVG; a little plain
JavaScript places the pieces on top and lets you drag them. When a piece is dropped,
the move goes back to Python, which checks it's legal. No external JS libraries.
"""

import chess
import chess.svg
import streamlit as st

MARGIN = 15 / 390  # chess.svg's coordinate margin, as a share of the board's width

JS = r"""
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  parentElement.querySelectorAll(".board").forEach((n) => n.remove());  // redraw cleanly
  const root = document.createElement("div");
  root.className = "board";
  root.innerHTML = data.svg;
  parentElement.appendChild(root);

  const files = "abcdefgh";
  const flip = data.orientation === "black";
  const m = data.margin;                 // margin share on each side
  const cell = (1 - 2 * m) / 8;          // one square, as a share of the width
  const toScreen = (sq) => {             // "e4" -> [column, row] counted from the top-left
    const f = files.indexOf(sq[0]), r = parseInt(sq[1]) - 1;
    return flip ? [7 - f, r] : [f, 7 - r];
  };
  const squareAt = (x, y) => {           // pixel offset in the board -> "e4" (or null)
    const w = root.clientWidth;
    const c = Math.floor((x / w - m) / cell), r = Math.floor((y / w - m) / cell);
    if (c < 0 || c > 7 || r < 0 || r > 7) return null;
    return files[flip ? 7 - c : c] + (flip ? r + 1 : 8 - r);
  };

  for (const [sq, symbol] of Object.entries(data.pieces)) {
    const el = document.createElement("div");
    el.className = "piece";
    el.innerHTML = data.pieceSvgs[symbol];
    const [c, r] = toScreen(sq);
    el.style.left = (m + c * cell) * 100 + "%";
    el.style.top = (m + r * cell) * 100 + "%";
    if (data.movable.includes(sq)) {
      el.classList.add("movable");
      el.addEventListener("pointerdown", (e) => drag(e, el, sq));
    }
    root.appendChild(el);
  }

  function drag(e, el, from) {
    e.preventDefault();
    el.setPointerCapture(e.pointerId);
    const box = root.getBoundingClientRect();
    const home = [el.style.left, el.style.top];
    el.classList.add("dragging");
    const follow = (ev) => {
      const half = (box.width * cell) / 2;
      el.style.left = ev.clientX - box.left - half + "px";
      el.style.top = ev.clientY - box.top - half + "px";
    };
    const drop = (ev) => {
      el.removeEventListener("pointermove", follow);
      el.removeEventListener("pointerup", drop);
      el.classList.remove("dragging");
      [el.style.left, el.style.top] = home;  // snap back; Python redraws if the move is legal
      const to = squareAt(ev.clientX - box.left, ev.clientY - box.top);
      if (to && to !== from) setTriggerValue("move", from + to);
    };
    el.addEventListener("pointermove", follow);
    el.addEventListener("pointerup", drop);
  }
  return () => root.remove();
}
"""

CSS = """
.board { position: relative; width: 100%; max-width: 520px; aspect-ratio: 1;
         user-select: none; touch-action: none; }
.board > svg { width: 100%; height: 100%; display: block; }
.piece { position: absolute; width: 11.54%; height: 11.54%; }
.piece svg { width: 100%; height: 100%; display: block; }
.piece.movable { cursor: grab; }
.piece.dragging { cursor: grabbing; z-index: 10; }
"""

PIECE_SVGS = {s: chess.svg.piece(chess.Piece.from_symbol(s)) for s in "PNBRQKpnbrqk"}

_board = st.components.v2.component("openingsim_board", css=CSS, js=JS)


def chessboard(
    board: chess.Board,
    arrows: list[chess.svg.Arrow] = (),
    flipped: bool = False,
    draggable: bool = True,
    key: str = "board",
) -> chess.Move | None:
    """Show `board`. Returns the legal move the user just dragged, if any."""
    lastmove = board.peek() if board.move_stack else None
    svg = chess.svg.board(chess.Board(None), arrows=arrows, lastmove=lastmove, size=None,
                          orientation=chess.BLACK if flipped else chess.WHITE,
                          check=board.king(board.turn) if board.is_check() else None)
    data = {
        "svg": svg,
        "margin": MARGIN,
        "orientation": "black" if flipped else "white",
        "pieces": {chess.square_name(sq): p.symbol() for sq, p in board.piece_map().items()},
        "pieceSvgs": PIECE_SVGS,
        "movable": sorted({chess.square_name(m.from_square) for m in board.legal_moves}) if draggable else [],
    }
    result = _board(data=data, key=key, on_move_change=lambda: None)
    uci = getattr(result, "move", None)
    if not uci:
        return None
    move = chess.Move.from_uci(uci)
    piece = board.piece_at(move.from_square)
    if piece and piece.piece_type == chess.PAWN and chess.square_rank(move.to_square) in (0, 7):
        move.promotion = chess.QUEEN  # auto-promote to a queen
    return move if move in board.legal_moves else None
