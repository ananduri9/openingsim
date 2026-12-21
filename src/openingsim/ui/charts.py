"""Charts and colors for the UI (Altair). Colors come from a validated palette:

  better / about the same / worse  -> blue / gray / red (a diverging pair, gray midpoint)
  real vs simulated (backtest)     -> blue / orange (categorical slots 1 and 2)

Color never carries meaning alone: every chart also has labels or a legend + table.
"""

import altair as alt
import chess.svg
import pandas as pd
import streamlit as st

LIGHT = {"better": "#257de0", "same": "#666666", "worse": "#ec4647", "orange": "#f47230",
         "ink2": "#666666"}
DARK = {"better": "#338ced", "same": "#9c9c9c", "worse": "#eb6263", "orange": "#e76624",
        "ink2": "#9c9c9c"}
VERDICTS = {"better": "Better ✓", "same": "Not proven / about the same", "worse": "Worse ✗"}


def palette() -> dict:
    theme = getattr(getattr(st.context, "theme", None), "type", "light")
    return DARK if theme == "dark" else LIGHT


def verdict(gain: float | None, margin: float | None) -> str:
    """'better' / 'same' / 'worse' vs a reference, beyond the margin of error."""
    if gain is None or margin is None:
        return "same"
    if gain - margin > 0:
        return "better"
    if gain + margin < 0:
        return "worse"
    return "same"


def arrow(uci: str, kind: str) -> chess.svg.Arrow:
    """Board arrow colored by verdict (the board looks the same in light and dark mode)."""
    move = chess.Move.from_uci(uci)
    return chess.svg.Arrow(move.from_square, move.to_square, color=LIGHT[kind] + "cc")


def candidates_chart(candidates: list[dict], baseline: float | None) -> alt.Chart:
    """Each move's expected score with its 95% range; dashed line = your usual moves."""
    c = palette()
    df = pd.DataFrame([{
        "move": x["san"],
        "score": x["score"],
        "low": x["score"] - x["margin"],
        "high": x["score"] + x["margin"],
        "you play": x["share"],
        "gain": x["gain"],
        "verdict": VERDICTS[verdict(x["gain"], x["gain_margin"])],
    } for x in candidates])
    color = alt.Color("verdict:N", title=None,
                      scale=alt.Scale(domain=list(VERDICTS.values()),
                                      range=[c["better"], c["same"], c["worse"]]),
                      legend=alt.Legend(orient="top"))
    y = alt.Y("move:N", sort=None, title=None)
    tooltip = [alt.Tooltip("move:N"), alt.Tooltip("score:Q", format=".1%"),
               alt.Tooltip("low:Q", format=".1%", title="range from"),
               alt.Tooltip("high:Q", format=".1%", title="range to"),
               alt.Tooltip("you play:Q", format=".0%"), alt.Tooltip("gain:Q", format="+.1%"),
               alt.Tooltip("verdict:N")]
    base = alt.Chart(df).encode(y=y, tooltip=tooltip)
    ranges = base.mark_rule(strokeWidth=2).encode(
        x=alt.X("low:Q", title="Your expected score", axis=alt.Axis(format="%")), x2="high:Q", color=color)
    points = base.mark_circle(size=120, opacity=1, stroke="white", strokeWidth=2).encode(x="score:Q", color=color)
    labels = base.mark_text(align="left", dx=10, dy=-10, fontSize=12).encode(
        x="score:Q", text=alt.Text("score:Q", format=".1%"))
    layers = [ranges, points, labels]
    if baseline is not None:
        rule = alt.Chart(pd.DataFrame({"x": [baseline], "label": [f"your usual {baseline:.1%}"]}))
        layers.insert(0, rule.mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color=c["ink2"]).encode(x="x:Q"))
        layers.append(rule.mark_text(align="left", dx=4, dy=-6, color=c["ink2"]).encode(
            x="x:Q", y=alt.value(0), text="label:N"))
    return alt.layer(*layers).properties(height=max(160, 48 * len(df)))


def rating_fit_chart(fits: list[dict], best: int, site_rating: int) -> alt.Chart:
    """How often Maia guesses your exact move, at each rating."""
    c = palette()
    df = pd.DataFrame(fits)
    line = alt.Chart(df).mark_line(strokeWidth=2, color=c["better"], point=alt.OverlayMarkDef(size=60)).encode(
        x=alt.X("rating:Q", title="Rating given to Maia", scale=alt.Scale(zero=False)),
        y=alt.Y("top1:Q", title="Guesses your exact move", axis=alt.Axis(format="%"),
                scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("rating:Q"), alt.Tooltip("top1:Q", format=".1%", title="guessed")],
    )
    marks = pd.DataFrame({"x": [best, site_rating],
                          "label": [f"best fit {best}", f"your site rating {site_rating}"]})
    rules = alt.Chart(marks).mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color=c["ink2"]).encode(x="x:Q")
    text = alt.Chart(marks).mark_text(align="left", dx=4, color=c["ink2"]).encode(
        x="x:Q", y=alt.value(10), text="label:N")
    return alt.layer(rules, line, text).properties(height=280)


def backtest_chart(rows: list[dict]) -> alt.Chart:
    """Real vs simulated score per line, each with its 95% range."""
    c = palette()
    records = []
    for r in rows:
        records.append({"line": r["line"], "kind": "Real games", "score": r["real"],
                        "low": r["real"] - r["real_margin"], "high": r["real"] + r["real_margin"],
                        "games": r["games"]})
        sim = r["sim"]
        records.append({"line": r["line"], "kind": "Simulated", "score": sim["score"],
                        "low": sim["score"] - sim["margin"], "high": sim["score"] + sim["margin"],
                        "games": r["games"]})
    df = pd.DataFrame(records)
    color = alt.Color("kind:N", title=None, scale=alt.Scale(domain=["Real games", "Simulated"],
                                                           range=[c["better"], c["orange"]]),
                      legend=alt.Legend(orient="top"))
    base = alt.Chart(df).encode(
        y=alt.Y("line:N", sort=None, title=None), yOffset=alt.YOffset("kind:N"), color=color,
        tooltip=[alt.Tooltip("line:N"), alt.Tooltip("kind:N"), alt.Tooltip("score:Q", format=".0%"),
                 alt.Tooltip("low:Q", format=".0%", title="range from"),
                 alt.Tooltip("high:Q", format=".0%", title="range to"), alt.Tooltip("games:Q")])
    ranges = base.mark_rule(strokeWidth=2).encode(
        x=alt.X("low:Q", title="Your score", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        x2="high:Q")
    points = base.mark_circle(size=100, opacity=1, stroke="white", strokeWidth=2).encode(x="score:Q")
    return alt.layer(ranges, points).properties(height=max(180, 56 * len(rows)))
