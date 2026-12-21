"""Charts and colors for the UI (Altair). Colors come from a validated palette:

  better / about the same / worse  -> blue / gray / red (a diverging pair, gray midpoint)

Color never carries meaning alone: every chart also has labels, a legend and a table.
"""

import altair as alt
import chess.svg
import pandas as pd
import streamlit as st

LIGHT = {"better": "#257de0", "same": "#666666", "worse": "#ec4647",
         "ink2": "#666666"}
DARK = {"better": "#338ced", "same": "#9c9c9c", "worse": "#eb6263",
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
    """Each move's (or opening's) expected score with its 95% range; dashed line = your usual moves."""
    c = palette()
    df = pd.DataFrame([{
        "move": x["san"],
        "score": x["score"],
        "low": x["score"] - x["margin"],
        "high": x["score"] + x["margin"],
        "you play": x.get("share"),  # not set when comparing whole openings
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
               alt.Tooltip("gain:Q", format="+.1%", title="vs your usual"), alt.Tooltip("verdict:N")]
    if df["you play"].notna().any():
        tooltip.insert(4, alt.Tooltip("you play:Q", format=".0%"))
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
