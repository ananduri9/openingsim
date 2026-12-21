import json
from pathlib import Path

from openingsim.sources import chesscom, lichess

FIXTURES = Path(__file__).parent / "fixtures"


def test_lichess_parse():
    raws = [json.loads(line) for line in (FIXTURES / "lichess_sample.ndjson").read_text().splitlines()]
    games = [lichess.parse_game(r) for r in raws]
    g = games[0]
    assert g.source == "lichess" and g.game_id == "P9zfmEND"
    assert (g.white, g.black) == ("Chess00088", "EricRosen")
    assert g.result == "1-0" and g.speed == "blitz" and g.time_control == "180+2"
    assert g.moves.startswith("e2e4 e7e5 d2d4 e5d4")  # SAN converted to UCI
    assert g.eco == "C44"
    assert g.color_of("ericrosen") == "black"
    assert g.score_for("black") == 0.0


def test_lichess_skips_variants_and_unfinished():
    base = json.loads((FIXTURES / "lichess_sample.ndjson").read_text().splitlines()[0])
    assert lichess.parse_game({**base, "variant": "chess960"}) is None
    assert lichess.parse_game({**base, "status": "aborted"}) is None


def test_lichess_draw():
    base = json.loads((FIXTURES / "lichess_sample.ndjson").read_text().splitlines()[0])
    draw = {k: v for k, v in base.items() if k != "winner"}
    assert lichess.parse_game(draw).result == "1/2-1/2"


def test_chesscom_parse():
    raws = json.loads((FIXTURES / "chesscom_sample.json").read_text())["games"]
    games = [chesscom.parse_game(r) for r in raws]
    assert [g.result for g in games] == ["1-0", "0-1", "0-1", "1/2-1/2"]
    g = games[0]
    assert g.white == "Hikaru" and g.speed == "blitz" and g.time_control == "180+0"
    assert g.moves.startswith("e2e4 c7c5 b1c3")
    assert g.opening == "Closed Sicilian Defense Grand Prix Attack"
    assert g.played_at == raws[0]["end_time"] * 1000


def test_chesscom_skips_variants():
    raw = json.loads((FIXTURES / "chesscom_sample.json").read_text())["games"][0]
    assert chesscom.parse_game({**raw, "rules": "chess960"}) is None
    assert chesscom.parse_game({**raw, "time_class": "daily"}).speed == "correspondence"


def test_color_of_several_accounts():
    g = lichess.parse_game(json.loads((FIXTURES / "lichess_sample.ndjson").read_text().splitlines()[0]))
    assert g.color_of("someone", "EricRosen") == "black"
    assert g.color_of("someone") is None
