"""The app itself, run without a browser (and without Maia or Stockfish)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from openingsim import db

APP = Path(db.__file__).parent / "ui" / "app.py"
PAGES = ["openings_page", "compare_page", "try_openings_page", "mistakes_page", "accuracy_page"]


@pytest.fixture
def new_visit(tmp_path, monkeypatch):
    monkeypatch.setattr(db.GameDB.__init__, "__defaults__", (tmp_path / "t.db", None))
    return lambda: AppTest.from_file(str(APP), default_timeout=60).run()


def go(app, page):
    """Open a page the way clicking it in the sidebar does."""
    from streamlit.util import calc_hash

    app._page_hash = calc_hash("" if page == "openings_page" else page)  # the default page has no name
    app.run()
    assert not app.exception, app.exception
    return app


def test_first_visit_asks_for_a_username(new_visit):
    app = new_visit()
    assert not app.exception
    assert app.sidebar.text_input[0].value == ""
    assert "username" in app.info[0].value


def test_settings_stick_across_pages_and_visits(new_visit):
    app = new_visit()
    app.sidebar.text_input[0].set_value("tuck").run()
    app.sidebar.radio[0].set_value("black").run()
    titles = set()
    for page in PAGES:
        go(app, page)
        titles.add(app.title[0].value)
        assert app.sidebar.text_input[0].value == "tuck"
        assert app.sidebar.radio[0].value == "black"
    assert new_visit().sidebar.text_input[0].value == "tuck"
    assert len(titles) == len(PAGES)  # really visited every page


def test_picking_openings_with_chips(new_visit):
    app = new_visit()
    app.sidebar.text_input[0].set_value("tuck").run()
    app.session_state["line"] = ["d2d4", "d7d5"]  # used to fail here: the London example starts with d4
    go(app, "try_openings_page")
    assert not app.error or "legal" not in app.error[0].value
    popular = app.button_group[0]
    popular.set_value(["London: Bf4 e3 Nf3 c3"]).run()
    app.main.text_input[0].set_value("Mine: c4 Nc3").run()
    assert not app.exception
    assert [g.value for g in app.button_group] == [["London: Bf4 e3 Nf3 c3"], ["Mine: c4 Nc3"]]
    app.main.text_input[0].set_value("Oops: Ke5").run()
    assert "Ke5" in app.error[0].value
    go(app, "accuracy_page")
    go(app, "try_openings_page")  # still picked after visiting another page
    assert [g.value for g in app.button_group] == [["London: Bf4 e3 Nf3 c3"], ["Mine: c4 Nc3"]]
