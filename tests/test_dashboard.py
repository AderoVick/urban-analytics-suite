"""Exercise the local dashboard without running an API server."""
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_filter_and_capacity_changes():
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "ui" / "Home.py"), default_timeout=60
    ).run()
    assert not app.exception and not app.error
    all_requests = int(app.metric[0].value.replace(",", ""))
    app.selectbox[0].select("East")
    app.selectbox[1].select("Water")
    app.radio[0].set_value("Previous week")
    app.run()
    assert not app.exception and not app.error
    expected = int(app.metric[1].value.replace(",", ""))
    assert 0 < expected < all_requests
    assert app.metric[1].value == app.metric[0].value
    app.number_input[0].set_value(0)
    app.number_input[1].set_value(11)
    app.run()
    assert int(app.metric[3].value.replace(",", "")) == expected + 11
    app.number_input[0].set_value(10000)
    app.run()
    assert app.metric[3].value == "0"
    assert not app.exception
