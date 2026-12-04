"""Opens the real window off-screen, asks a question and visits every page."""
import time

import pytest

pytest.importorskip("PySide6")


def test_main_window(engine):
    from omnidesk.ui.app import MainWindow
    from omnidesk.ui.kit.shell import create_app

    app, tm = create_app("rrachitp", "OmniDeskTest")
    win = MainWindow(engine)
    win.show()
    win.ask.ask("What is the guest WiFi password?")
    deadline = time.time() + 20
    while win.ask.worker.isRunning() and time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)
    for _ in range(20):
        app.processEvents()
    assert win.ask.last is not None and "crumb2026" in win.ask.last.text
    for key in ("library", "photos", "recordings", "evaluate", "settings", "ask"):
        win.go(key)
        app.processEvents()
    assert win.library.table.rowCount() == 14
    assert win.photos.grid.count() == 7 and win.recordings.list.count() == 3
    win.photos.q.setText("wifi")
    win.photos.search()
    assert win.photos.grid.count() >= 1
    for mode in ("dark", "light"):
        tm.set_mode(mode)
        app.processEvents()
    win.close()
