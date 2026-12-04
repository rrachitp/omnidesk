"""OmniDesk desktop application."""
from __future__ import annotations

import sys

from ..core.engine import OmniEngine
from .kit.shell import AppShell, create_app
from .pages.ask_page import AskPage
from .pages.evaluate_page import EvaluatePage
from .pages.library_page import LibraryPage
from .pages.photos_page import PhotosPage
from .pages.recordings_page import RecordingsPage
from .pages.settings_page import SettingsPage


class MainWindow(AppShell):
    def __init__(self, engine: OmniEngine):
        super().__init__("OmniDesk - your files, one private assistant", "Omni\nDesk", "O")
        self.engine = engine
        self.ask = AskPage(engine, self)
        self.library = LibraryPage(engine, self)
        self.photos = PhotosPage(engine, self)
        self.recordings = RecordingsPage(engine, self)
        self.evaluate = EvaluatePage(engine, self)
        self.settings_page = SettingsPage(engine, self)
        self.add_page("ask", "chat", "Ask", self.ask)
        self.add_page("library", "library", "Library", self.library)
        self.add_page("photos", "eye", "Photos", self.photos)
        self.add_page("recordings", "pulse", "Recordings", self.recordings)
        self.add_page("evaluate", "chart", "Evaluate", self.evaluate)
        self.add_page("settings", "settings", "Settings", self.settings_page, bottom=True)
        self.library.changed.connect(self._library_changed)
        self.settings_page.saved.connect(lambda _n: self.ask.refresh_header())
        if not engine.index.items:
            self.go("library")

    def _library_changed(self):
        self.ask.refresh_header()
        self.photos.refresh()
        self.recordings.refresh()


def main() -> int:
    app, _ = create_app("rrachitp", "OmniDesk")
    win = MainWindow(OmniEngine())
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
