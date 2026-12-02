"""Application entry point for MaslahaFinder."""

from __future__ import annotations

import sys
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow

from core.paths import get_project_root, get_user_data_dir


class BootstrapWindow(QMainWindow):
    """Temporary main window until ui/main_window.py is integrated."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("MaslahaFinder — دليل الإجراءات والمصالح")
        self.resize(1100, 720)
        label = QLabel(
            "MaslahaFinder Skeleton Ready\n"
            f"Bundle Root: {get_project_root()}\n"
            f"User Data: {get_user_data_dir()}"
        )
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCentralWidget(label)


def main() -> int:
    app = QApplication(sys.argv)
    window = BootstrapWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())