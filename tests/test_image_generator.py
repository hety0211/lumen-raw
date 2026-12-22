"""Generator protocol tests with no model downloads or network."""
import os
from time import monotonic, sleep
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QMainWindow

from lumen.workflow import WorkflowMixin


@pytest.mark.parametrize('script, expected', [
    ("from pathlib import Path; print(Path.cwd() / 'photo.png')", 'import'),
    ("pass", 'cancel'),
    ("raise SystemExit(1)", 'error'),
    ("from pathlib import Path; print(Path.cwd().parent / 'outside.png')", 'error'),
    ("print('photo.png')", 'error'),
])
def test_generator(tmp_path, script, expected):
    app = QApplication.instance() or QApplication([])
    window = QMainWindow()
    window.work = Mock()
    window.import_paths = Mock()
    action = QAction(window)
    source = tmp_path / 'make image.py'
    source.write_text(script)
    photo = tmp_path / 'photo.png'
    photo.touch()
    (tmp_path.parent / 'outside.png').touch()
    WorkflowMixin.generate_image(window, source, action)
    assert not action.isEnabled()
    WorkflowMixin.generate_image(window, source, action)
    deadline = monotonic() + 10
    while not action.isEnabled() and monotonic() < deadline:
        app.processEvents()
        sleep(.01)
    assert action.isEnabled()
    if expected == 'import':
        window.import_paths.assert_called_once_with([str(photo)])
    else:
        window.import_paths.assert_not_called()
    assert bool(window.statusBar().currentMessage()) == (expected == 'error')
    window.close()
