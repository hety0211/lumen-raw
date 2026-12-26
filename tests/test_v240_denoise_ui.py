"""The default and strength belong to the selected denoiser."""
from test_ui import app, window
from lumen.ai_dialog import EnhancementDialog


def test_denoise_defaults_and_switching(window):
    dialog = EnhancementDialog(window, 'denoise')
    try:
        assert dialog.method.currentData() == 'nafnet'
        assert 'NAFNet' in dialog.method.currentText() and dialog.amount.value() == 70
        for index, expected, strength in [(1,'drunet',35),(2,'ffdnet',35),(0,'nafnet',70)]:
            dialog.method.setCurrentIndex(index)
            assert dialog.method.currentData() == expected and dialog.amount.value() == strength
    finally:
        dialog.reject()
