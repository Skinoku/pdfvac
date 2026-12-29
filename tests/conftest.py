import shutil
import subprocess

import pytest

from pdfedit.fonts import DEFAULT_FAMILIES, FontCatalog


def _langs() -> set[str]:
    if not shutil.which("tesseract"):
        return set()
    out = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True).stdout
    return set(out.split()[1:])


def needs_tesseract(*langs: str):
    missing = set(langs) - _langs()
    return pytest.mark.skipif(bool(missing), reason=f"tesseract language data missing: {sorted(missing)}")


def needs_families(*families: str):
    """For results that depend on how well the OCR reads these fonts, or ones with the same metrics."""
    have = FontCatalog.system().families
    missing = [f for f in families if not any(alike in have for g in DEFAULT_FAMILIES if f in g for alike in g)]
    return pytest.mark.skipif(bool(missing), reason=f"fonts not installed: {missing}")


@pytest.fixture(autouse=True)
def own_settings(tmp_path_factory):
    """Every test starts from the default settings, and never sees or changes the user's."""
    try:
        from PySide6.QtCore import QSettings
    except ImportError:
        return
    QSettings.setPath(QSettings.defaultFormat(), QSettings.Scope.UserScope, str(tmp_path_factory.mktemp("settings")))
