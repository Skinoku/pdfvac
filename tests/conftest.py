import shutil
import subprocess

import pytest


def _langs() -> set[str]:
    if not shutil.which("tesseract"):
        return set()
    out = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True).stdout
    return set(out.split()[1:])


def needs_tesseract(*langs: str):
    missing = set(langs) - _langs()
    return pytest.mark.skipif(bool(missing), reason=f"tesseract language data missing: {sorted(missing)}")
