import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "pdfvac.py"


@pytest.mark.parametrize("flags, warned", [
    (["--pdfa", "--gs"], True),
    (["--pdfa"], False),
    (["--gs"], False),
    (["--pdfa", "--gs", "--solo-compressione"], False),  # both are ignored in this mode
])
def test_warns_when_ghostscript_pass_may_break_pdfa(tmp_path, flags, warned):
    r = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path / "missing.pdf"), *flags],
                       capture_output=True, text=True)
    assert ("PDF/A conformance" in r.stderr) == warned
