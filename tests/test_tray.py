import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("dbus_fast")


@pytest.mark.skipif(shutil.which("dbus-run-session") is None, reason="needs dbus-run-session")
def test_tray_registers_when_panel_starts_late_and_after_restart():
    script = Path(__file__).parent / "helpers" / "tray_race.py"
    r = subprocess.run(["dbus-run-session", "--", sys.executable, str(script)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "OK:" in r.stdout
