import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("dbus_fast")

HELPERS = Path(__file__).parent / "helpers"
SERVICE = next((p for p in ("/usr/libexec/xdg-desktop-portal", "/usr/lib/xdg-desktop-portal")
                if os.path.isfile(p)), None)


@pytest.mark.skipif(SERVICE is None or shutil.which("dbus-run-session") is None,
                    reason="needs xdg-desktop-portal and dbus-run-session")
def test_portal_client_against_real_portal_service(tmp_path):
    r = subprocess.run(["dbus-run-session", f"--config-file={HELPERS / 'private-bus.conf'}", "--",
                        sys.executable, str(HELPERS / "portal_session.py"), SERVICE],
                       env={**os.environ, "XDG_RUNTIME_DIR": str(tmp_path)},
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "OK" in r.stdout
