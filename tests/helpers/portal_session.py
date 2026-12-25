"""Run on a private session bus: OkaWhisp's portal client against the real
xdg-desktop-portal service with a fake desktop backend."""

import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import okawhisp_portal as op  # noqa: E402
from dbus_fast import Variant  # noqa: E402
from dbus_fast.aio import MessageBus  # noqa: E402
from dbus_fast.service import ServiceInterface, dbus_property, method, signal  # noqa: E402
from dbus_fast import PropertyAccess  # noqa: E402

NAME = "org.freedesktop.impl.portal.desktop.fake"
keys: list[tuple[int, int]] = []
devices: list[dict] = []
bound: list = []
answer = {"code": 0}


class Session(ServiceInterface):
    def __init__(self):
        super().__init__("org.freedesktop.impl.portal.Session")

    @method()
    def Close(self):
        pass

    @signal()
    def Closed(self):
        pass

    @dbus_property(access=PropertyAccess.READ)
    def version(self) -> "u":
        return 1


sessions: dict[str, Session] = {}


def create(bus, path):
    sessions[path] = Session()
    bus.export(path, sessions[path])


class Shortcuts(ServiceInterface):
    def __init__(self, bus):
        super().__init__("org.freedesktop.impl.portal.GlobalShortcuts")
        self.bus, self.session = bus, None

    @method()
    def CreateSession(self, handle: "o", session: "o", app_id: "s", options: "a{sv}") -> "ua{sv}":
        create(self.bus, session)
        self.session = session
        return [0, {}]

    @method()
    def BindShortcuts(self, handle: "o", session: "o", shortcuts: "a(sa{sv})", parent: "s",
                      options: "a{sv}") -> "ua{sv}":
        bound.extend(shortcuts)
        result = [[sid, {"description": Variant("s", "x"), "trigger_description": Variant("s", "Press F9")}]
                  for sid, _ in shortcuts]
        return [answer["code"], {"shortcuts": Variant("a(sa{sv})", result)}]

    @signal()
    def Activated(self) -> "osta{sv}":
        return [self.session, "record", 1, {}]

    @signal()
    def Deactivated(self) -> "osta{sv}":
        return [self.session, "record", 2, {}]

    @dbus_property(access=PropertyAccess.READ)
    def version(self) -> "u":
        return 1


class RemoteDesktop(ServiceInterface):
    def __init__(self, bus):
        super().__init__("org.freedesktop.impl.portal.RemoteDesktop")
        self.bus = bus

    @method()
    def CreateSession(self, handle: "o", session: "o", app_id: "s", options: "a{sv}") -> "ua{sv}":
        create(self.bus, session)
        return [0, {}]

    @method()
    def SelectDevices(self, handle: "o", session: "o", app_id: "s", options: "a{sv}") -> "ua{sv}":
        devices.append({k: v.value for k, v in options.items()})
        return [0, {}]

    @method()
    def Start(self, handle: "o", session: "o", app_id: "s", parent: "s", options: "a{sv}") -> "ua{sv}":
        return [answer["code"], {"devices": Variant("u", 1), "persist_mode": Variant("u", 2),
                                 "restore_data": Variant("(suv)", ["fake", 1, Variant("s", "x")])}]

    @method()
    def NotifyKeyboardKeycode(self, session: "o", options: "a{sv}", keycode: "i", state: "u"):
        keys.append((keycode, state))

    @dbus_property(access=PropertyAccess.READ)
    def AvailableDeviceTypes(self) -> "u":
        return 7

    @dbus_property(access=PropertyAccess.READ)
    def version(self) -> "u":
        return 2


loop = asyncio.new_event_loop()
threading.Thread(target=loop.run_forever, daemon=True).start()


async def start_backend():
    bus = await MessageBus().connect()
    shortcuts = Shortcuts(bus)
    bus.export("/org/freedesktop/portal/desktop", shortcuts)
    bus.export("/org/freedesktop/portal/desktop", RemoteDesktop(bus))
    await bus.request_name(NAME)
    return shortcuts


def on_backend(fn):
    async def call():
        fn()
    asyncio.run_coroutine_threadsafe(call(), loop).result(5)
    time.sleep(0.3)


tmp = Path(tempfile.mkdtemp())
(tmp / "fake.portal").write_text(
    f"[portal]\nDBusName={NAME}\nInterfaces=org.freedesktop.impl.portal.GlobalShortcuts;"
    "org.freedesktop.impl.portal.RemoteDesktop;\nUseIn=fake\n")
(tmp / "fake-portals.conf").write_text("[preferred]\ndefault=fake\n")
shortcuts = asyncio.run_coroutine_threadsafe(start_backend(), loop).result(5)
# Newer portal versions only accept apps with an installed .desktop file.
(tmp / "data" / "applications").mkdir(parents=True)
desktop_file = f"{op.APP_ID}.desktop"
shutil.copy(Path(__file__).resolve().parents[2] / desktop_file, tmp / "data" / "applications" / desktop_file)
env = {**os.environ, "XDG_DATA_HOME": str(tmp / "data"), "XDG_DESKTOP_PORTAL_DIR": str(tmp), "XDG_CURRENT_DESKTOP": "fake"}
service = subprocess.Popen([sys.argv[1]], env=env, stderr=subprocess.DEVNULL)
try:
    portal = op.Portal(tmp / "token")
    for _ in range(50):
        if portal.version(op.SHORTCUTS):
            break
        time.sleep(0.2)
    assert portal.version(op.SHORTCUTS) >= 1 and portal.version(op.REMOTE_DESKTOP) >= 1
    assert portal.version("org.freedesktop.portal.DoesNotExist") == 0

    events = []
    assert portal.bind_shortcut("F9", lambda: events.append("press"), lambda: events.append("release")) == "Press F9"
    assert bound[0][0] == "record" and bound[0][1]["preferred_trigger"].value == "F9"
    on_backend(shortcuts.Activated)
    on_backend(shortcuts.Deactivated)
    assert events == ["press", "release"], events

    portal.press_keys([29, 47])
    assert keys == [(29, 1), (47, 1), (47, 0), (29, 0)], keys
    assert devices[0]["types"] == 1
    assert (tmp / "token").read_text() and (tmp / "token").stat().st_mode & 0o077 == 0

    # The desktop ends the shortcut session → the listener must notice.
    on_backend(sessions[shortcuts.session].Closed)
    assert portal.shortcut_lost.wait(3)

    answer["code"] = 1   # user clicks "deny"
    try:
        portal.bind_shortcut("F9", print, print)
        raise SystemExit("denied dialog must raise")
    except op.PortalError as e:
        assert "denied" in str(e), e
    print("OK")
finally:
    service.terminate()
