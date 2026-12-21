"""Run on a private session bus: the tray must register with a panel that
starts late (login race) and again after the panel restarts."""

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import okawhisp_tray  # noqa: E402
from dbus_fast.aio import MessageBus  # noqa: E402
from dbus_fast.service import ServiceInterface, method  # noqa: E402

registered: list[str] = []


class Watcher(ServiceInterface):
    def __init__(self):
        super().__init__(okawhisp_tray.WATCHER_NAME)

    @method()
    def RegisterStatusNotifierItem(self, service: "s"):  # noqa: F821
        registered.append(service)


async def run_panel(seconds: float):
    bus = await MessageBus().connect()
    bus.export(okawhisp_tray.WATCHER_PATH, Watcher())
    await bus.request_name(okawhisp_tray.WATCHER_NAME)
    await asyncio.sleep(seconds)
    bus.disconnect()


tray = okawhisp_tray.Tray(copy=lambda text: True)
tray.start()
time.sleep(1.5)  # login race: no panel yet
assert tray.ready.is_set() and registered == [], registered
asyncio.run(run_panel(1.5))  # panel appears
assert len(registered) == 1, registered
asyncio.run(run_panel(1.5))  # panel restarts
assert len(registered) == 2, registered
print("OK:", registered)
