"""Tray icon for OkaWhisp (StatusNotifierItem + DBusMenu).

Shows the most recent transcripts; clicking one copies it to the clipboard,
so text that was typed into the wrong window is not lost.  The icon turns
into a red record symbol while recording.

Works with every tray that implements the freedesktop/KDE StatusNotifierItem
protocol: COSMIC, KDE Plasma, GNOME with the AppIndicator extension, XFCE,
waybar, ...  Runs its own asyncio loop in a background thread; the daemon
talks to it through the thread-safe methods of `Tray`.
"""

import asyncio
import logging
import os
import struct
import threading
import zlib
from typing import Callable

import numpy as np
from dbus_fast import BusType, PropertyAccess, Variant
from dbus_fast.aio import MessageBus
from dbus_fast.service import ServiceInterface, dbus_property, method, signal

log = logging.getLogger("okawhisp")

ORANGE = (255, 140, 30)       # outer ring — marks the icon as OkaWhisp
GREY = (88, 90, 96)           # inner disc when ready
LIGHT_GREY = (225, 226, 230)  # microphone when ready
RED = (235, 45, 45)           # inner disc while recording
GREEN = (46, 175, 90)         # check mark on a just-copied menu entry
COPY_ICON = "edit-copy-symbolic"
COPIED_SHOW_S = 3.0           # how long the copied entry shows the check mark
ICON_SIZES = (16, 22, 24, 32, 48, 64)
MAX_ITEMS = 10
LABEL_CHARS = 60

ITEM_PATH = "/StatusNotifierItem"
MENU_PATH = "/MenuBar"
# GNOME's AppIndicator extension waits for a double click before it opens the
# menu if the item has an Activate method. Without it, one left click is enough.
ON_GNOME = "GNOME" in os.environ.get("XDG_CURRENT_DESKTOP", "").upper()
WATCHER_NAME = "org.kde.StatusNotifierWatcher"
WATCHER_PATH = "/StatusNotifierWatcher"
DBUS_NAME = "org.freedesktop.DBus"
DBUS_PATH = "/org/freedesktop/DBus"


class _Canvas:
    """Signed-distance drawing on a square RGBA canvas in unit coordinates (-1 … 1).

    Shapes are antialiased at any size, so no image files or imaging
    libraries are needed.
    """

    def __init__(self, size: int):
        c = (np.arange(size) + 0.5) / size * 2 - 1
        self.x, self.y = np.meshgrid(c, c)
        self.r = np.hypot(self.x, self.y)
        self.px = 2.0 / size
        self.img = np.zeros((size, size, 4))

    def cov(self, d):
        """Signed distance → coverage (0–1)."""
        return np.clip(0.5 - d / self.px, 0, 1)

    def capsule(self, ax, ay, bx, by, rad):
        """Distance to a line segment with round caps."""
        pax, pay, bax, bay = self.x - ax, self.y - ay, bx - ax, by - ay
        h = np.clip((pax * bax + pay * bay) / (bax * bax + bay * bay), 0, 1)
        return np.hypot(pax - bax * h, pay - bay * h) - rad

    def paint(self, alpha, rgb):
        a = alpha[..., None]
        self.img[..., :3] = self.img[..., :3] * (1 - a) + np.array(rgb, float) / 255 * a
        self.img[..., 3] = np.maximum(self.img[..., 3], alpha)


def render_icon(size: int, state: str = "ready") -> np.ndarray:
    """Tray icon as RGBA floats: orange outer ring, inner disc with a small gap.

    ready:     grey disc with a light grey microphone
    recording: red dot

    It fills the whole icon square so it looks as big as other tray icons.
    """
    cv = _Canvas(size)
    x, y, r, px = cv.x, cv.y, cv.r, cv.px
    ring_w = max(0.075, 0.6 * px)                 # half the ring width; at least ~1.2 px wide
    disc_r = 0.97 - 2 * ring_w - max(0.08, 1.0 * px)
    cv.paint(cv.cov(np.abs(r - (0.97 - ring_w)) - ring_w), ORANGE)
    if state == "recording":
        cv.paint(cv.cov(r - 0.8 * disc_r), RED)
        return cv.img
    disc = cv.cov(r - disc_r)
    cv.paint(disc, GREY)
    k = 1.05                                       # microphone size inside the disc
    w, cy, arc_r = max(0.045 * k, 0.5 * px), -0.08 * k, 0.29 * k
    head = cv.capsule(0, -0.30 * k, 0, cy, 0.16 * k)
    arc = np.where(y > cy, np.abs(np.hypot(x, y - cy) - arc_r) - w, np.hypot(np.abs(x) - arc_r, y - cy) - w)
    stem = cv.capsule(0, 0.21 * k, 0, 0.36 * k, w)
    foot = cv.capsule(-0.15 * k, 0.37 * k, 0.15 * k, 0.37 * k, w)
    cv.paint(cv.cov(np.minimum.reduce([head, arc, stem, foot])) * disc, LIGHT_GREY)
    return cv.img


def render_check(size: int) -> np.ndarray:
    """Green disc with a white check mark, as RGBA floats."""
    cv = _Canvas(size)
    disc = cv.cov(cv.r - 0.94)
    w = max(0.09, 0.8 * cv.px)
    check = np.minimum(cv.capsule(-0.42, 0.02, -0.12, 0.32, w), cv.capsule(-0.12, 0.32, 0.44, -0.30, w))
    cv.paint(disc, GREEN)
    cv.paint(cv.cov(check) * disc, (255, 255, 255))
    return cv.img


def png_bytes(img: np.ndarray) -> bytes:
    """Encode an RGBA float image as PNG (no imaging library needed)."""
    h, w, _ = img.shape
    raw = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    data = b"".join(b"\x00" + raw[i].tobytes() for i in range(h))

    def chunk(tag, payload):
        return (struct.pack(">I", len(payload)) + tag + payload
                + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND", b""))


def icon_pixmaps(state: str) -> list:
    """StatusNotifierItem IconPixmap value: [(w, h, ARGB32 big-endian bytes), ...]."""
    out = []
    for size in ICON_SIZES:
        img = (np.clip(render_icon(size, state), 0, 1) * 255 + 0.5).astype(np.uint8)
        argb = img[..., [3, 0, 1, 2]]
        out.append([size, size, argb.tobytes()])
    return out


def menu_label(text: str, limit: int = LABEL_CHARS) -> str:
    """One-line menu label; underscores are doubled (single ones mark mnemonics)."""
    flat = " ".join(text.split())
    if len(flat) > limit:
        flat = flat[: limit - 1].rstrip() + "…"
    return flat.replace("_", "__")


class _Item(ServiceInterface):
    def __init__(self):
        super().__init__("org.kde.StatusNotifierItem")
        self.pixmaps = {s: icon_pixmaps(s) for s in ("ready", "recording")}
        self.state = "ready"
        self.tooltip = "OkaWhisp — ready"

    @dbus_property(access=PropertyAccess.READ)
    def Category(self) -> "s":
        return "ApplicationStatus"

    @dbus_property(access=PropertyAccess.READ)
    def Id(self) -> "s":
        return "okawhisp"

    @dbus_property(access=PropertyAccess.READ)
    def Title(self) -> "s":
        return "OkaWhisp"

    @dbus_property(access=PropertyAccess.READ)
    def Status(self) -> "s":
        return "Active"

    @dbus_property(access=PropertyAccess.READ)
    def IconName(self) -> "s":
        return ""   # empty: hosts use IconPixmap (our own drawn icon)

    @dbus_property(access=PropertyAccess.READ)
    def IconPixmap(self) -> "a(iiay)":
        return self.pixmaps[self.state]

    @dbus_property(access=PropertyAccess.READ)
    def ToolTip(self) -> "(sa(iiay)ss)":
        return ["", self.pixmaps[self.state], "OkaWhisp", self.tooltip]

    @dbus_property(access=PropertyAccess.READ)
    def ItemIsMenu(self) -> "b":
        return True

    @dbus_property(access=PropertyAccess.READ)
    def Menu(self) -> "o":
        return MENU_PATH

    @method(disabled=ON_GNOME)
    def Activate(self, x: "i", y: "i"):
        pass

    @method()
    def SecondaryActivate(self, x: "i", y: "i"):
        pass

    @method()
    def ContextMenu(self, x: "i", y: "i"):
        pass

    @method()
    def Scroll(self, delta: "i", orientation: "s"):
        pass

    @signal()
    def NewIcon(self):
        pass

    @signal()
    def NewToolTip(self):
        pass


class _Menu(ServiceInterface):
    """com.canonical.dbusmenu with a flat list of entries."""

    def __init__(self, on_click: Callable[[int], None]):
        super().__init__("com.canonical.dbusmenu")
        self.revision = 1
        self.entries: list[dict] = []   # menu item id = index + 1 (0 is the root)
        self.on_click = on_click
        self.check_png = png_bytes(render_check(32))

    def set_entries(self, entries: list[dict]):
        self.entries = entries
        self.revision += 1
        self.LayoutUpdated(self.revision, 0)

    def _props(self, entry: dict) -> dict:
        props = {"label": Variant("s", entry.get("label", ""))}
        if entry.get("copied"):
            # Hosts render named menu icons monochrome (COSMIC: a grey circle), so the
            # green check is sent as PNG data, which keeps its colours.
            props["icon-data"] = Variant("ay", self.check_png)
        elif entry.get("icon"):
            props["icon-name"] = Variant("s", entry["icon"])
        if entry.get("enabled") is False:
            props["enabled"] = Variant("b", False)
        return props

    def _layout(self):
        children = [Variant("(ia{sv}av)", [i + 1, self._props(e), []]) for i, e in enumerate(self.entries)]
        return [0, {"children-display": Variant("s", "submenu")}, children]

    @method()
    def GetLayout(self, parent_id: "i", depth: "i", names: "as") -> "u(ia{sv}av)":
        return [self.revision, self._layout()]

    @method()
    def GetGroupProperties(self, ids: "ai", names: "as") -> "a(ia{sv})":
        wanted = ids or range(1, len(self.entries) + 1)
        return [[i, self._props(self.entries[i - 1])] for i in wanted if 0 < i <= len(self.entries)]

    @method()
    def GetProperty(self, item_id: "i", name: "s") -> "v":
        if 0 < item_id <= len(self.entries):
            return self._props(self.entries[item_id - 1]).get(name, Variant("s", ""))
        return Variant("s", "")

    @method()
    def Event(self, item_id: "i", event_id: "s", data: "v", timestamp: "u"):
        log.debug(f"  Tray menu event: id={item_id} {event_id}")
        if event_id == "clicked":
            self.on_click(item_id)

    @method()
    def EventGroup(self, events: "a(isvu)") -> "ai":
        for item_id, event_id, _data, _ts in events:
            log.debug(f"  Tray menu event (group): id={item_id} {event_id}")
            if event_id == "clicked":
                self.on_click(item_id)
        return []

    @method()
    def AboutToShow(self, item_id: "i") -> "b":
        log.debug(f"  Tray menu about to show: id={item_id}")
        return False

    @method()
    def AboutToShowGroup(self, ids: "ai") -> "aiai":
        return [[], []]

    @dbus_property(access=PropertyAccess.READ)
    def Version(self) -> "u":
        return 3

    @dbus_property(access=PropertyAccess.READ)
    def TextDirection(self) -> "s":
        return "ltr"

    @dbus_property(access=PropertyAccess.READ)
    def Status(self) -> "s":
        return "normal"

    @dbus_property(access=PropertyAccess.READ)
    def IconThemePath(self) -> "as":
        return []

    @signal()
    def LayoutUpdated(self, revision: "u", parent: "i") -> "ui":
        return [revision, parent]


class Tray:
    """Thread-safe facade; all D-Bus work happens on the tray's own loop."""

    def __init__(self, copy: Callable[[str], bool]):
        self._copy = copy
        self._history: list[str] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._item: _Item | None = None
        self._menu: _Menu | None = None
        self._copied: str | None = None   # transcript whose entry shows the check mark
        self.ready = threading.Event()

    # ── public, callable from any thread ────────────────────────────────
    def start(self):
        threading.Thread(target=self._run, daemon=True, name="tray").start()

    def add_transcript(self, text: str):
        self._call(self._add, text)

    def set_recording(self, recording: bool):
        self._call(self._set_icon, "recording" if recording else "ready",
                   "OkaWhisp — recording…" if recording else "OkaWhisp — ready")

    # ── loop side ───────────────────────────────────────────────────────
    def _call(self, fn, *args):
        if self._loop is not None and self.ready.is_set():
            self._loop.call_soon_threadsafe(fn, *args)

    def _run(self):
        self._loop = asyncio.new_event_loop()
        try:
            self._loop.run_until_complete(self._setup())
            self._loop.run_forever()
        except Exception as e:
            log.warning(f"  Tray icon unavailable: {e}")

    async def _setup(self):
        bus = await MessageBus(bus_type=BusType.SESSION).connect()
        self._bus = bus
        self._item = _Item()
        self._menu = _Menu(self._clicked)
        bus.export(ITEM_PATH, self._item)
        bus.export(MENU_PATH, self._menu)
        self._name = f"org.kde.StatusNotifierItem-{os.getpid()}-1"
        await bus.request_name(self._name)
        self._rebuild()
        self.ready.set()
        # The panel hosting tray icons (StatusNotifierWatcher) may start after
        # us at login, and it may restart later: register whenever it appears.
        introspection = await bus.introspect(DBUS_NAME, DBUS_PATH)
        dbus = bus.get_proxy_object(DBUS_NAME, DBUS_PATH, introspection).get_interface(DBUS_NAME)
        dbus.on_name_owner_changed(self._owner_changed)
        if await dbus.call_name_has_owner(WATCHER_NAME):
            await self._register()
        else:
            log.info("  🗂️  Tray icon waits for the panel to start …")

    def _owner_changed(self, name: str, old_owner: str, new_owner: str):
        if name == WATCHER_NAME and new_owner:
            asyncio.ensure_future(self._register())

    async def _register(self):
        try:
            introspection = await self._bus.introspect(WATCHER_NAME, WATCHER_PATH)
            watcher = self._bus.get_proxy_object(WATCHER_NAME, WATCHER_PATH, introspection)
            await watcher.get_interface(WATCHER_NAME).call_register_status_notifier_item(self._name)
        except Exception as e:
            log.warning(f"  Tray icon not registered yet: {e} (retrying when the panel restarts)")
            return
        log.info("  🗂️  Tray icon active (recent transcripts, click to copy)")

    def _rebuild(self):
        if self._history:
            # Every entry is the action itself: clicking it copies that transcript.
            entries = [{"label": menu_label(t), "icon": COPY_ICON, "copied": t == self._copied}
                       for t in self._history]
        else:
            entries = [{"label": "No transcripts yet", "enabled": False}]
        self._menu.set_entries(entries)

    def _add(self, text: str):
        self._history.insert(0, text)
        del self._history[MAX_ITEMS:]
        self._rebuild()

    def _set_icon(self, state: str, tooltip: str):
        self._item.state = state
        self._item.tooltip = tooltip
        self._item.NewIcon()
        self._item.NewToolTip()

    def _mark_copied(self, text: str | None):
        """Show a green check instead of the copy icon on the copied entry (for COPIED_SHOW_S)."""
        self._copied = text
        self._rebuild()
        if text is not None:
            self._loop.call_later(COPIED_SHOW_S, self._unmark_copied, text)

    def _unmark_copied(self, text: str):
        if self._copied == text:   # not replaced by a newer copy meanwhile
            self._mark_copied(None)

    def _clicked(self, item_id: int):
        log.debug(f"  Tray menu click: entry {item_id}")
        if 0 < item_id <= len(self._history):
            text = self._history[item_id - 1]
            threading.Thread(target=self._copy_and_log, args=(text,), daemon=True).start()

    def _copy_and_log(self, text: str):
        if self._copy(text):
            log.info(f"  📋 Copied transcript from tray: {menu_label(text, 40)}")
            self._call(self._mark_copied, text)
        else:
            log.warning("  📋 Copying from the tray failed (is wl-clipboard installed?)")
