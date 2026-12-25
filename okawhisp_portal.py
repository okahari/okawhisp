"""XDG desktop portals for OkaWhisp: global shortcut and key presses on Wayland.

The portals are the standard way for a program to get a global shortcut
(org.freedesktop.portal.GlobalShortcuts) and to press keys in other windows
(org.freedesktop.portal.RemoteDesktop). The desktop asks the user for
permission; no access to /dev/input or /dev/uinput is needed.

All D-Bus work happens on one background event loop; the public methods are
blocking and may be called from any thread except that loop.
"""

import asyncio
import logging
import threading
import uuid
from collections.abc import Callable
from pathlib import Path

from dbus_fast import BusType, Message, MessageType, Variant
from dbus_fast.aio import MessageBus

log = logging.getLogger("okawhisp")

APP_ID = "io.github.okahari.okawhisp"   # basename of the installed .desktop file
BUS_NAME = "org.freedesktop.portal.Desktop"
OBJECT_PATH = "/org/freedesktop/portal/desktop"
SHORTCUTS = "org.freedesktop.portal.GlobalShortcuts"
REMOTE_DESKTOP = "org.freedesktop.portal.RemoteDesktop"
SHORTCUT_ID = "record"
DIALOG_TIMEOUT_S = 180   # the user may have to answer a permission dialog
CALL_TIMEOUT_S = 10
KEYBOARD = 1             # RemoteDesktop device type
PERSIST_UNTIL_REVOKED = 2


class PortalError(Exception):
    pass


class Portal:
    def __init__(self, token_file: Path):
        self._token_file = token_file
        self._loop = asyncio.new_event_loop()
        self._bus: MessageBus | None = None
        self._registered = False
        self._responses: dict[str, asyncio.Future] = {}
        self._dialog_lock: asyncio.Lock | None = None   # one permission dialog at a time
        self._shortcut_session: str | None = None
        self._keyboard_session: str | None = None
        self._on_press: Callable[[], None] | None = None
        self._on_release: Callable[[], None] | None = None
        self.shortcut_lost = threading.Event()
        threading.Thread(target=self._loop.run_forever, daemon=True, name="portal").start()

    # ── public, blocking ────────────────────────────────────────────────
    def version(self, interface: str) -> int:
        """Version of a portal interface, 0 if this desktop does not offer it."""
        try:
            return self._run(self._version(interface), CALL_TIMEOUT_S)
        except Exception as e:
            log.debug(f"  portal: {interface} not available: {e}")
            return 0

    def bind_shortcut(self, trigger: str, on_press: Callable[[], None], on_release: Callable[[], None]) -> str:
        """Register the recording shortcut. Returns the desktop's description of the actual keys."""
        return self._run(self._bind_shortcut(trigger, on_press, on_release), 2 * DIALOG_TIMEOUT_S)

    def open_keyboard(self):
        """Ask for permission to press keys (remembered by the desktop after the first time)."""
        self._run(self._open_keyboard(), 2 * DIALOG_TIMEOUT_S)

    def press_keys(self, codes: list[int]):
        """Press a combination of evdev key codes."""
        self._run(self._press_keys(codes), 2 * DIALOG_TIMEOUT_S)

    # ── loop side ───────────────────────────────────────────────────────
    def _run(self, coro, timeout: float):
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout)
        except PortalError:
            raise
        except Exception as e:
            future.cancel()
            raise PortalError(f"{type(e).__name__}: {e}") from e

    async def _connect(self) -> MessageBus:
        if self._bus is not None and self._bus.connected:
            await self._register_app()
            return self._bus
        self._dialog_lock = asyncio.Lock()
        bus = await MessageBus(bus_type=BusType.SESSION).connect()
        bus.add_message_handler(self._handle_signal)
        self._bus = bus
        self._registered = False
        for rule in (f"type='signal',sender='{BUS_NAME}'",
                     "type='signal',sender='org.freedesktop.DBus',member='NameOwnerChanged',"
                     f"arg0='{BUS_NAME}'"):
            await self._call("org.freedesktop.DBus", "AddMatch", "s", [rule],
                             dest="org.freedesktop.DBus", path="/org/freedesktop/DBus")
        await self._register_app()
        return bus

    async def _register_app(self):
        """Tell the portal who we are. Newer versions refuse shortcuts to programs without
        an app id; it must match an installed .desktop file and be the first portal call."""
        if self._registered:
            return
        try:
            await self._call("org.freedesktop.host.portal.Registry", "Register", "sa{sv}", [APP_ID, {}])
        except PortalError as e:
            if "ServiceUnknown" in str(e) or "NameHasNoOwner" in str(e):
                return   # portal service not running yet: try again on the next call
            # Portals before 1.19 have no Registry and need no app id.
            log.info(f"  portal: app id not registered: {e}")
        self._registered = True

    async def _call(self, interface, member, signature="", body=None, dest=BUS_NAME, path=OBJECT_PATH):
        reply = await asyncio.wait_for(
            self._bus.call(Message(destination=dest, path=path, interface=interface, member=member,
                                   signature=signature, body=body or [])), CALL_TIMEOUT_S)
        if reply.message_type is MessageType.ERROR:
            raise PortalError(f"{member}: {reply.error_name}: {' '.join(map(str, reply.body))}")
        return reply.body

    async def _version(self, interface: str) -> int:
        await self._connect()
        body = await self._call("org.freedesktop.DBus.Properties", "Get", "ss", [interface, "version"])
        return body[0].value

    async def _request(self, interface, member, signature, args, options) -> dict:
        """Portal request: the result arrives later in a Response signal."""
        token = f"okawhisp{uuid.uuid4().hex}"
        sender = self._bus.unique_name[1:].replace(".", "_")
        path = f"{OBJECT_PATH}/request/{sender}/{token}"
        future = self._loop.create_future()
        self._responses[path] = future
        try:
            await self._call(interface, member, signature,
                             [*args, {"handle_token": Variant("s", token), **options}])
            code, results = await asyncio.wait_for(future, DIALOG_TIMEOUT_S)
        except asyncio.TimeoutError:
            raise PortalError(f"{member}: no answer to the permission dialog") from None
        finally:
            self._responses.pop(path, None)
        if code != 0:
            raise PortalError(f"{member}: " + ("denied by the user" if code == 1 else "cancelled by the desktop"))
        return {k: v.value for k, v in results.items()}

    async def _create_session(self, interface) -> str:
        results = await self._request(interface, "CreateSession", "a{sv}", [],
                                      {"session_handle_token": Variant("s", f"okawhisp{uuid.uuid4().hex}")})
        return results["session_handle"]

    async def _close_session(self, session: str | None):
        if session:
            try:
                await self._call("org.freedesktop.portal.Session", "Close", path=session)
            except (PortalError, asyncio.TimeoutError):
                pass

    async def _bind_shortcut(self, trigger, on_press, on_release) -> str:
        await self._connect()
        async with self._dialog_lock:
            self.shortcut_lost.clear()
            session = await self._create_session(SHORTCUTS)
            try:
                shortcut = [SHORTCUT_ID, {"description": Variant("s", "Dictate (tap or hold)"),
                                          "preferred_trigger": Variant("s", trigger)}]
                results = await self._request(SHORTCUTS, "BindShortcuts", "oa(sa{sv})sa{sv}",
                                              [session, [shortcut], ""], {})
                bound = {sid: props for sid, props in results.get("shortcuts", [])}
                if SHORTCUT_ID not in bound:
                    raise PortalError("the desktop did not assign a shortcut")
            except BaseException:
                await self._close_session(session)
                raise
            self._on_press, self._on_release = on_press, on_release
            self._shortcut_session = session
            description = bound[SHORTCUT_ID].get("trigger_description")
            return description.value if description else ""

    async def _open_keyboard(self):
        await self._connect()
        async with self._dialog_lock:
            if self._keyboard_session is not None:
                return
            session = await self._create_session(REMOTE_DESKTOP)
            try:
                options = {"types": Variant("u", KEYBOARD)}
                if await self._version(REMOTE_DESKTOP) >= 2:
                    options["persist_mode"] = Variant("u", PERSIST_UNTIL_REVOKED)
                    if self._token_file.is_file():
                        options["restore_token"] = Variant("s", self._token_file.read_text().strip())
                await self._request(REMOTE_DESKTOP, "SelectDevices", "oa{sv}", [session], options)
                results = await self._request(REMOTE_DESKTOP, "Start", "osa{sv}", [session, ""], {})
                if not results.get("devices", 0) & KEYBOARD:
                    raise PortalError("keyboard access was not granted")
            except BaseException:
                await self._close_session(session)
                raise
            if results.get("restore_token"):   # single use: every start returns a new one
                self._token_file.touch(mode=0o600)
                self._token_file.write_text(results["restore_token"])
            self._keyboard_session = session

    async def _press_keys(self, codes: list[int]):
        await self._open_keyboard()
        for state, sequence in ((1, codes), (0, codes[::-1])):
            for code in sequence:
                await self._call(REMOTE_DESKTOP, "NotifyKeyboardKeycode", "oa{sv}iu",
                                 [self._keyboard_session, {}, code, state])
                await asyncio.sleep(0.005)

    def _handle_signal(self, msg: Message):
        if msg.message_type is not MessageType.SIGNAL:
            return
        if msg.member == "Response" and msg.path in self._responses:
            future = self._responses[msg.path]
            if not future.done():
                future.set_result(msg.body)
        elif msg.interface == SHORTCUTS and msg.member in ("Activated", "Deactivated"):
            if msg.body[0] == self._shortcut_session and msg.body[1] == SHORTCUT_ID:
                callback = self._on_press if msg.member == "Activated" else self._on_release
                if callback:
                    callback()
        elif msg.interface == "org.freedesktop.portal.Session" and msg.member == "Closed":
            self._session_gone(msg.path)
        elif msg.member == "NameOwnerChanged" and msg.body[0] == BUS_NAME:
            if msg.body[1]:   # portal service stopped: its sessions are gone
                self._session_gone(self._shortcut_session)
                self._session_gone(self._keyboard_session)
            self._registered = False

    def _session_gone(self, session: str | None):
        if session is None:
            return
        if session == self._shortcut_session:
            self._shortcut_session = None
            self.shortcut_lost.set()
        if session == self._keyboard_session:
            self._keyboard_session = None   # reopened on the next key press
