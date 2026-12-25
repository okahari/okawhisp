import os
import sys
import threading
import time
import wave
from types import SimpleNamespace

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

import pytest


# ── Duration parsing (okawhisp watch duration 5m) ──────────────────────────

@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("60", 60),
        ("45s", 45),
        ("5m", 300),
        ("1.5h", 5400),
        (" 2M ", 120),
        ("0", 0),
        ("", None),
        (None, None),
        ("abc", None),
        ("5x", None),
    ],
)
def test_parse_duration(ow, raw, expected):
    assert ow._parse_duration_to_seconds(raw) == expected


def test_watch_set_duration_activates_and_expires(ow):
    ok, _ = ow._watch_set_duration("5m")
    assert ok
    assert ow.WATCH_ACTIVE is True
    assert ow.WATCH_UNTIL_TS == pytest.approx(time.time() + 300, abs=2)

    ok, _ = ow._watch_set_duration("0")
    assert ok
    assert ow.WATCH_ACTIVE is False
    assert ow.WATCH_UNTIL_TS is None


def test_watch_set_duration_rejects_garbage(ow):
    ok, msg = ow._watch_set_duration("soon")
    assert not ok
    assert "invalid" in msg


# ── Trigger matching ───────────────────────────────────────────────────────

TRIGGERS = [
    {"name": "disable_watch", "match": ["mic off", "stop listening"], "command": "true"},
    {"name": "type_to_active", "match": ["type here"], "command": "true"},
]


def test_match_trigger_by_phrase(ow):
    ow.ACTION_TRIGGERS = TRIGGERS
    trig, phrase = ow._match_trigger("okay, mic off please", source="watch")
    assert trig["name"] == "disable_watch"
    assert phrase == "mic off"


def test_match_trigger_none(ow):
    ow.ACTION_TRIGGERS = TRIGGERS
    assert ow._match_trigger("just some dictated sentence", source="watch") == (None, None)


def test_match_trigger_active_intent_in_watch_mode(ow):
    ow.ACTION_TRIGGERS = TRIGGERS
    trig, phrase = ow._match_trigger("schreib das hier ins fenster", source="watch")
    assert trig["name"] == "type_to_active"
    assert phrase == "__active_intent__"


def test_match_trigger_context_intent_only_in_watch_mode(ow):
    """With CONTEXT_MATCH_WATCH_ONLY (default) fuzzy intents don't fire on key recordings."""
    ow.ACTION_TRIGGERS = TRIGGERS
    assert ow.CONTEXT_MATCH_WATCH_ONLY is True
    assert ow._match_trigger("schreib das hier ins fenster", source="record") == (None, None)


def test_trigger_prompt_terms_are_unique_case_insensitive(ow):
    ow.ACTION_TRIGGERS = [
        {"name": "a", "match": ["Mic Off", "stop"]},
        {"name": "b", "match": ["mic off", " ", "Stop", "go"]},
    ]
    assert ow._build_trigger_prompt_terms() == ["Mic Off", "stop", "go"]


# ── Trigger execution ──────────────────────────────────────────────────────

def test_run_action_trigger_exports_text_env(ow, tmp_path):
    out = tmp_path / "env.txt"
    trig = {
        "name": "dump",
        "command": "/bin/sh",
        "args": ["-c", f'printf "%s|%s|%s" "$OKAWHISP_TEXT" "$OKAWISP_TEXT" "$OKAWHISP_TRIGGER" > {out}'],
    }
    ok, msg = ow._run_action_trigger(trig, "hello world")
    assert ok, msg
    assert out.read_text() == "hello world|hello world|dump"


def test_run_action_trigger_min_chars(ow):
    trig = {"name": "x", "command": "true", "min_chars": 10}
    ok, msg = ow._run_action_trigger(trig, "short")
    assert not ok
    assert "min_chars" in msg


def test_run_action_trigger_without_command(ow):
    ok, msg = ow._run_action_trigger({"name": "x"}, "text")
    assert not ok
    assert "no command" in msg


def test_run_action_trigger_nonzero_exit(ow):
    ok, msg = ow._run_action_trigger({"name": "x", "command": "false"}, "text")
    assert not ok
    assert msg == "exit=1"


# ── Helpers ────────────────────────────────────────────────────────────────

def test_wav_duration(ow, tmp_path):
    path = tmp_path / "half_second.wav"
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 8000)
    assert ow._wav_duration(str(path)) == pytest.approx(0.5)


def test_wav_duration_invalid_file(ow, tmp_path):
    path = tmp_path / "not_a.wav"
    path.write_text("nope")
    assert ow._wav_duration(str(path)) is None


def test_import_has_no_logging_side_effects(ow):
    assert ow.log.handlers == []


# ── Shipped config ─────────────────────────────────────────────────────────

def test_config_example_is_valid_toml(root):
    cfg = tomllib.loads((root / "config.example.toml").read_text())
    assert cfg["recording"]["key"]
    assert "vad" in cfg
    for trig in cfg.get("actions", {}).get("triggers", []):
        assert trig.get("name")
        assert trig.get("command")


# ── Offline model loading ──────────────────────────────────────────────────

class _FakeModel:
    calls: list = []

    def __init__(self, size, local_files_only=False, **kwargs):
        type(self).calls.append(local_files_only)
        if local_files_only:
            raise type(self).error


def test_model_loads_from_cache_first_then_downloads_once(ow):
    class Missing(_FakeModel):
        calls = []
        error = FileNotFoundError("not cached")

    ow._load_whisper_model(Missing, "tiny", device="cpu")
    assert Missing.calls == [True, False]


def test_model_load_error_does_not_trigger_download(ow):
    class Broken(_FakeModel):
        calls = []
        error = RuntimeError("CUDA failed with error out of memory")

    with pytest.raises(RuntimeError):
        ow._load_whisper_model(Broken, "large-v3", device="cuda")
    assert Broken.calls == [True]


def test_torch_not_in_requirements(root):
    """torch must come from the PyTorch CUDA 12 index (install.sh), never from PyPI.

    The default PyPI wheel targets CUDA 13 and breaks CTranslate2 GPU inference
    ("libcublas.so.12 is not found"); listing it here would let `pip install -U -r`
    upgrade it.
    """
    lines = (root / "requirements.txt").read_text().splitlines()
    pkgs = [ln.split("#")[0].split(";")[0].strip().lower() for ln in lines]
    assert not any(p == "torch" or p.startswith(("torch=", "torch>", "torch<")) for p in pkgs)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("CUDA failed with error out of memory", True),
        ("parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal", True),
        ("CUDA out of memory. Tried to allocate 20.00 MiB", True),
        ("Library libcublas.so.12 is not found or cannot be loaded", False),
        ("Invalid input features shape", False),
    ],
)
def test_gpu_failure_detection(ow, message, expected):
    assert ow._is_gpu_failure(RuntimeError(message)) is expected


def test_output_keepalive_can_be_disabled(ow, monkeypatch):
    started = []
    monkeypatch.setattr(ow.threading, "Thread", lambda *a, **k: started.append(k) or type(
        "T", (), {"start": lambda self: None})())
    ow.KEEP_OUTPUT_AWAKE = False
    ow.start_output_keepalive()
    assert started == []
    ow.KEEP_OUTPUT_AWAKE = True
    ow.start_output_keepalive()
    assert started[0]["name"] == "output-keepalive"


def test_keepalive_signal_is_inaudible_but_never_silent(ow):
    import numpy as np
    sig = np.frombuffer(ow._keepalive_signal(), dtype="<i2")
    assert len(sig) == ow.KEEPALIVE_RATE                       # exactly 1 s
    assert np.count_nonzero(sig) > 0.9 * len(sig)              # not digital silence
    assert abs(int(sig[-1]) + (int(sig[1]) - int(sig[0])) - int(sig[0])) <= 2  # loops without a click
    peak_dbfs = 20 * np.log10(np.abs(sig).max() / 32767)
    assert -41 < peak_dbfs < -39
    spectrum = np.abs(np.fft.rfft(sig))
    assert spectrum.argmax() == ow.KEEPALIVE_HZ                # all energy at 10 Hz (1 Hz bins)


def test_ctl_cache_detects_turbo_and_exact_names(root, tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("okawhispctl", root / "okawhispctl.py")
    ctl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctl)
    hub = tmp_path / ".cache" / "huggingface" / "hub"
    (hub / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo").mkdir(parents=True)
    monkeypatch.setattr(ctl.Path, "home", lambda: tmp_path)
    assert ctl._cache_present("faster", "large-v3-turbo")
    assert ctl._cache_present("faster", "turbo")
    assert not ctl._cache_present("faster", "large-v3")


def test_gvariant_string_quoting(ow):
    assert ow._gvariant_str("it's a \\ test\nline") == "'it\\'s a \\\\ test\\nline'"


# ── Tray icon ──────────────────────────────────────────────────────────────

@pytest.fixture
def tray_mod(root):
    import importlib.util
    spec = importlib.util.spec_from_file_location("okawhisp_tray", root / "okawhisp_tray.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tray_menu_label_flattens_and_truncates(tray_mod):
    assert tray_mod.menu_label("hello\n  world") == "hello world"
    assert tray_mod.menu_label("a_b") == "a__b"
    label = tray_mod.menu_label("x" * 100, limit=10)
    assert len(label) == 10 and label.endswith("…")


def test_tray_history_and_click_copies_full_text(tray_mod):
    copied = []
    tray = tray_mod.Tray(copy=lambda t: copied.append(t) or True)
    tray._menu = tray_mod._Menu(tray._clicked)
    tray._menu.LayoutUpdated = lambda *a: None
    for i in range(12):
        tray._add(f"transcript {i}")
    assert len(tray._history) == tray_mod.MAX_ITEMS
    assert tray._history[0] == "transcript 11"            # newest first
    tray._copy_and_log(tray._history[2])
    assert copied == ["transcript 9"]


@pytest.mark.parametrize(
    ("desktop", "urgency", "expected"),
    [("COSMIC", "normal", "critical"), ("pop:COSMIC", "normal", "critical"),
     ("GNOME", "normal", "normal"), ("COSMIC", "low", "low"), ("KDE", "critical", "critical")],
)
def test_server_urgency(ow, monkeypatch, desktop, urgency, expected):
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", desktop)
    assert ow._server_urgency(urgency) == expected


def test_tray_icon_pixmaps(tray_mod):
    pix = tray_mod.icon_pixmaps("ready")
    assert [p[0] for p in pix] == list(tray_mod.ICON_SIZES)
    w, h, data = pix[-1]
    assert len(data) == w * h * 4
    img = tray_mod.render_icon(64, "ready")
    assert img[0, 0, 3] < 0.05            # transparent corner
    assert img[32, 32, 3] > 0.95          # opaque centre
    assert img[32, 1, 0] > 0.9 and img[32, 1, 2] < 0.3   # orange ring at the edge
    rec = tray_mod.render_icon(64, "recording")
    assert rec[32, 32, 0] > 0.85 and rec[32, 32, 1] < 0.3  # red centre


def test_tray_marks_copied_entry(tray_mod):
    tray = tray_mod.Tray(copy=lambda t: True)
    tray._menu = tray_mod._Menu(tray._clicked)
    tray._menu.LayoutUpdated = lambda *a: None
    tray._add("first")
    tray._add("second")
    tray._copied = "first"
    tray._rebuild()
    assert [e["copied"] for e in tray._menu.entries] == [False, True]
    props = [tray._menu._props(e) for e in tray._menu.entries]
    assert props[0]["icon-name"].value == tray_mod.COPY_ICON
    assert "icon-data" in props[1] and "icon-name" not in props[1]


def test_tray_check_png_is_valid(tray_mod):
    data = tray_mod.png_bytes(tray_mod.render_check(32))
    assert data.startswith(b"\x89PNG\r\n\x1a\n") and data.endswith(b"IEND\xaeB`\x82")


# ── Watch mode is opt-in ───────────────────────────────────────────────────
def test_watch_mode_is_off_by_default(ow):
    assert ow.WATCH_ACTIVE is False


@pytest.mark.parametrize("active", [False, True])
def test_recording_leaves_watch_mode_unchanged(ow, monkeypatch, active):
    monkeypatch.setattr(ow, "WATCH_ACTIVE", active)
    monkeypatch.setattr(ow, "_run_voice_input", lambda **kw: None)
    monkeypatch.setattr(ow, "_restore_bt_profile_if_switched", lambda: None)
    monkeypatch.setattr(ow, "_schedule_idle_close", lambda *a, **kw: None)
    monkeypatch.setattr(ow, "_watch_yielded_event", SimpleNamespace(clear=lambda: None, wait=lambda timeout: True))
    ow.do_voice_input()
    assert ow.WATCH_ACTIVE is active


def test_action_finds_commands_in_local_bin(ow, monkeypatch, tmp_path):
    bin_dir = tmp_path / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    script = bin_dir / "okawhispctl"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o755)
    monkeypatch.setattr(ow.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    assert ow._run_action_trigger({"name": "x", "command": "okawhispctl"}, "hi") == (True, "ok")


# ── Hotkey from kernel devices (evdev stubbed) ─────────────────────────────
KEYS = {"KEY_A": 30, "KEY_C": 46, "KEY_LEFTCTRL": 29, "KEY_RIGHTCTRL": 97, "KEY_RIGHTALT": 100, "KEY_PAUSE": 119,
        "KEY_SCROLLLOCK": 70, "EV_KEY": 1, **{f"KEY_F{i}": 200 + i for i in range(1, 13)}}


class FakeKeyboard:
    def __init__(self, name="Keyboard"):
        self.name, self.queue, self.unplugged = name, [], False
        self.r, self.w = os.pipe()

    def fileno(self):
        return self.r

    def capabilities(self):
        return {1: [KEYS["KEY_A"]]}

    def send(self, code, value):
        self.queue.append(SimpleNamespace(type=1, code=KEYS[code], value=value))
        os.write(self.w, b"x")

    def unplug(self):
        self.unplugged = True
        os.write(self.w, b"x")

    def read(self):
        os.read(self.r, 100)
        if self.unplugged:
            raise OSError("No such device")
        events, self.queue = self.queue, []
        return events

    def close(self):
        pass


@pytest.fixture
def hotkey(ow, monkeypatch):
    """Runs the listener with fake devices; yields (devices, recorded modes)."""
    devices, calls = {"/dev/input/event1": FakeKeyboard()}, []
    monkeypatch.setitem(sys.modules, "evdev", SimpleNamespace(
        ecodes=SimpleNamespace(**KEYS), list_devices=lambda: list(devices), InputDevice=lambda path: devices[path]))
    monkeypatch.setattr(ow, "do_voice_input", lambda ptt_mode=False, **kw: calls.append(ptt_mode))
    monkeypatch.setattr(ow, "play_sound", lambda *a, **kw: None)
    monkeypatch.setattr(ow, "RESCAN_S", 0.05)
    ow._recording_ready_event.set()
    ow._recording_stopped_event.set()
    thread = threading.Thread(target=ow.listen_evdev_hotkey, args=("RIGHT_CTRL",))
    thread.start()
    time.sleep(0.1)
    yield devices, calls
    ow.should_exit = True
    thread.join(2)
    assert not thread.is_alive()


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        ([("KEY_RIGHTCTRL", 1), ("KEY_RIGHTCTRL", 0)], [False]),                                 # tap → toggle
        ([("KEY_RIGHTCTRL", 1), ("KEY_C", 1), ("KEY_C", 0), ("KEY_RIGHTCTRL", 0)], []),          # Ctrl+C
        ([("KEY_LEFTCTRL", 1), ("KEY_LEFTCTRL", 0)], []),
        ([("KEY_RIGHTCTRL", 1), None, ("KEY_RIGHTCTRL", 2), ("KEY_RIGHTCTRL", 0)], [True]),      # hold → PTT
    ],
)
def test_right_ctrl_hotkey(hotkey, events, expected):
    devices, calls = hotkey
    for event in events:
        if event is None:
            time.sleep(0.5)
        else:
            devices["/dev/input/event1"].send(*event)
    time.sleep(0.4)
    assert calls == expected


def test_keyboard_connected_later_and_removed(hotkey):
    devices, calls = hotkey
    devices["/dev/input/event9"] = FakeKeyboard("USB")
    time.sleep(0.3)
    devices.pop("/dev/input/event1").unplug()
    time.sleep(0.2)
    devices["/dev/input/event9"].send("KEY_RIGHTCTRL", 1)
    devices["/dev/input/event9"].send("KEY_RIGHTCTRL", 0)
    time.sleep(0.2)
    assert calls == [False]


def test_no_accessible_keyboard(ow, monkeypatch):
    monkeypatch.setitem(sys.modules, "evdev", SimpleNamespace(ecodes=SimpleNamespace(**KEYS), list_devices=list))
    assert ow.listen_evdev_hotkey("RIGHT_CTRL") is False


@pytest.mark.parametrize(("watch", "expected"), [(False, ["close", "open"]), (True, ["open"])])
def test_recording_discards_audio_from_before_the_key_press(ow, monkeypatch, watch, expected):
    calls = []
    monkeypatch.setattr(ow, "WATCH_ACTIVE", watch)
    monkeypatch.setattr(ow, "_close_audio_stream", lambda *a, **kw: calls.append("close"))
    monkeypatch.setattr(ow, "_open_audio_stream", lambda: calls.append("open"))
    monkeypatch.setattr(ow, "_mic_device_info", lambda: "test")
    monkeypatch.setattr(ow, "notify", lambda *a, **kw: None)
    ow._run_voice_input()  # _audio_proc is None → returns after opening
    assert calls == expected


@pytest.mark.parametrize("supported", [True, False])
def test_mp3_plays_without_ffmpeg(ow, monkeypatch, tmp_path, supported):
    mp3 = tmp_path / "start.mp3"
    mp3.write_bytes(b"x")
    played = []

    def no_ffmpeg(*a, **kw):
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(ow.subprocess, "run", no_ffmpeg)
    monkeypatch.setattr(ow, "_paplay_supports_mp3", lambda: supported)
    monkeypatch.setattr(ow, "_spawn_paplay", lambda path, *a, **kw: played.append(path) or True)
    assert ow._play_audio_file(str(mp3)) is supported
    assert played == ([str(mp3)] if supported else [])


# ── Wayland typing ─────────────────────────────────────────────────────────
def test_wayland_paste_presses_keys_in_order(ow, monkeypatch):
    names = ["KEY_LEFTCTRL", "KEY_LEFTSHIFT", "KEY_V"]
    ecodes = SimpleNamespace(EV_KEY=1, **{n: n for n in names})
    events = []
    monkeypatch.setitem(sys.modules, "evdev", SimpleNamespace(ecodes=ecodes))
    monkeypatch.setattr(ow, "_uinput", SimpleNamespace(write=lambda t, c, v: events.append((c, v)), syn=lambda: None))
    ow._press_keys(*names)
    assert events == [(n, 1) for n in names] + [(n, 0) for n in reversed(names)]


def test_wayland_typing_reports_missing_uinput_access(ow, monkeypatch):
    def denied(*keys):
        raise PermissionError("/dev/uinput")

    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setattr(ow, "_press_keys", denied)
    monkeypatch.setattr(ow.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=None))
    assert ow.type_text("hi") is False


def test_vad_falls_back_to_onnx(ow, monkeypatch):
    """PyTorch >= 2.16 has no torch.jit.load."""
    def load(onnx=False):
        if not onnx:
            raise AttributeError("module 'torch.jit' has no attribute 'load'")
        return "onnx-model"

    monkeypatch.setitem(sys.modules, "silero_vad", SimpleNamespace(load_silero_vad=load))
    assert ow.load_vad_model() == "onnx-model"


# ── Desktop portals ────────────────────────────────────────────────────────
@pytest.mark.parametrize(("key", "expected"), [("F9", "F9"), ("pause", "Pause"), ("RIGHT_CTRL", "CTRL+ALT+space")])
def test_portal_trigger(ow, key, expected):
    assert ow._portal_trigger(key) == expected


@pytest.mark.parametrize(
    ("method", "uinput", "portal", "via_portal", "ok"),
    [
        ("auto", True, True, False, True),      # access already set up → keep using it
        ("auto", False, True, True, True),
        ("auto", False, False, False, False),
        ("portal", True, True, True, True),
        ("kernel", False, True, False, False),
    ],
)
def test_wayland_typing_method(ow, monkeypatch, method, uinput, portal, via_portal, ok):
    def open_uinput():
        if not uinput:
            raise PermissionError("/dev/uinput")

    monkeypatch.setattr(ow, "WAYLAND_METHOD", method)
    monkeypatch.setattr(ow, "_open_virtual_keyboard", open_uinput)
    monkeypatch.setattr(ow, "_get_portal", lambda: SimpleNamespace(
        version=lambda name: int(portal), open_keyboard=lambda: None))
    assert (ow._setup_wayland_typing() is None) is ok
    assert ow._typing_via_portal is via_portal


def test_portal_failure_is_reported_as_typing_failure(ow, monkeypatch):
    def denied(codes):
        raise RuntimeError("denied by the user")

    monkeypatch.setitem(sys.modules, "evdev", SimpleNamespace(ecodes=SimpleNamespace(KEY_V=47)))
    monkeypatch.setattr(ow, "_typing_via_portal", True)
    monkeypatch.setattr(ow, "_get_portal", lambda: SimpleNamespace(press_keys=denied))
    with pytest.raises(OSError, match="denied"):
        ow._press_keys("KEY_V")


def test_missing_uinput_access_is_an_oserror(ow, monkeypatch):
    class UInputError(Exception):   # like evdev's
        pass

    def no_access(*a, **kw):
        raise UInputError('"/dev/uinput" cannot be opened for writing')

    ecodes = SimpleNamespace(EV_KEY=1, KEY_ESC=1, KEY_MICMUTE=248)
    monkeypatch.setitem(sys.modules, "evdev", SimpleNamespace(UInput=no_access, ecodes=ecodes))
    with pytest.raises(OSError, match="cannot be opened"):
        ow._open_virtual_keyboard()


def test_mic_check_gives_up_when_the_stream_has_ended(ow, monkeypatch):
    reads = []

    def ended(*a, **kw):
        reads.append(1)
        raise OSError("Audio stream ended (parec terminated)")

    monkeypatch.setattr(ow, "_read_chunk", ended)
    monkeypatch.setattr(ow, "_audio_proc", object())
    assert ow._check_mic_ready(max_wait_s=1.0) is False
    assert len(reads) == 1


def test_wait_for_audio_service_until_it_is_back(ow, monkeypatch):
    results = [1, 1, 0]
    monkeypatch.setattr(ow.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=results.pop(0)))
    assert ow._wait_for_audio_service(timeout=3.0) is True
    assert results == []
