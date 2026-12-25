#!/usr/bin/env python3
# Python requirements: see requirements.txt (installed into a venv by install.sh)
# System: parec (pulseaudio-utils) for audio capture
"""
OkaWhisp - System-Level Voice-to-Text for Any Window
=====================================================

Global hotkey → record microphone → silence detection auto-stops
→ Whisper transcribes → text is typed directly into the active window

Works with Claude Code, any terminal, any editor.

Engines:
  - faster-whisper (default): 4x faster than OpenAI Whisper, CTranslate2
  - openai-whisper: Original OpenAI implementation (local)
  - api: OpenAI-compatible API (OpenAI, Groq, local Whisper server, etc.)

Config File (optional):
  ~/.config/okawhisp/config.toml  →  set defaults, no CLI needed

Usage:
  python okawhisp.py                          # Default: right Ctrl, medium, German
  python okawhisp.py --key F8                 # Different hotkey
  python okawhisp.py --key PAUSE              # Explicit Pause/Break hotkey
  python okawhisp.py --key ALT_GR             # AltGr (not recommended — collides with typing)
  python okawhisp.py --model small            # Smaller model
  python okawhisp.py --language en            # English
  python okawhisp.py --engine openai          # Local OpenAI Whisper
  python okawhisp.py --engine api             # OpenAI-compatible API
  python okawhisp.py --api-url https://api.groq.com/openai/v1 --api-key KEY
  python okawhisp.py --prompt "NestJS, Flutter"  # Context hints
"""

import functools
import subprocess
import threading
import time
import sys
import signal
import argparse
import warnings
import os

import shutil

try:
    import numpy as np
except ImportError:
    print("❌ NumPy not installed. Re-run install.sh (installs all Python deps into a venv).")
    sys.exit(1)
import io
import wave
import logging
import json
import socket
import re
import queue as _queue_mod
import select
import selectors
from pathlib import Path
try:
    import tomllib          # Python 3.11+
except ImportError:
    try:
        import tomli as tomllib   # pip install tomli (fallback for Python < 3.11)
    except ImportError:
        tomllib = None
from ctypes import cdll, c_char_p, c_int, CFUNCTYPE

warnings.filterwarnings("ignore")

# ─── Logging Setup ───────────────────────────────────────────────

LOG_FILE = os.path.expanduser("~/.local/share/okawhisp/okawhisp.log")

_log_formatter = logging.Formatter(
    fmt="%(asctime)s.%(msecs)03d  %(levelname)-7s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

log = logging.getLogger("okawhisp")
log.setLevel(logging.DEBUG)


def _setup_logging():
    """Attach file (rotating, DEBUG) and console (INFO) handlers.

    Called from main() so that importing this module (e.g. in tests) has no
    side effects on the user's home directory.
    """
    from logging.handlers import RotatingFileHandler
    if log.handlers:
        return
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    fh = RotatingFileHandler(LOG_FILE, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8")
    fh.setFormatter(_log_formatter)
    fh.setLevel(logging.DEBUG)
    log.addHandler(fh)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(_log_formatter)
    ch.setLevel(logging.INFO)
    log.addHandler(ch)

# ─── Configuration ───────────────────────────────────────────────

# Whisper requirements (final target values)
SAMPLE_RATE = 16000         # Whisper requires 16kHz
CHUNK_SIZE = 1024           # ~64ms per chunk (at 16kHz)

# Input device override (read from config.toml [recording] section).
# None = PulseAudio/PipeWire default source. Can be a PulseAudio source name
# (e.g. "bluez_input.XX:XX:XX:XX:XX:XX" for a specific Bluetooth mic).
INPUT_DEVICE = None

MODEL_SIZE = "medium"       # medium = best balance for RTX 3060 Ti
LANGUAGE = "de"             # German as default (None = auto-detect)
ENGINE = "faster"           # faster-whisper or openai
BEAM_SIZE = 5               # Beam search for better quality
INITIAL_PROMPT = None       # Context prompt for technical terms
# CPU fallback when the GPU runs out of memory (e.g. while gaming).
# Measured: large-v3 int8 on CPU ≈ 0.2× realtime (60 s audio → ~12 s), so
# 180 s audio → ~40 s wait.  Longer recordings are not attempted.  0 = off.
CPU_FALLBACK_MAX_S = 180
CPU_FALLBACK_THREADS = 8        # 8 was faster than 16 in benchmarks
CPU_FALLBACK_UNLOAD_S = 300     # free the ~3 GB RAM CPU model after 5 min idle
SILENCE_THRESHOLD = 200     # RMS threshold for silence (Jabra BT: speech ~220 RMS)
SILENCE_DURATION = 2.0      # Seconds of silence until auto-stop (RMS fallback)
MIN_RECORD_SECONDS = 1.0    # Minimum recording duration
MAX_RECORD_SECONDS = 120    # No-speech timeout (recording stops if no speech within this)
MAX_RECORD_SECONDS_ABSOLUTE = 360  # Hard limit — even with active speech (6 min)

# ── silero-vad (Voice Activity Detection) ───────────────────────
# Replaces RMS threshold with ML-based speech recognition.
# No calibration tuning needed — works automatically.
VAD_ENABLED = True          # True = silero-vad, False = RMS fallback
VAD_THRESHOLD = 0.5         # Speech probability threshold (0.0–1.0)
VAD_MIN_SILENCE_MS = 2500   # Silence after last speech until auto-stop
VAD_MIN_SPEECH_MS  = 200    # Minimum speech before stop counter activates
VAD_CHUNK_SAMPLES  = 512    # silero requires exactly 512 samples at 16kHz (32ms)


# Custom sounds (played if available)
# Sounds: automatically loaded from ~/.local/share/okawhisp/sounds/ (by installer)
_SOUND_DIR = Path.home() / ".local" / "share" / "okawhisp" / "sounds"
CUSTOM_RECORD_START_SOUND = str(_SOUND_DIR / "start.mp3") if (_SOUND_DIR / "start.mp3").exists() else None
CUSTOM_RECORD_END_SOUND = str(_SOUND_DIR / "stop.mp3") if (_SOUND_DIR / "stop.mp3").exists() else None
# Keep the default output device awake with an inaudible stream.
# Sinks that wake from suspend (HDMI monitors, Bluetooth speakers, USB DACs,
# especially after resume from sleep) drop the first ~0.5–1 s of audio, which
# swallows the short start sound completely.  [sounds] keep_output_awake = false
# turns this off.
KEEP_OUTPUT_AWAKE = True

# ── Desktop feedback ─────────────────────────────────────────────
NOTIFY_SECONDS = 2         # [notifications] seconds — status notifications ("Recording", ...)
TRANSCRIPT_NOTIFY_S = 20   # [notifications] transcript_seconds — full-text notification (0 = off)
TRAY_ENABLED = True        # [tray] enabled — tray icon with the recent transcripts
_tray = None               # okawhisp_tray.Tray once started
_last_transcript_notification = 0

# ── OpenAI-compatible API (engine=api) ───────────────────────────
# Works with: OpenAI, Groq, local whisper.cpp server, etc.
WHISPER_API_BASE_URL = "https://api.openai.com/v1"
WHISPER_API_KEY      = os.environ.get("OPENAI_API_KEY", "")
WHISPER_API_MODEL    = "whisper-1"

# ─── Config File ─────────────────────────────────────────────────

def load_config() -> dict:
    """Load ~/.config/okawhisp/config.toml (or ~/.okawhisp.toml).

    Returns empty dict if no config file found or TOML not available.
    CLI arguments always take precedence over config file values.

    Example config.toml:
        [recording]
        key = "RIGHT_CTRL"
        model = "large-v3"
        language = "de"
        engine = "faster"

        [vad]
        enabled = true
        threshold = 0.5
        min_silence_ms = 2500

        [sounds]
        start = "/pfad/zu/start.mp3"
        stop  = "/pfad/zu/stop.mp3"

        [api]
        base_url = "https://api.groq.com/openai/v1"
        api_key  = "gsk_..."
        model    = "whisper-large-v3"
    """
    if tomllib is None:
        return {}
    config_paths = [
        Path.home() / ".config" / "okawhisp" / "config.toml",
        Path.home() / ".okawhisp.toml",
    ]
    for path in config_paths:
        if path.exists():
            try:
                with open(path, "rb") as f:
                    cfg = tomllib.load(f)
                log.info(f"  ⚙️  Config loaded: {path}")
                return cfg
            except Exception as e:
                log.warning(f"  ⚠️  Config error ({path}): {e}")
    return {}

# ─── Global Variables ────────────────────────────────────────────

model = None
should_exit = False
engine_type = "faster"
_vad_model = None           # silero-vad model (loaded at startup)

# Lock instead of bool: prevents race condition on rapid hotkey presses
# (bool check + set is not atomic).
_recording_lock = threading.Lock()
_ptt_stop_requested = False  # PTT mode: stop when key released

# Persistent parec subprocess; opened/closed on demand.
# Starts "warm" and closes after idle timeout (privacy + GNOME mic indicator).
_audio_proc = None       # subprocess.Popen running parec
_audio_stream = None     # alias for _audio_proc (record functions use this)
_audio_epoch = 0         # incremented on each _open_audio_stream(); guards against
                         # watch-loop closing a stream opened by the recording thread

# Idle close policy (requested): 60s after app start and 60s after each recording stop.
IDLE_CLOSE_SECONDS = 60
_idle_close_timer = None
_idle_timer_lock = threading.Lock()

CONTROL_SOCKET_PATH = str(Path.home() / ".local" / "share" / "okawhisp" / "control.sock")

COMPUTE_TYPE = None       # GPU precision for faster-whisper (None = float16)

WATCH_ACTIVE = False     # opt-in: [watch] enabled = true, or `okawhisp watch start`
WATCH_UNTIL_TS = None

ACTION_TRIGGERS = []
ACTION_COOLDOWN_MS = 2500
AUTO_PROMPT_FROM_TRIGGERS = True

# Trigger matching guardrails
CONTEXT_MATCH_WATCH_ONLY = True
REQUIRE_COMMAND_PREFIX = True

_trigger_last_fire = {}

WATCH_MAX_SEGMENT_MS = 10000
WATCH_SILENCE_MS     = 1200  # VAD silence after last speech to end a watch segment
WATCH_MIN_SEGMENT_MS = 600   # Minimum segment length to bother transcribing
WATCH_SUSPENDED = False

# Queue for non-blocking watch-mode transcription
_watch_transcribe_queue = _queue_mod.Queue(maxsize=4)

# ─── Trigger payload-extraction patterns (shared across watch + record paths) ──
# Removing the command phrase before typing the remaining text.
_PAT_TYPE_TO_ACTIVE = (
    r"\b(?:type|write|tippe?|schreib(?:e)?|diktier(?:e)?)\b"
    r"\s*(?:(?:ins?|das)\s+)?(?:aktiv\w*\s+)?(?:hier|here|direkt|aktiv\w*|fenster|window)\b"
)
_PAT_TYPE_TO_TELEGRAM = (
    r"\b(?:send|type|write|sende|schick(?:e|en)?|übertrag(?:e|en)?|übermittle|schreib(?:e)?)\b"
    r"\s*(?:an\s+|zu\s+|nach\s+|to\s+)?\btelegramm?\b"
    r"|\b(?:go\s+to|open)\b\s*\btelegramm?\b"
)

# Signals for event-based chime timing
_recording_ready_event = threading.Event()
_recording_stopped_event = threading.Event()
_watch_yielded_event = threading.Event()  # set by watch-loop when it stops reading (WATCH_SUSPENDED)

# ─── ALSA error suppression (once at startup) ──────────────
# IMPORTANT: Set only ONCE, not on every recording!
# Setting multiple times causes SEGV crashes
try:
    ERROR_HANDLER_FUNC = CFUNCTYPE(None, c_char_p, c_int, c_char_p, c_int, c_char_p)
    def py_error_handler(filename, line, function, err, fmt):
        pass
    c_error_handler = ERROR_HANDLER_FUNC(py_error_handler)
    asound = cdll.LoadLibrary('libasound.so.2')
    asound.snd_lib_error_set_handler(c_error_handler)
except (OSError, AttributeError):
    pass  # ALSA not available (Wayland-only, non-Linux, etc.)


def load_model_faster_whisper(model_size, device):
    """Load faster-whisper model (4x faster than OpenAI)"""
    from faster_whisper import WhisperModel

    compute_type = (COMPUTE_TYPE or "float16") if device == "cuda" else "int8"
    return _load_whisper_model(WhisperModel, model_size, device=device,
                               compute_type=compute_type, cpu_threads=4)


def _load_whisper_model(model_cls, model_size, **kwargs):
    """Load from the local Hugging Face cache first (no network access).

    Only if the model is not cached yet is it downloaded once.  This keeps
    the daemon fully offline after installation.
    """
    try:
        return model_cls(model_size, local_files_only=True, **kwargs)
    except FileNotFoundError:
        # huggingface_hub.errors.LocalEntryNotFoundError (a FileNotFoundError):
        # the model is not cached yet.  Any other error (e.g. CUDA OOM) is
        # re-raised and must not trigger a download.
        log.info(f"  Model '{model_size}' not in local cache — downloading once...")
        return model_cls(model_size, **kwargs)


def load_model_openai_whisper(model_size, device):
    """Load original OpenAI Whisper model"""
    import whisper
    return whisper.load_model(model_size, device=device)


def load_vad_model():
    """Loads the silero-vad model (runs on CPU — tiny model, ~1MB).

    Returns the model or None if import fails.
    """
    global _vad_model
    try:
        from silero_vad import load_silero_vad
        try:
            _vad_model = load_silero_vad()
            _vad_model.eval()
        except Exception as e:
            # Newer PyTorch versions no longer load TorchScript models. The ONNX
            # variant gives the same result; onnxruntime comes with faster-whisper.
            log.info(f"  silero-vad: TorchScript not usable ({e}) — using ONNX")
            _vad_model = load_silero_vad(onnx=True)
        log.info("  ✅ silero-vad loaded (VAD active)")
        return _vad_model
    except Exception as e:
        log.warning(f"  ⚠️  silero-vad not available: {e} → RMS-Fallback")
        return None


WHISPER_SERVER_URL = "http://127.0.0.1:8181"


def transcribe_via_server(audio_np):
    """Transcription via whisper-server (GPU, shared). Returns None if not reachable."""
    try:
        import urllib.request
        import base64
        import json

        audio_b64 = base64.b64encode(audio_np.tobytes()).decode()
        payload = json.dumps({
            "audio_b64": audio_b64,
            "language": LANGUAGE or "auto",
            "beam_size": BEAM_SIZE,
        }).encode()

        req = urllib.request.Request(
            f"{WHISPER_SERVER_URL}/transcribe_numpy",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read())
            return result.get("text", "").strip(), result.get("language", "?")
    except Exception:
        return None


def transcribe_faster_whisper(audio_np):
    """Transcription with faster-whisper — prefers whisper-server (GPU shared),
    falls back to local instance if server not reachable."""

    # Try server first (model already loaded, GPU)
    result = transcribe_via_server(audio_np)
    if result is not None:
        return result

    # Local fallback (model must be loaded)
    if model is None:
        return "", "?"

    return _run_faster_whisper(model, audio_np)


_cpu_model = None
_cpu_model_lock = threading.Lock()
_cpu_unload_timer = None


def _unload_cpu_model():
    global _cpu_model
    with _cpu_model_lock:
        if _cpu_model is not None:
            _cpu_model = None
            import gc
            gc.collect()
            log.info("  🧮 CPU fallback model unloaded (idle)")


def transcribe_on_cpu(audio_np):
    """Transcribe with a CPU copy of the faster-whisper model.

    Used when the GPU is out of memory.  Same model → same quality, only
    slower.  The CPU model is loaded on demand (~2 s) and unloaded again
    after CPU_FALLBACK_UNLOAD_S of inactivity to free its RAM.
    """
    global _cpu_model, _cpu_unload_timer
    with _cpu_model_lock:
        if _cpu_unload_timer is not None:
            _cpu_unload_timer.cancel()
            _cpu_unload_timer = None
        if _cpu_model is None:
            from faster_whisper import WhisperModel
            t0 = time.time()
            _cpu_model = _load_whisper_model(WhisperModel, MODEL_SIZE, device="cpu",
                                             compute_type="int8",
                                             cpu_threads=CPU_FALLBACK_THREADS)
            log.info(f"  🧮 CPU fallback model '{MODEL_SIZE}' loaded in {time.time() - t0:.1f}s")
        try:
            return _run_faster_whisper(_cpu_model, audio_np)
        finally:
            _cpu_unload_timer = threading.Timer(CPU_FALLBACK_UNLOAD_S, _unload_cpu_model)
            _cpu_unload_timer.daemon = True
            _cpu_unload_timer.start()


def _run_faster_whisper(m, audio_np):
    segments, info = m.transcribe(
        audio_np,
        language=LANGUAGE,
        beam_size=BEAM_SIZE,
        initial_prompt=INITIAL_PROMPT,
        vad_filter=True,
        vad_parameters=dict(
            min_silence_duration_ms=500,
            speech_pad_ms=300,
        ),
        no_speech_threshold=0.5,
        condition_on_previous_text=True,
        repetition_penalty=1.2,
    )

    text = " ".join(segment.text.strip() for segment in segments)
    detected_lang = info.language if info else "?"
    return text.strip(), detected_lang


def transcribe_openai_whisper(audio_np):
    """Transcription with original OpenAI Whisper"""
    result = model.transcribe(
        audio_np,
        language=LANGUAGE,
        beam_size=BEAM_SIZE,
        initial_prompt=INITIAL_PROMPT,
        fp16=True if hasattr(model, 'device') and model.device.type == "cuda" else False,
        no_speech_threshold=0.5,
        condition_on_previous_text=True,
    )
    return result['text'].strip(), result.get('language', '?')


def transcribe_via_api(audio_np):
    """Transcription via OpenAI-compatible API.

    Works with:
      - OpenAI (api.openai.com)        → WHISPER_API_MODEL = "whisper-1"
      - Groq   (api.groq.com/openai/v1) → WHISPER_API_MODEL = "whisper-large-v3"
      - local whisper.cpp server        → WHISPER_API_BASE_URL = "http://localhost:8080"
      - any other OpenAI-compatible endpoint

    Configuration via config file [api] or --api-url / --api-key CLI args.
    API key can also be set as environment variable OPENAI_API_KEY.
    """
    try:
        import urllib.request
        import urllib.error
        import json

        # Write audio as WAV to in-memory buffer
        wav_buf = io.BytesIO()
        with wave.open(wav_buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)   # int16
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes((audio_np * 32768).astype(np.int16).tobytes())
        wav_buf.seek(0)
        audio_bytes = wav_buf.read()

        # Build multipart/form-data manually (no requests needed)
        boundary = "voicetype_boundary_xk29"
        def field(name, value):
            return (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
                    f'{value}\r\n').encode()
        def file_field(name, filename, content_type, data):
            header = (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
                      f'filename="{filename}"\r\nContent-Type: {content_type}\r\n\r\n').encode()
            return header + data + b'\r\n'

        body = (field("model", WHISPER_API_MODEL) +
                field("response_format", "json"))
        if LANGUAGE:
            body += field("language", LANGUAGE)
        if INITIAL_PROMPT:
            body += field("prompt", INITIAL_PROMPT)
        body += file_field("file", "audio.wav", "audio/wav", audio_bytes)
        body += f"--{boundary}--\r\n".encode()

        url = f"{WHISPER_API_BASE_URL.rstrip('/')}/audio/transcriptions"
        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        if WHISPER_API_KEY:
            headers["Authorization"] = f"Bearer {WHISPER_API_KEY}"

        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read())
            text = result.get("text", "").strip()
            lang = result.get("language", LANGUAGE or "?")
            return text, lang

    except Exception as e:
        log.error(f"  [api] ❌ API transcription failed: {e}")
        raise


def _pactl_out(*args) -> str | None:
    """Run pactl with C locale (stable English output). Returns stdout or None."""
    try:
        r = subprocess.run(['pactl', *args], capture_output=True, text=True, timeout=2,
                           env={**os.environ, 'LC_ALL': 'C'})
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _output_sink_snapshot() -> dict:
    """Default output sink: name, state, sample spec, mute, volume.

    Taken right before a feedback sound starts, so that a missing sound can
    be explained from the log afterwards (muted sink, wrong device, ...).
    """
    snap = {'sink': _pactl_out('get-default-sink') or '?', 'state': '?', 'spec': '?',
            'muted': None, 'volume': None}
    for line in (_pactl_out('list', 'short', 'sinks') or '').splitlines():
        cols = line.split('\t')
        if len(cols) >= 5 and cols[1] == snap['sink']:
            snap['spec'], snap['state'] = cols[3], cols[4]
            break
    mute = _pactl_out('get-sink-mute', '@DEFAULT_SINK@') or ''
    if 'yes' in mute:
        snap['muted'] = True
    elif 'no' in mute:
        snap['muted'] = False
    m = re.search(r'(\d+)%', _pactl_out('get-sink-volume', '@DEFAULT_SINK@') or '')
    if m:
        snap['volume'] = int(m.group(1))
    return snap


def _wav_duration(path: str) -> float | None:
    try:
        with wave.open(path, 'rb') as wf:
            return wf.getnframes() / float(wf.getframerate())
    except Exception:
        return None


def _pdeathsig_term():
    """preexec_fn: let the kernel terminate the child when the daemon dies."""
    try:
        cdll.LoadLibrary("libc.so.6").prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except OSError:
        pass


# What the keep-alive stream plays: a 10 Hz sine at -40 dBFS.  Pure digital
# silence is not enough: monitors, TVs and receivers mute their amplifier
# after a few minutes of all-zero samples and need ~1 s of real signal to
# unmute — the first sound after a long pause was lost although the sink was
# running.  10 Hz is far below human hearing (and what small speakers can
# reproduce), so the tone is inaudible but the signal is never "silent".
KEEPALIVE_RATE = 8000
KEEPALIVE_HZ = 10
KEEPALIVE_DBFS = -40


def _keepalive_signal() -> bytes:
    """One second of the keep-alive tone (whole periods, so it loops seamlessly), s16le mono."""
    t = np.arange(KEEPALIVE_RATE) / KEEPALIVE_RATE
    amp = 32767 * 10 ** (KEEPALIVE_DBFS / 20)
    return (amp * np.sin(2 * np.pi * KEEPALIVE_HZ * t)).astype("<i2").tobytes()


def _output_keepalive_loop():
    """Play an inaudible tone to the default sink for as long as the daemon runs.

    The stream has no fixed target, so PipeWire/PulseAudio moves it along when
    the default output changes (e.g. a Bluetooth speaker connects).  If pacat
    exits (audio server restart, resume from sleep) it is restarted.
    """
    cmd = ["pacat", "--playback", "--raw", "--format=s16le", f"--rate={KEEPALIVE_RATE}", "--channels=1",
           "--latency-msec=500", "--client-name=OkaWhisp",
           "--stream-name=OkaWhisp keeps output awake (inaudible 10 Hz)",
           "--property=media.role=event"]
    signal_1s = _keepalive_signal()
    failures = 0
    while not should_exit:
        started = time.monotonic()
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.PIPE, preexec_fn=_pdeathsig_term)
            if failures == 0:
                log.info("  🔈 Output keep-alive running (inaudible tone keeps the speaker awake)")
            try:
                while not should_exit:
                    proc.stdin.write(signal_1s)   # blocks: pacat consumes it in real time
                    proc.stdin.flush()
            except OSError:   # BrokenPipeError: pacat exited
                pass
            try:
                proc.stdin.close()
            except OSError:
                pass
            err = proc.stderr.read()
            proc.wait()
        except FileNotFoundError:
            log.warning("  🔈 pacat not found — output keep-alive disabled (start sounds may be cut off)")
            return
        except Exception as e:
            err = str(e).encode()
        if should_exit:
            return
        failures = failures + 1 if time.monotonic() - started < 10 else 1
        log.warning(f"  🔈 Output keep-alive stopped ({(err or b'').decode(errors='replace').strip() or 'no error'})"
                    " — restarting")
        time.sleep(min(30, 2 * failures))


def start_output_keepalive():
    if KEEP_OUTPUT_AWAKE:
        threading.Thread(target=_output_keepalive_loop, daemon=True, name="output-keepalive").start()


def _spawn_paplay(path: str, label: str, blocking: bool = False) -> bool:
    """Play a file via paplay and log outcome + output-device state.

    Logs one line per sound: target sink, its state before playback, mute,
    volume, paplay exit code and duration.  Anything suspicious (muted,
    volume 0, paplay error, ended much earlier than the file length) is
    logged as WARNING so missing feedback sounds can be traced afterwards.
    """
    snap = _output_sink_snapshot()
    expected = _wav_duration(path)
    t0 = time.monotonic()
    try:
        proc = subprocess.Popen(['paplay', path],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except FileNotFoundError:
        log.warning(f"  Sound[{label}]: paplay not found")
        return False

    def _report():
        try:
            _, err = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, err = proc.communicate()
            err = (err or b'') + b' [killed after 15s timeout]'
        elapsed = time.monotonic() - t0
        err_txt = (err or b'').decode(errors='replace').strip()

        vol = f"{snap['volume']}%" if snap['volume'] is not None else '?'
        mute = {True: 'MUTED', False: 'unmuted', None: 'mute=?'}[snap['muted']]
        line = (f"  🔊 Sound[{label}] {os.path.basename(path)} → {snap['sink']} "
                f"({snap['state']}, {snap['spec']}, {mute}, vol {vol}) "
                f"| paplay rc={proc.returncode} in {elapsed:.2f}s")

        problems = []
        if snap['muted']:
            problems.append("output sink is MUTED")
        if snap['volume'] == 0:
            problems.append("output volume is 0%")
        if proc.returncode != 0:
            problems.append(f"paplay failed: {err_txt or 'no stderr'}")
        elif expected and elapsed < expected * 0.5:
            problems.append(f"ended early (file is {expected:.2f}s)")
        if snap['sink'] == '?':
            problems.append("no default sink")

        if problems:
            log.warning(line + " ⚠️  " + "; ".join(problems))
        else:
            log.info(line)

    if blocking:
        _report()
    else:
        threading.Thread(target=_report, daemon=True, name=f"sound-{label}").start()
    return True


def _play_pcm_sound(samples, sample_rate=44100, label: str = "pcm"):
    """Plays a short PCM signal via paplay (routes through PipeWire correctly)."""
    if samples is None or len(samples) == 0:
        return False

    try:
        pcm = np.clip(samples, -1.0, 1.0)
        pcm_bytes = (pcm * 32767).astype(np.int16).tobytes()

        # Write WAV to temp file and play via paplay
        wav_path = os.path.join(os.path.dirname(LOG_FILE), ".tmp_sound.wav")
        with wave.open(wav_path, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)
        return _spawn_paplay(wav_path, label)
    except Exception as e:
        log.warning(f"  Sound: PCM playback failed: {e}")
        return False


@functools.lru_cache(maxsize=1)
def _paplay_supports_mp3() -> bool:
    """True if paplay plays MP3 itself (libsndfile >= 1.1)."""
    try:
        r = subprocess.run(["paplay", "--list-file-formats"], capture_output=True, text=True, timeout=5)
        return "MPEG-1/2 Audio" in r.stdout
    except Exception:
        return False


def _play_audio_file(file_path, blocking: bool = False, label: str = "file"):
    """Play an audio file via paplay (PulseAudio/PipeWire).

    paplay routes through PipeWire → correct output device regardless of
    which sink is active (headset, speakers, HDMI).
    """
    if not file_path or not os.path.isfile(file_path):
        return False

    # paplay handles WAV/OGA natively; convert MP3 to WAV if needed.
    play_path = file_path
    if file_path.lower().endswith('.mp3'):
        wav_path = file_path.rsplit('.', 1)[0] + '.wav'
        if not os.path.isfile(wav_path):
            try:
                subprocess.run(
                    ['ffmpeg', '-i', file_path, '-y', wav_path],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
                )
            except Exception as e:
                if not _paplay_supports_mp3():
                    log.warning(f"  Sound: ffmpeg convert failed: {e}")
                    return False
                wav_path = file_path  # no ffmpeg needed
        play_path = wav_path

    return _spawn_paplay(play_path, label, blocking=blocking)


def _switch_click_sound(sample_rate=44100):
    """Short mechanical switch click for recording start."""
    duration = 0.06
    length = int(sample_rate * duration)
    signal = np.zeros(length, dtype=np.float32)

    def add_pulse(start_ms, freq, amp, decay):
        start = int(sample_rate * (start_ms / 1000.0))
        pulse_len = int(sample_rate * 0.02)
        if start >= length:
            return
        end = min(length, start + pulse_len)
        t = np.arange(end - start) / sample_rate
        pulse = amp * np.sin(2 * np.pi * freq * t) * np.exp(-decay * t)
        signal[start:end] += pulse.astype(np.float32)

    # Double pulse creates the "switch" character instead of a simple beep.
    add_pulse(start_ms=0.0, freq=2200, amp=0.55, decay=170)
    add_pulse(start_ms=9.0, freq=1350, amp=0.40, decay=180)

    # Slight noise trace for haptic click impression.
    noise_len = int(sample_rate * 0.012)
    if noise_len > 0:
        noise = np.random.normal(0, 1, noise_len).astype(np.float32)
        noise *= np.exp(-np.linspace(0, 12, noise_len)).astype(np.float32)
        signal[:noise_len] += noise * 0.12

    return signal * 0.38


def _soft_end_buzzer_sound(sample_rate=44100):
    """Soft electronic end tone (subtle buzzer)."""
    duration = 0.24
    n = int(sample_rate * duration)
    t = np.arange(n, dtype=np.float32) / sample_rate

    # Soft down-sweep: signals "end" without sounding harsh.
    freq = np.linspace(780.0, 620.0, n, dtype=np.float32)
    phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate

    main = np.sin(phase)
    detuned = np.sin(phase * 1.012)
    harmonic = np.sin(phase * 2.0)
    am = 0.9 + 0.1 * np.sin(2 * np.pi * 26.0 * t)

    signal = (0.68 * main + 0.22 * detuned + 0.10 * harmonic) * am

    attack = np.clip(t / 0.015, 0.0, 1.0)
    release = np.exp(-np.clip(t - 0.06, 0.0, None) * 11.5)
    envelope = attack * release

    return (signal * envelope * 0.30).astype(np.float32)


def _mic_error_sound(sample_rate=44100):
    """Short descending two-tone error signal: mic not ready / unavailable."""
    segments = []
    for freq in (880, 620):
        n = int(sample_rate * 0.07)
        t = np.arange(n, dtype=np.float32) / sample_rate
        env = np.exp(-t * 28.0)
        segments.append(np.sin(2 * np.pi * freq * t) * env * 0.38)
    gap = np.zeros(int(sample_rate * 0.015), dtype=np.float32)
    return np.concatenate([segments[0], gap, segments[1]])


def _startup_ready_sound(sample_rate=44100):
    """Short ascending three-note arpeggio: system ready / watch active."""
    segments = []
    for freq in (523, 659, 784):   # C5 → E5 → G5
        n = int(sample_rate * 0.08)
        t = np.arange(n, dtype=np.float32) / sample_rate
        env = np.exp(-t * 18.0)
        segments.append(np.sin(2 * np.pi * freq * t) * env * 0.32)
        segments.append(np.zeros(int(sample_rate * 0.025), dtype=np.float32))
    return np.concatenate(segments)


def play_sound(sound_name, blocking: bool = False):
    """Play feedback sound via paplay (PipeWire-routed).

    Priority: custom file → synthetic sound → system sound.
    """
    custom_file_map = {
        "record_start": CUSTOM_RECORD_START_SOUND,
        "record_end": CUSTOM_RECORD_END_SOUND,
    }

    # 1) Custom sound files (user-provided).
    if _play_audio_file(custom_file_map.get(sound_name), blocking=blocking, label=sound_name):
        return

    # 2) Synthetic sounds as fallback.
    synthetic_sounds = {
        "record_start": _switch_click_sound,
        "record_end": _soft_end_buzzer_sound,
        "mic_error": _mic_error_sound,
        "startup_ready": _startup_ready_sound,
    }

    builder = synthetic_sounds.get(sound_name)
    if builder is not None and _play_pcm_sound(builder(), label=sound_name):
        return

    # 3) System sounds (last resort).
    sound_path = f'/usr/share/sounds/freedesktop/stereo/{sound_name}.oga'
    _spawn_paplay(sound_path, sound_name, blocking=blocking)


def _server_urgency(urgency: str) -> str:
    """Urgency to send so the notification server honours our timeout.

    COSMIC shows "normal" notifications for its own short, fixed time but
    honours the timeout of "critical" ones.  Elsewhere (GNOME keeps critical
    notifications until dismissed) the urgency is sent unchanged.
    """
    if urgency == "normal" and "COSMIC" in os.environ.get("XDG_CURRENT_DESKTOP", "").upper():
        return "critical"
    return urgency


_NOTIFY_DBUS = ["--session", "--dest", "org.freedesktop.Notifications",
                "--object-path", "/org/freedesktop/Notifications"]
_URGENCY_LEVEL = {"low": 0, "normal": 1, "critical": 2}


def _gvariant_str(value: str) -> str:
    """Quote a Python string as a GVariant text-format string for gdbus."""
    return "'" + (value.replace("\\", "\\\\").replace("'", "\\'")
                  .replace("\n", "\\n")) + "'"


def _gdbus_notify_cmd(title: str, body: str, urgency: str, timeout_ms: int) -> list[str]:
    level = _URGENCY_LEVEL.get(_server_urgency(urgency), 1)
    return ["gdbus", "call", *_NOTIFY_DBUS, "--method", "org.freedesktop.Notifications.Notify",
            "OkaWhisp", "0", "audio-input-microphone", _gvariant_str(title), _gvariant_str(body),
            "[]", f"{{'urgency': <byte {level}>}}", str(timeout_ms)]


def notify(title, message, urgency="normal"):
    """Send a desktop notification (optional, fire-and-forget).

    Uses notify-send if installed, otherwise talks to the notification
    daemon directly via gdbus (notify-send is missing on some distros,
    e.g. Pop!_OS/COSMIC).
    """
    timeout_ms = 8000 if urgency == "critical" else NOTIFY_SECONDS * 1000
    if shutil.which('notify-send'):
        cmd = ['notify-send', '-a', 'OkaWhisp', '-u', _server_urgency(urgency), '-t', str(timeout_ms),
               title, message]
    elif shutil.which('gdbus'):
        cmd = _gdbus_notify_cmd(title, message, urgency, timeout_ms)
    else:
        return
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def copy_to_clipboard(text: str) -> bool:
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-copy"):
        cmd = ["wl-copy"]
    elif shutil.which("xclip"):
        cmd = ["xclip", "-selection", "clipboard"]
    elif shutil.which("xsel"):
        cmd = ["xsel", "--clipboard", "--input"]
    else:
        return False
    try:
        subprocess.run(cmd, input=text.encode("utf-8"), check=True, timeout=5)
        return True
    except Exception as e:
        log.warning(f"  Clipboard copy failed: {e}")
        return False


def _active_window_name() -> str | None:
    """Title of the focused window — X11 only.

    Wayland compositors (COSMIC, GNOME, KDE) do not expose the focused window
    to other programs; xdotool would only see XWayland windows and could name
    the wrong one, so nothing is returned there.
    """
    if os.environ.get("XDG_SESSION_TYPE") != "x11" or not shutil.which("xdotool"):
        return None
    try:
        r = subprocess.run(["xdotool", "getactivewindow", "getwindowname"],
                           capture_output=True, text=True, timeout=2)
        return (r.stdout.strip() or None) if r.returncode == 0 else None
    except Exception:
        return None


def notify_transcript(text: str, title: str = "💚 Transcription done", window: str | None = None):
    """Show the full transcript for TRANSCRIPT_NOTIFY_S seconds.

    Title emoji: COSMIC draws ✅ and 🟢 as grey outlines (font fallback picks
    Noto Sans Symbols2); 💚 and 🔴 keep their colour.

    The previous transcript notification is closed first so they do not pile
    up.  (Passing its id as replaces_id does not work on COSMIC: once a
    notification has left the screen, "replacing" it only updates the
    notification centre and no popup appears.)
    """
    global _last_transcript_notification
    if TRANSCRIPT_NOTIFY_S <= 0:
        return
    if window:
        title = f"{title} → {window}"
    if not shutil.which("gdbus"):
        notify(title, text)
        return
    # Blank first line separates the transcript from the title; the body is markup.
    body = "\n" + text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    try:
        if _last_transcript_notification:
            subprocess.run(["gdbus", "call", *_NOTIFY_DBUS,
                            "--method", "org.freedesktop.Notifications.CloseNotification",
                            str(_last_transcript_notification)], capture_output=True, timeout=5)
        r = subprocess.run(_gdbus_notify_cmd(title, body, "normal", TRANSCRIPT_NOTIFY_S * 1000),
                           capture_output=True, text=True, timeout=5)
        m = re.search(r"uint32 (\d+)", r.stdout)
        if m:
            _last_transcript_notification = int(m.group(1))
    except Exception as e:
        log.debug(f"  Transcript notification failed: {e}")


def start_tray():
    """Start the tray icon (recent transcripts, click to copy) if possible."""
    global _tray
    if not TRAY_ENABLED:
        return
    try:
        import okawhisp_tray
    except ImportError as e:
        log.warning(f"  Tray icon disabled: {e} (re-run the installer)")
        return
    _tray = okawhisp_tray.Tray(copy=copy_to_clipboard)
    _tray.start()


def _is_gpu_failure(exc: BaseException) -> bool:
    """True for CUDA errors that the CPU fallback can work around.

    Besides a plain "out of memory", CTranslate2 often reports a full GPU as
    "parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal"
    (seen while a game used most of the VRAM).
    """
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerror" in msg or "cuda failed" in msg


def _gpu_memory_summary() -> str:
    """Short 'used/total + top GPU consumers' line from nvidia-smi, or ''."""
    try:
        mem = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=3).stdout.strip().splitlines()[0]
        used, total = [int(x) for x in mem.split(',')]
        apps = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=3).stdout.strip().splitlines()
        top = []
        for line in apps:
            pid, name, mib = [x.strip() for x in line.split(',')]
            label = "OkaWhisp" if int(pid) == os.getpid() else os.path.basename(name)
            top.append((int(mib), label))
        top.sort(reverse=True)
        parts = ", ".join(f"{label} {mib / 1024:.1f} GB" for mib, label in top[:3])
        return f"{used / 1024:.1f}/{total / 1024:.1f} GB used ({parts})"
    except Exception:
        return ""


def _is_wayland() -> bool:
    return os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"


# [wayland] method: "auto" uses kernel devices if the user has access to them
# (udev rule of the installer), otherwise the desktop's portals.
WAYLAND_METHOD = "auto"        # auto | portal | kernel
PORTAL_SHORTCUT = None         # preferred shortcut for the portal, e.g. "CTRL+ALT+space"
PORTAL_TOKEN_FILE = Path.home() / ".local" / "share" / "okawhisp" / "portal_token"
_typing_via_portal = False
_portal = None


def _get_portal():
    global _portal
    if _portal is None:
        try:
            from okawhisp_portal import Portal
        except ImportError as e:
            log.warning(f"  Desktop portals not usable: {e}")
            return None
        _portal = Portal(PORTAL_TOKEN_FILE)
    return _portal


def _setup_wayland_typing() -> str | None:
    """Choose how keys are pressed on Wayland. Returns the problem if there is no way."""
    global _typing_via_portal
    problem = "desktop has no RemoteDesktop portal"
    if WAYLAND_METHOD != "portal":
        try:
            _open_virtual_keyboard()
            return None
        except (OSError, ImportError) as e:
            problem = f"no access to /dev/uinput ({e})"
            if WAYLAND_METHOD == "kernel":
                return problem
    portal = _get_portal()
    if portal is None or not portal.version("org.freedesktop.portal.RemoteDesktop"):
        return problem
    _typing_via_portal = True

    def ask_permission():
        try:
            portal.open_keyboard()
            log.info("  Portal keyboard ready")
        except Exception as e:
            log.warning(f"  Portal keyboard not available: {e}")
            notify("⚠️ OkaWhisp cannot type yet", f"{e}. You will be asked again after the next dictation.")
    threading.Thread(target=ask_permission, daemon=True).start()
    return None


UINPUT_NAME = "okawhisp-virtual-keyboard"
_uinput = None


def _open_virtual_keyboard():
    """Virtual keyboard for Wayland (needs write access to /dev/uinput).

    xdotool's XTEST events never reach native Wayland windows even though
    xdotool reports success; a uinput device is seen by every compositor.
    Opened once and kept: compositors need a moment to pick up a new device.
    """
    global _uinput
    if _uinput is None:
        from evdev import UInput, ecodes
        # Full key range, so that udev/libinput classify it as a keyboard.
        try:
            _uinput = UInput({ecodes.EV_KEY: list(range(ecodes.KEY_ESC, ecodes.KEY_MICMUTE + 1))}, name=UINPUT_NAME)
        except Exception as e:   # evdev's UInputError is not an OSError
            raise OSError(str(e)) from e
        time.sleep(0.5)
    return _uinput


def _press_keys(*names: str):
    """Press a key combination, e.g. ("KEY_LEFTCTRL", "KEY_V"). Raises OSError without permission."""
    from evdev import ecodes
    codes = [getattr(ecodes, n) for n in names]
    if _typing_via_portal:
        try:
            _get_portal().press_keys(codes)
        except Exception as e:
            raise OSError(f"portal: {e}") from e
        return
    kbd = _open_virtual_keyboard()
    for value, seq in ((1, codes), (0, codes[::-1])):
        for code in seq:
            kbd.write(ecodes.EV_KEY, code, value)
            kbd.syn()
            time.sleep(0.005)


def type_text(text):
    """Type text into the active window (clipboard+paste under Wayland, xdotool under X11).

    Sending single key codes would depend on the keyboard layout. On a Swiss/German QWERTZ
    layout that swaps y/z and other symbols, and it has no mapping at all for
    umlauts/ß, silently stopping mid-string the moment it hits one. Clipboard
    paste sidesteps per-character mapping entirely: wl-copy transfers raw
    UTF-8. Uses Ctrl+Shift+V, not Ctrl+V: shells bind plain Ctrl+V to
    readline's quoted-insert, so terminal emulators (gnome-terminal, konsole,
    kitty, alacritty, ...) deliberately use Ctrl+Shift+V for paste instead —
    and it's unaffected by the y/z swap either way.
    """
    if _is_wayland():
        old_clip = None
        try:
            old_clip = subprocess.run(
                ['wl-paste', '--no-newline'], capture_output=True, timeout=2
            ).stdout
        except Exception:
            pass
        try:
            subprocess.run(['wl-copy'], input=text.encode('utf-8'), check=True, timeout=5)
            time.sleep(0.05)
            _press_keys("KEY_LEFTCTRL", "KEY_LEFTSHIFT", "KEY_V")
            time.sleep(0.15)
            return True
        except (subprocess.SubprocessError, OSError, ImportError) as e:
            log.warning(f"  Wayland paste failed: {e}")
            return False
        finally:
            if old_clip is not None:
                def _restore_clipboard():
                    time.sleep(1.0)
                    try:
                        subprocess.run(['wl-copy'], input=old_clip, check=True, timeout=5)
                    except Exception:
                        pass
                threading.Thread(target=_restore_clipboard, daemon=True).start()
    try:
        subprocess.run(
            ['xdotool', 'type', '--delay', '10', '--clearmodifiers', text],
            check=True,
            timeout=30
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
        print(f"  xdotool Error: {e}")
        return False


def get_rms(data):
    """Calculate Root Mean Square of an audio chunk"""
    audio_data = np.frombuffer(data, dtype=np.int16)
    if len(audio_data) == 0:
        return 0
    return np.sqrt(np.mean(audio_data.astype(np.float64) ** 2))


def calibrate_silence_threshold(audio_stream, duration_s: float = 0.8) -> int:
    """Measure current noise floor and derive a dynamic threshold.

    Reads `duration_s` seconds of audio (~12 chunks at 0.8s) and uses the
    20th percentile of RMS values — more robust than median, since early speech
    or short outliers (single loud chunks) do not skew the value.

    Minimum: 40 (for very quiet environments).
    Maximum: 250 (safety cap).
    """
    n_chunks = max(1, int(duration_s * SAMPLE_RATE / CHUNK_SIZE))
    rms_values = []
    for _ in range(n_chunks):
        try:
            data = _read_chunk(audio_stream, CHUNK_SIZE)
            rms_values.append(get_rms(data))
        except Exception:
            pass
    if not rms_values:
        return SILENCE_THRESHOLD
    # 20th percentile: takes the quietest 20% of chunks → true silence floor
    # Median would be too high due to early speech.
    # Factor 4 (instead of 8): keeps threshold well below normal speech level (~150–400 RMS)
    noise_floor = float(np.percentile(rms_values, 20))
    dynamic = int(noise_floor * 4)
    dynamic = max(40, min(dynamic, 250))
    log.info(f"  [2b] Calibration: noise_floor(p20)={noise_floor:.1f} → threshold={dynamic} "
             f"(min={min(rms_values):.1f}, max={max(rms_values):.1f}, n={len(rms_values)})")
    return dynamic


def record_with_silence_detection(audio_stream, threshold: int = None):
    """Record audio until silence is detected"""
    effective_threshold = threshold if threshold is not None else SILENCE_THRESHOLD
    frames = []
    silent_chunks = 0
    # Calculations based on Whisper sample rate (16kHz)
    chunks_for_silence = int(SILENCE_DURATION * SAMPLE_RATE / CHUNK_SIZE)
    min_chunks = int(MIN_RECORD_SECONDS * SAMPLE_RATE / CHUNK_SIZE)
    max_chunks = int(MAX_RECORD_SECONDS * SAMPLE_RATE / CHUNK_SIZE)
    # Warmup: silence counter only starts after 1.5s.
    # Gives the device time to stabilize AND ensures the
    # silence timer never runs before user hears the start sound.
    warmup_chunks = int(1.5 * SAMPLE_RATE / CHUNK_SIZE)
    total_chunks = 0

    while total_chunks < max_chunks:
        try:
            # Read 16kHz chunks
            data = _read_chunk(audio_stream, CHUNK_SIZE)
            frames.append(data)
            total_chunks += 1

            rms = get_rms(data)

            # Only count silence after warmup — always record before
            if total_chunks > warmup_chunks:
                if rms < effective_threshold:
                    silent_chunks += 1
                else:
                    silent_chunks = 0  # Sound → counter reset

            # Auto-stop bei Silence (nach Mindest-Recordingdauer)
            if total_chunks > min_chunks and silent_chunks >= chunks_for_silence:
                break

        except Exception as e:
            print(f"  Audio error: {e}")
            break

    return frames


def record_with_vad(audio_stream, ptt_mode: bool = False) -> list:
    """Record audio with silero-vad Voice Activity Detection.

    Reads 512-sample chunks (32ms at 16kHz), analyzes each via silero-vad.
    Stops when VAD_MIN_SILENCE_MS of silence follows detected speech.
    Returns all recorded bytes (incl. pre-speech frames) for Whisper.

    ptt_mode: If True, stop when _ptt_stop_requested becomes True (key released).

    State machine:
        WAITING  → waiting for first speech (but accumulating audio)
        SPEAKING → speech detected, silence counter running
        STOPPED  → silence timeout reached (or PTT key released)
    """
    import torch
    global _ptt_stop_requested

    vad_chunk = VAD_CHUNK_SAMPLES                            # 512 Samples = 32ms
    ms_per_chunk = vad_chunk / SAMPLE_RATE * 1000           # = 32ms
    silence_chunks_needed = int(VAD_MIN_SILENCE_MS / ms_per_chunk)
    min_speech_chunks     = int(VAD_MIN_SPEECH_MS  / ms_per_chunk)
    min_total_chunks      = int(MIN_RECORD_SECONDS * 1000 / ms_per_chunk)
    max_total_chunks      = int(MAX_RECORD_SECONDS * 1000 / ms_per_chunk)
    absolute_max_chunks   = int(MAX_RECORD_SECONDS_ABSOLUTE * 1000 / ms_per_chunk)

    frames          = []
    speech_chunks   = 0   # consecutive speech chunks
    silence_streak  = 0   # consecutive silence chunks after speech start
    speech_started  = False
    total_chunks    = 0

    while total_chunks < max_total_chunks and total_chunks < absolute_max_chunks:
        # PTT mode: stop immediately when key released
        if ptt_mode and _ptt_stop_requested:
            elapsed_ms = total_chunks * ms_per_chunk
            log.info(f"  PTT: 🛑 Key released → stop (t={elapsed_ms:.0f}ms)")
            break
        try:
            data = _read_chunk(audio_stream, vad_chunk)
        except Exception as e:
            log.warning(f"  VAD read-Error: {e}")
            break

        frames.append(data)
        total_chunks += 1

        # Float32 tensor [512] for silero-vad
        audio_f32 = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        if total_chunks % 47 == 1:  # log every ~1.5s
            rms = float(np.sqrt(np.mean(audio_f32 ** 2)) * 32768)
            log.debug(f"  VAD[{total_chunks}] RMS={rms:.1f}")
        with torch.no_grad():
            speech_prob = _vad_model(torch.from_numpy(audio_f32), SAMPLE_RATE).item()

        is_speech = speech_prob >= VAD_THRESHOLD

        if is_speech:
            speech_chunks += 1
            silence_streak = 0
            # Extend timeout while speech is active
            new_max = total_chunks + int(MAX_RECORD_SECONDS * 1000 / ms_per_chunk)
            if new_max > max_total_chunks:
                max_total_chunks = min(new_max, absolute_max_chunks)
            if not speech_started and speech_chunks >= min_speech_chunks:
                speech_started = True
                elapsed_ms = total_chunks * ms_per_chunk
                log.info(f"  VAD: 🗣  Speech detected (prob={speech_prob:.2f}, t={elapsed_ms:.0f}ms)")
        else:
            speech_chunks = 0
            if speech_started:
                silence_streak += 1
                if (total_chunks >= min_total_chunks and
                        silence_streak >= silence_chunks_needed):
                    elapsed_ms = total_chunks * ms_per_chunk
                    log.info(f"  VAD: 🤫 Silence {silence_streak * ms_per_chunk:.0f}ms → stop "
                             f"(t={elapsed_ms:.0f}ms)")
                    break

        # Log progress every ~3s
        if total_chunks % 94 == 1:
            elapsed_ms = total_chunks * ms_per_chunk
            rms = float(np.sqrt(np.mean(audio_f32 ** 2)) * 32768)
            log.info(f"  VAD[{elapsed_ms/1000:.0f}s] prob={speech_prob:.3f} rms={rms:.0f} "
                     f"speech_started={speech_started}")

    # If we ran the full duration without speech, return empty
    if not speech_started:
        elapsed_s = total_chunks * ms_per_chunk / 1000
        log.warning(f"  VAD: ⚠ No speech detected in {elapsed_s:.0f}s → discarding")
        return []

    return frames


def _mic_device_info() -> str:
    """Returns recording device info (for logging)."""
    if INPUT_DEVICE:
        return f"parec (device={INPUT_DEVICE})"
    return "parec (system default mic)"


def _check_mic_ready(max_wait_s: float = 5.0, n_stable_reads: int = 3) -> bool:
    """Checks mic readiness: N consecutive successful reads with non-zero audio.

    Bluetooth mics often connect but deliver only zero-frames for several
    seconds while the HFP audio transport is still being established.
    We require at least one read with RMS > 0 to confirm real data flow.

    Returns True if ready, False on timeout.
    """
    deadline = time.time() + max_wait_s
    consecutive_ok = 0
    seen_nonzero = False
    attempts = 0

    while time.time() < deadline:
        attempts += 1
        try:
            data = _read_chunk(_audio_stream, CHUNK_SIZE)
            if data and len(data) == CHUNK_SIZE * 2:
                consecutive_ok += 1
                samples = np.frombuffer(data, dtype=np.int16)
                rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
                if rms > 0:
                    seen_nonzero = True
            else:
                consecutive_ok = 0
            log.debug(f"  MIC-CHECK read {attempts}: OK ({consecutive_ok}/{n_stable_reads}) nonzero={seen_nonzero}")
        except Exception as ex:
            consecutive_ok = 0
            log.warning(f"  MIC-CHECK read {attempts}: FAILED ({ex})")

        if consecutive_ok >= n_stable_reads and seen_nonzero:
            log.info(f"  ✅ Microphone ready after {attempts} read(s) ({n_stable_reads} consecutive OK, non-zero audio)")
            return True

    log.warning(f"  ⚠️  Microphone NOT ready after {max_wait_s:.1f}s ({attempts} attempts, nonzero={seen_nonzero})")
    _diagnose_mic_failure()
    return False


def _diagnose_mic_failure():
    """Log PipeWire/Bluetooth diagnostics when mic fails readiness check."""
    try:
        # Default source
        r = subprocess.run(["pactl", "get-default-source"], capture_output=True, text=True, timeout=3)
        default_src = r.stdout.strip() if r.returncode == 0 else "(unknown)"
        log.warning(f"  [DIAG] Default source: {default_src}")

        # Source state
        r = subprocess.run(["pactl", "list", "sources", "short"], capture_output=True, text=True, timeout=3)
        if r.returncode == 0:
            for line in r.stdout.strip().splitlines():
                parts = line.split("\t")
                if len(parts) >= 5:
                    name, state = parts[1], parts[4]
                    if "bluez" in name or name == default_src:
                        log.warning(f"  [DIAG] Source: {name} → {state}")

        # Default sink (output switch can break BT profile)
        r = subprocess.run(["pactl", "get-default-sink"], capture_output=True, text=True, timeout=3)
        default_sink = r.stdout.strip() if r.returncode == 0 else "(unknown)"
        is_bt_sink = "bluez" in default_sink
        is_hdmi_sink = "hdmi" in default_sink.lower()
        log.warning(f"  [DIAG] Default sink: {default_sink}")
        if is_hdmi_sink and "bluez" in default_src:
            log.warning("  [DIAG] ⚠ BT mic selected but output on HDMI — HFP profile likely broken")
        elif not is_bt_sink and "bluez" in default_src:
            log.warning("  [DIAG] ⚠ BT mic selected but output not on BT — profile mismatch possible")

        # BT connection state via bluetoothctl
        if "bluez" in default_src:
            # Extract MAC from source name like bluez_input.50:C2:ED:10:A7:43
            mac = default_src.replace("bluez_input.", "").replace("_", ":")
            r = subprocess.run(["bluetoothctl", "info", mac], capture_output=True, text=True, timeout=3)
            if r.returncode == 0:
                for line in r.stdout.splitlines():
                    line = line.strip()
                    if any(k in line for k in ("Name:", "Connected:", "UUID: Handsfree", "UUID: Audio")):
                        log.warning(f"  [DIAG] BT: {line}")
    except Exception as ex:
        log.debug(f"  [DIAG] diagnostics failed: {ex}")


def _get_bt_card_state(mac: str) -> tuple[str, str] | None:
    """Returns (card_name, active_profile_name) for a Bluetooth device, or None.

    The card name is what `pactl set-card-profile` expects.  The profile name
    follows PulseAudio conventions:
      - `a2dp-sink` / `a2dp_sink`           → high-quality output, no mic
      - `headset-head-unit[-cvsd|-msbc]`    → mono output + mic (HFP)
      - `off`                                → device disabled
    """
    try:
        card_name = f"bluez_card.{mac.replace(':', '_')}"
        r = subprocess.run(["pactl", "list", "cards", "short"],
                           capture_output=True, text=True, timeout=3)
        if r.returncode != 0 or card_name not in r.stdout:
            return None
        r = subprocess.run(["pactl", "list", "cards"],
                           capture_output=True, text=True, timeout=3)
        if r.returncode != 0:
            return None
        in_card = False
        for line in r.stdout.splitlines():
            stripped = line.strip()
            if stripped.startswith("Name:"):
                in_card = (card_name in stripped)
            elif in_card and (stripped.startswith("Active Profile:") or
                              stripped.startswith("Aktives Profil:")):
                profile = stripped.split(":", 1)[1].strip()
                return (card_name, profile)
    except Exception as ex:
        log.debug(f"  BT card state query failed: {ex}")
    return None


def _is_a2dp_profile(profile: str) -> bool:
    """True if profile is A2DP (playback, no mic)."""
    return "a2dp" in profile.lower()


def _is_headset_profile(profile: str) -> bool:
    """True if profile is HSP/HFP (mic available, mono output)."""
    return "headset" in profile.lower() or "hfp" in profile.lower() or "hsp" in profile.lower()


def _set_bt_profile(card: str, profile: str) -> bool:
    """Set a Bluetooth card profile via pactl. Returns True on success."""
    try:
        r = subprocess.run(["pactl", "set-card-profile", card, profile],
                           capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            return True
        log.warning(f"  pactl set-card-profile {card} {profile} failed: {r.stderr.strip()}")
    except Exception as ex:
        log.warning(f"  set-card-profile exception: {ex}")
    return False


def _find_headset_profile_on_card(card: str) -> str | None:
    """Returns the highest-priority headset profile name available on a card."""
    try:
        r = subprocess.run(["pactl", "list", "cards"],
                           capture_output=True, text=True, timeout=3)
        if r.returncode != 0:
            return None
        in_card = False
        in_profiles = False
        best = None
        best_priority = -1
        for line in r.stdout.splitlines():
            stripped = line.strip()
            if stripped.startswith("Name:"):
                in_card = (card in stripped)
                in_profiles = False
            elif in_card and (stripped.startswith("Profiles:") or stripped.startswith("Profile:")):
                in_profiles = True
            elif in_card and in_profiles and ":" in stripped:
                # Lines like:  headset-head-unit: ... (priority: 3, ...
                if not _is_headset_profile(stripped.split(":")[0]):
                    continue
                name = stripped.split(":")[0].strip()
                m = re.search(r"priority[:\s]+(\d+)", stripped)
                prio = int(m.group(1)) if m else 0
                if prio > best_priority:
                    best = name
                    best_priority = prio
        return best
    except Exception as ex:
        log.debug(f"  Profile enumeration failed: {ex}")
        return None


def _find_a2dp_profile_on_card(card: str) -> str | None:
    """Returns the highest-priority A2DP sink profile name available on a card."""
    try:
        r = subprocess.run(["pactl", "list", "cards"],
                           capture_output=True, text=True, timeout=3)
        if r.returncode != 0:
            return None
        in_card = False
        in_profiles = False
        best = None
        best_priority = -1
        for line in r.stdout.splitlines():
            stripped = line.strip()
            if stripped.startswith("Name:"):
                in_card = (card in stripped)
                in_profiles = False
            elif in_card and (stripped.startswith("Profiles:") or stripped.startswith("Profile:")):
                in_profiles = True
            elif in_card and in_profiles and ":" in stripped:
                if not _is_a2dp_profile(stripped.split(":")[0]):
                    continue
                name = stripped.split(":")[0].strip()
                m = re.search(r"priority[:\s]+(\d+)", stripped)
                prio = int(m.group(1)) if m else 0
                if prio > best_priority:
                    best = name
                    best_priority = prio
        return best
    except Exception as ex:
        log.debug(f"  A2DP profile enumeration failed: {ex}")
        return None


# Tracks profile switches we performed so we can restore them after recording.
# Maps card_name → previous_a2dp_profile_name.  Only populated when WE switched.
_bt_profile_switches: dict[str, str] = {}


def _maybe_switch_bt_to_headset() -> bool:
    """If the active default-source BT device is in A2DP, switch it to HSP/HFP.

    Records the original profile in _bt_profile_switches so it can be restored
    after recording.  Does NOT touch devices that are already in a headset
    profile — the user may have deliberately chosen that, and we respect it.

    Returns True if a switch was performed (caller should expect a brief delay
    before mic data is available).
    """
    try:
        r = subprocess.run(["pactl", "get-default-source"], capture_output=True, text=True, timeout=3)
        default_src = r.stdout.strip() if r.returncode == 0 else ""
        if "bluez" not in default_src:
            return False
        mac = default_src.replace("bluez_input.", "").replace("_", ":")
        state = _get_bt_card_state(mac)
        if state is None:
            return False
        card, profile = state
        if not _is_a2dp_profile(profile):
            return False  # already in headset or off — leave it alone

        target = _find_headset_profile_on_card(card)
        if not target:
            log.warning(f"  No headset profile available on {card} — cannot switch from A2DP")
            return False

        log.info(f"  🎚  BT profile switch: {profile} → {target} (will restore after recording)")
        if not _set_bt_profile(card, target):
            return False
        _bt_profile_switches[card] = profile
        time.sleep(0.8)  # let BT transport stabilize before reading
        return True
    except Exception as ex:
        log.warning(f"  BT profile switch failed: {ex}")
        return False


def _restore_bt_profile_if_switched():
    """Restore any BT card profiles we switched away from. Crash-safe (try/except)."""
    if not _bt_profile_switches:
        return
    for card, original in list(_bt_profile_switches.items()):
        try:
            # Verify the original profile still exists on the card
            target = original if _is_a2dp_profile(original) else _find_a2dp_profile_on_card(card)
            if target and _set_bt_profile(card, target):
                log.info(f"  🎚  BT profile restored: {card} → {target}")
            else:
                log.warning(f"  Could not restore profile {original} on {card}")
        except Exception as ex:
            log.warning(f"  Profile restore failed for {card}: {ex}")
        finally:
            _bt_profile_switches.pop(card, None)


def _try_bt_reconnect() -> bool:
    """Attempt to fix a dead BT mic by disconnecting and reconnecting.

    Returns True if mic is ready after reconnect.

    SAFETY: Refuses to reconnect when the BT device is in an A2DP profile —
    a reconnect would tear down A2DP and force HFP, destroying the user's
    high-quality audio.  In that case we expect the caller to have done a
    clean profile switch first via _maybe_switch_bt_to_headset().
    """
    try:
        r = subprocess.run(["pactl", "get-default-source"], capture_output=True, text=True, timeout=3)
        default_src = r.stdout.strip() if r.returncode == 0 else ""
        if "bluez" not in default_src:
            log.info("  [2] Not a BT mic — skipping reconnect")
            return False

        mac = default_src.replace("bluez_input.", "").replace("_", ":")

        # Stage-1 safety: never reconnect a device that's currently in A2DP —
        # the reconnect would destroy the A2DP transport.
        state = _get_bt_card_state(mac)
        if state is not None and _is_a2dp_profile(state[1]):
            log.warning(f"  [2] BT device in A2DP profile ({state[1]}) — refusing reconnect to preserve audio quality")
            return False

        log.warning(f"  [2] Attempting BT reconnect for {mac}...")

        r = subprocess.run(["bluetoothctl", "disconnect", mac],
                           capture_output=True, text=True, timeout=5)
        log.info(f"  [2] BT disconnect: {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.returncode}")

        time.sleep(2)

        r = subprocess.run(["bluetoothctl", "connect", mac],
                           capture_output=True, text=True, timeout=10)
        log.info(f"  [2] BT connect: {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.returncode}")

        time.sleep(3)

        _close_audio_stream("bt-reconnect")
        _open_audio_stream()
        mic_ready = _check_mic_ready(max_wait_s=5.0)
        log.info(f"  [2] BT reconnect result: mic_ready={mic_ready}")
        return mic_ready

    except Exception as ex:
        log.warning(f"  [2] BT reconnect failed: {ex}")
        return False


def _read_chunk(stream, n_samples: int, timeout: float = 5.0) -> bytes:
    """Read n_samples of 16kHz mono int16 from parec stdout.

    Uses select() to avoid blocking forever when the audio device stops
    delivering data (e.g. Bluetooth mic disconnects while parec is running).
    """
    n_bytes = n_samples * 2  # int16 = 2 bytes per sample
    fd = stream.stdout.fileno()
    buf = b""
    deadline = time.time() + timeout
    while len(buf) < n_bytes:
        remaining = deadline - time.time()
        if remaining <= 0:
            raise OSError(f"Audio read timeout ({timeout}s) — mic not delivering data")
        ready, _, _ = select.select([fd], [], [], min(remaining, 1.0))
        if not ready:
            continue
        chunk = os.read(fd, n_bytes - len(buf))
        if not chunk:
            raise OSError("Audio stream ended (parec terminated)")
        buf += chunk
    return buf


def _open_audio_stream():
    """Opens 16kHz mono input stream via parec (PulseAudio/PipeWire native)."""
    global _audio_proc, _audio_stream, _audio_epoch

    if _audio_proc is not None and _audio_proc.poll() is None:
        return  # already running

    cmd = [
        "parec",
        "--rate", str(SAMPLE_RATE),
        "--channels", "1",
        "--format", "s16le",
        "--latency-msec", "30",
    ]
    if INPUT_DEVICE:
        cmd += ["--device", INPUT_DEVICE]

    log.info(f"  Starting audio: {' '.join(cmd)}")
    _audio_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    _audio_stream = _audio_proc
    _audio_epoch += 1
    log.info(f"  ✅ Input stream opened | {_mic_device_info()}")


def _close_audio_stream(reason: str = "idle-timeout", epoch: int | None = None):
    """Terminates the parec subprocess.

    epoch: If given, only close when _audio_epoch still matches.  This prevents
           the watch-loop error handler from killing a stream that the recording
           thread just opened (different epoch).
    """
    global _audio_proc, _audio_stream

    if _audio_proc is None:
        return

    if epoch is not None and epoch != _audio_epoch:
        log.debug(f"  ↩ close_stream skipped ({reason}): epoch {epoch} != current {_audio_epoch}")
        return

    try:
        _audio_proc.terminate()
        _audio_proc.wait(timeout=2)
    except Exception as ex:
        log.warning(f"  ⚠️  close_stream failed ({reason}): {ex}")
        try:
            _audio_proc.kill()
        except Exception:
            pass
    finally:
        _audio_proc = None
        _audio_stream = None
        log.info(f"  💤 Input stream closed ({reason})")


def _cancel_idle_close_timer():
    global _idle_close_timer
    with _idle_timer_lock:
        if _idle_close_timer is not None:
            _idle_close_timer.cancel()
            _idle_close_timer = None


def _schedule_idle_close(seconds: int = IDLE_CLOSE_SECONDS, reason: str = "idle-timeout"):
    """Schedules full stream close after inactivity."""
    global _idle_close_timer

    _cancel_idle_close_timer()

    def _idle_close_task():
        global _idle_close_timer
        with _idle_timer_lock:
            _idle_close_timer = None
        # Defer close while recording or while watch loop is actively reading.
        if _recording_lock.locked() or (WATCH_ACTIVE and not WATCH_SUSPENDED):
            _schedule_idle_close(seconds=max(1, seconds), reason=reason)
            return
        _close_audio_stream(reason=reason)

    with _idle_timer_lock:
        _idle_close_timer = threading.Timer(seconds, _idle_close_task)
        _idle_close_timer.daemon = True
        _idle_close_timer.start()
    log.info(f"  ⏳ Idle close scheduled in {seconds}s ({reason})")


def _build_trigger_prompt_terms():
    terms = []
    for trig in ACTION_TRIGGERS:
        for phrase in trig.get("match", []):
            p = str(phrase).strip()
            if p:
                terms.append(p)
    # stable unique order
    seen = set()
    uniq = []
    for t in terms:
        k = t.lower()
        if k in seen:
            continue
        seen.add(k)
        uniq.append(t)
    return uniq


def _apply_auto_prompt_from_triggers():
    """Inject trigger keywords into INITIAL_PROMPT so ASR is biased towards command phrases."""
    global INITIAL_PROMPT
    if not AUTO_PROMPT_FROM_TRIGGERS:
        return
    terms = _build_trigger_prompt_terms()
    if not terms:
        return

    auto_prompt = "voice commands: " + ", ".join(terms)
    if INITIAL_PROMPT and str(INITIAL_PROMPT).strip():
        INITIAL_PROMPT = f"{INITIAL_PROMPT.strip()} | {auto_prompt}"
    else:
        INITIAL_PROMPT = auto_prompt
    log.info(f"  ⚙️  prompt auto-augmented from {len(terms)} trigger keywords")


def _parse_duration_to_seconds(raw):
    """Parses strings like 5m, 60s, 1h into seconds."""
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        pass
    units = {'s': 1, 'm': 60, 'h': 3600}
    unit = s[-1]
    if unit in units:
        try:
            return int(float(s[:-1]) * units[unit])
        except ValueError:
            return None
    return None


def _watch_set_duration(duration_raw):
    global WATCH_UNTIL_TS, WATCH_ACTIVE
    sec = _parse_duration_to_seconds(duration_raw)
    if sec is None or sec < 0:
        return False, f"invalid duration: {duration_raw}"
    WATCH_ACTIVE = sec > 0
    WATCH_UNTIL_TS = (time.time() + sec) if sec > 0 else None
    return True, f"watch duration set/extended by {duration_raw}"


def _match_trigger(text_lower, source="record"):
    for trig in ACTION_TRIGGERS:
        name = trig.get("name", "")

        # Context-aware matching for active-window typing (verb + location marker).
        if name == "type_to_active":
            allow_context = not (CONTEXT_MATCH_WATCH_ONLY and source != "watch")
            if allow_context:
                _verb_pat = r"\b(?:type|write|tippe?|schreib(?:e)?|diktier(?:e)?)\b"
                _loc_pat  = r"\b(?:hier|here|direkt|aktiv\w*|fenster|window)\b"
                if REQUIRE_COMMAND_PREFIX and source != "watch":
                    has_verb = bool(re.search(r"^\s*" + _verb_pat, text_lower))
                else:
                    has_verb = bool(re.search(_verb_pat, text_lower))
                has_loc = bool(re.search(_loc_pat, text_lower))
                if has_verb and has_loc:
                    return trig, "__active_intent__"

        # Context-aware matching for telegram action (English + German verbs).
        if name == "type_to_telegram":
            allow_context = not (CONTEXT_MATCH_WATCH_ONLY and source != "watch")
            if allow_context:
                has_target = bool(re.search(r"\btelegramm?\b", text_lower))
                # German: sende/schicke/schreibe/übertrage/übermittle + English: send/type/write/open
                _verb_pat = r"\b(?:send|type|write|go\s+to|open|sende|schick(?:e|en)?|übertrag(?:e|en)?|übermittle|schreib(?:e)?)\b"
                # In watch mode verb may appear anywhere; in record mode respect REQUIRE_COMMAND_PREFIX.
                if REQUIRE_COMMAND_PREFIX and source != "watch":
                    has_verb = bool(re.search(r"^\s*" + _verb_pat, text_lower))
                else:
                    has_verb = bool(re.search(_verb_pat, text_lower))
                if has_target and has_verb:
                    return trig, "__telegram_intent__"

        for phrase in trig.get("match", []):
            p = str(phrase).strip().lower()
            if p and p in text_lower:
                return trig, p
    return None, None


def _run_action_trigger(trig, text, raw_text=None):
    command = trig.get("command")
    args = [str(a) for a in trig.get("args", [])]
    if not command:
        return False, "trigger has no command"

    env = os.environ.copy()
    # The systemd user service often lacks ~/.local/bin, where okawhispctl lives.
    env["PATH"] = f"{Path.home() / '.local' / 'bin'}:{env.get('PATH', os.defpath)}"
    values = {
        "TEXT": text or "",
        "TEXT_RAW": raw_text if raw_text is not None else (text or ""),
        "TRIGGER": trig.get("name", ""),
    }
    for key, value in values.items():
        env[f"OKAWHISP_{key}"] = value
        env[f"OKAWISP_{key}"] = value   # legacy misspelling, kept for existing configs

    min_chars = trig.get("min_chars")
    if isinstance(min_chars, int) and len((text or "").strip()) < min_chars:
        return False, f"min_chars not reached ({min_chars})"

    try:
        proc = subprocess.run([command, *args], env=env, capture_output=True, text=True, timeout=20)
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if out:
            log.info(f"  [action] stdout: {out}")
        if err:
            log.warning(f"  [action] stderr: {err}")
        if proc.returncode != 0:
            return False, f"exit={proc.returncode}"
        return True, "ok"
    except Exception as ex:
        return False, str(ex)


def _build_status_payload():
    now = time.time()
    watch_remaining = None
    if WATCH_UNTIL_TS:
        watch_remaining = max(0, int(WATCH_UNTIL_TS - now))
    return {
        "ok": True,
        "pid": os.getpid(),
        "recording": _recording_lock.locked(),
        "watch_active": WATCH_ACTIVE,
        "watch_remaining_s": watch_remaining,
        "idle_auto_close_seconds": IDLE_CLOSE_SECONDS,
        "control_socket": CONTROL_SOCKET_PATH,
    }


def _handle_control_request(req):
    global IDLE_CLOSE_SECONDS, WATCH_ACTIVE, WATCH_UNTIL_TS

    op = req.get("op")
    if op == "status":
        return _build_status_payload()

    if op == "watch.start":
        WATCH_ACTIVE = True
        WATCH_UNTIL_TS = None
        return {"ok": True, "message": "watch started"}

    if op == "watch.stop":
        WATCH_ACTIVE = False
        WATCH_UNTIL_TS = None
        # Schedule stream close shortly — safe now that watch loop will idle.
        _schedule_idle_close(3, "watch-stop")
        return {"ok": True, "message": "watch stopped"}

    if op == "watch.duration":
        ok, msg = _watch_set_duration(req.get("duration"))
        return {"ok": ok, "message": msg}

    if op == "watch.set_idle_close":
        sec = _parse_duration_to_seconds(req.get("idle_close"))
        if sec is None or sec < 0:
            return {"ok": False, "message": "invalid idle_close"}
        IDLE_CLOSE_SECONDS = sec
        return {"ok": True, "message": f"idle_auto_close_seconds={sec}"}

    if op == "type":
        text = req.get("text", "")
        if not text:
            return {"ok": False, "message": "no text given"}
        ok = type_text(text)
        return {"ok": ok, "message": "typed" if ok else "typing failed"}

    if op == "test.trigger":
        name = req.get("name")
        text = req.get("text", "")
        trig = None
        for t in ACTION_TRIGGERS:
            if t.get("name") == name:
                trig = t
                break
        if trig is None:
            return {"ok": False, "message": f"trigger not found: {name}"}
        ok, msg = _run_action_trigger(trig, text, raw_text=text)
        return {"ok": ok, "message": msg, "trigger": name}

    return {"ok": False, "message": f"unknown op: {op}"}


def _control_server_loop():
    os.makedirs(os.path.dirname(CONTROL_SOCKET_PATH), exist_ok=True)
    if os.path.exists(CONTROL_SOCKET_PATH):
        try:
            os.remove(CONTROL_SOCKET_PATH)
        except Exception:
            pass

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(CONTROL_SOCKET_PATH)
    os.chmod(CONTROL_SOCKET_PATH, 0o600)
    srv.listen(16)
    srv.settimeout(1.0)

    log.info(f"  🔌 Control socket listening: {CONTROL_SOCKET_PATH}")

    def _handle_conn(conn):
        with conn:
            try:
                data = conn.recv(65536)
                req = json.loads(data.decode("utf-8", errors="ignore") or "{}")
                resp = _handle_control_request(req)
            except Exception as ex:
                resp = {"ok": False, "message": str(ex)}
            try:
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
            except Exception:
                pass

    try:
        while not should_exit:
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except Exception:
                continue
            threading.Thread(target=_handle_conn, args=(conn,), daemon=True).start()
    finally:
        try:
            srv.close()
        except Exception:
            pass
        try:
            if os.path.exists(CONTROL_SOCKET_PATH):
                os.remove(CONTROL_SOCKET_PATH)
        except Exception:
            pass


def _start_control_server():
    threading.Thread(target=_control_server_loop, daemon=True).start()


def _watch_transcription_worker():
    """Background thread: dequeues audio segments, transcribes, matches triggers."""
    while not should_exit:
        try:
            audio_np = _watch_transcribe_queue.get(timeout=1.0)
        except _queue_mod.Empty:
            continue

        # Transcribe
        try:
            if engine_type == "api":
                text, _lang = transcribe_via_api(audio_np)
            elif engine_type == "faster":
                text, _lang = transcribe_faster_whisper(audio_np)
            elif model is not None:
                text, _lang = transcribe_openai_whisper(audio_np)
            else:
                text = ""
        except Exception as ex:
            log.warning(f"  [watch-worker] transcribe failed: {ex}")
            continue

        text = (text or "").strip()
        if not text:
            continue

        duration_s = len(audio_np) / SAMPLE_RATE
        log.info(f"  [watch] transcribed ({duration_s:.1f}s): {text[:180]}")

        # Match trigger — single-segment, no accumulation
        trig, phrase = _match_trigger(text.lower(), source="watch")
        if trig is None:
            continue

        name = trig.get("name", "<unnamed>")
        log.info(f"  [watch] trigger matched: '{name}' (phrase='{phrase}')")

        # Build payload: strip the command phrase from the text
        payload = text
        if name == "type_to_active":
            payload = re.sub(_PAT_TYPE_TO_ACTIVE, "", text, count=1,
                             flags=re.IGNORECASE).strip(" ,.!?;:-")
        elif name == "type_to_telegram":
            payload = re.sub(_PAT_TYPE_TO_TELEGRAM, "", text, count=1,
                             flags=re.IGNORECASE).strip(" ,.!?;:-")
        else:
            if phrase:
                idx = text.lower().find(phrase)
                if idx >= 0:
                    payload = (text[:idx] + text[idx + len(phrase):]).strip(" ,.!?;:-")

        # Typing triggers need actual payload text
        if not payload and name in ("type_to_telegram", "type_to_active"):
            log.info(f"  [watch] trigger '{name}' skipped (empty payload)")
            play_sound("mic_error")
            continue
        if not payload:
            payload = text

        # Cooldown check
        now = time.time()
        last = _trigger_last_fire.get(name, 0)
        if (now - last) * 1000 < ACTION_COOLDOWN_MS:
            log.debug(f"  [watch] trigger '{name}' cooldown active")
            continue
        _trigger_last_fire[name] = now

        # Execute — chime pair mirrors the hotkey flow (start = recognized,
        # end = done), even though here both land right after the fact: the
        # whole utterance was already captured by the time we can match it.
        play_sound("record_start")
        ok, msg = _run_action_trigger(trig, payload, raw_text=text)
        if ok:
            log.info(f"  [watch] action OK: {name} | '{payload[:120]}'")
            play_sound("record_end")
        else:
            log.warning(f"  [watch] action FAIL: {name}: {msg}")
            play_sound("mic_error")


def _watch_loop():
    """Background watch loop: VAD-based speech segmentation, non-blocking transcription.

    Reads 512-sample chunks (32ms), runs silero-vad to detect speech boundaries.
    When a speech segment ends (VAD silence >= WATCH_SILENCE_MS), the audio
    is enqueued for background transcription. The watch loop never blocks on
    Whisper — it keeps reading audio continuously.
    """
    global WATCH_ACTIVE, WATCH_UNTIL_TS, _audio_stream
    import torch

    vad_chunk = VAD_CHUNK_SAMPLES  # 512 samples = 32ms
    silence_chunks_needed = max(1, int(WATCH_SILENCE_MS / 32))
    max_segment_chunks = max(1, int(WATCH_MAX_SEGMENT_MS / 32))
    min_segment_chunks = max(1, int(WATCH_MIN_SEGMENT_MS / 32))

    # Start transcription worker thread
    threading.Thread(target=_watch_transcription_worker, daemon=True).start()

    # Segment state
    in_segment = False
    segment_frames = []
    segment_chunk_count = 0
    silence_streak = 0
    mic_in_use = False  # True once this loop has read from the mic

    while not should_exit:
        now = time.time()

        # Duration expiry
        if WATCH_UNTIL_TS and now >= WATCH_UNTIL_TS:
            WATCH_ACTIVE = False
            WATCH_UNTIL_TS = None

        # Suspend/inactive: discard partial segment, signal yielded, sleep briefly
        if (not WATCH_ACTIVE) or _recording_lock.locked() or WATCH_SUSPENDED:
            if in_segment:
                in_segment = False
                segment_frames = []
                segment_chunk_count = 0
                silence_streak = 0
                log.debug("  [watch] segment discarded (suspended)")
            # Watch was turned off or expired: release the mic (this loop
            # cancelled any pending idle-close timer while it was reading).
            if mic_in_use and not WATCH_ACTIVE and not _recording_lock.locked():
                mic_in_use = False
                _schedule_idle_close(3, "watch-off")
            _watch_yielded_event.set()
            time.sleep(0.05)
            continue

        # Ensure stream is open and active
        try:
            mic_in_use = True
            _cancel_idle_close_timer()
            pre_epoch = _audio_epoch
            if _audio_proc is not None and _audio_proc.poll() is not None:
                _close_audio_stream("watch-proc-dead", epoch=pre_epoch)
            _open_audio_stream()

            read_epoch = _audio_epoch  # snapshot before blocking read
            data = _read_chunk(_audio_stream, vad_chunk)
        except Exception as ex:
            msg = str(ex)
            if "stream ended" in msg.lower() or "terminated" in msg.lower():
                # Only close if the stream is still the one we were reading
                # from.  If the recording thread already opened a new parec
                # (different epoch), closing here would kill THAT stream.
                _close_audio_stream("watch-stream-error", epoch=read_epoch)
                log.warning("  [watch] stream error -> recovering")
                time.sleep(0.35)
                continue
            log.warning(f"  [watch] read error: {ex}")
            time.sleep(0.2)
            continue

        # VAD inference (silero-vad, < 1ms on CPU)
        audio_f32 = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        with torch.no_grad():
            speech_prob = _vad_model(torch.from_numpy(audio_f32), SAMPLE_RATE).item()
        is_speech = speech_prob >= VAD_THRESHOLD

        if is_speech:
            silence_streak = 0
            if not in_segment:
                in_segment = True
                segment_frames = []
                segment_chunk_count = 0
                log.debug(f"  [watch] speech start (prob={speech_prob:.2f})")
            segment_frames.append(data)
            segment_chunk_count += 1
        elif in_segment:
            # Keep silence tail for Whisper context
            segment_frames.append(data)
            segment_chunk_count += 1
            silence_streak += 1

        # Check segment end conditions
        segment_done = False
        if in_segment:
            if silence_streak >= silence_chunks_needed:
                segment_done = True
                log.debug(f"  [watch] speech end (silence {silence_streak * 32}ms)")
            elif segment_chunk_count >= max_segment_chunks:
                segment_done = True
                log.debug(f"  [watch] speech end (max duration {WATCH_MAX_SEGMENT_MS}ms)")

        if segment_done:
            in_segment = False
            silence_streak = 0

            # Skip segments that are too short (noise bursts)
            if segment_chunk_count < min_segment_chunks:
                log.debug(f"  [watch] segment too short ({segment_chunk_count * 32}ms), discarded")
                segment_frames = []
                segment_chunk_count = 0
                continue

            # Convert to float32 and enqueue for background transcription
            audio_data = b"".join(segment_frames)
            audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            segment_frames = []
            segment_chunk_count = 0

            try:
                _watch_transcribe_queue.put_nowait(audio_np)
            except _queue_mod.Full:
                log.warning("  [watch] transcription queue full, segment dropped")

            # Reset VAD state after segment to avoid LSTM state leakage
            try:
                _vad_model.reset_states()
            except Exception:
                pass


def _start_watch_thread():
    threading.Thread(target=_watch_loop, daemon=True).start()


def do_voice_input(ptt_mode: bool = False, skip_start_sound: bool = False):
    """Main function: Record → Transcribe → Type

    ptt_mode: If True, Push-to-Talk mode (stop on key release, send with Enter)
    skip_start_sound: If True, start sound was already played (PTT mode)
    """
    global _ptt_stop_requested, WATCH_SUSPENDED

    if not _recording_lock.acquire(blocking=False):
        log.debug("Hotkey ignored — recording already running (lock held)")
        return

    # Reset PTT stop flag
    _ptt_stop_requested = False
    _recording_ready_event.clear()
    _recording_stopped_event.clear()
    _watch_yielded_event.clear()
    WATCH_SUSPENDED = True

    # Wait for the watch-loop to finish its current _read_chunk() so we can
    # safely reuse the same parec stdout without two threads reading it.
    _watch_yielded_event.wait(timeout=1.5)

    mode_str = "PTT" if ptt_mode else "Toggle"
    log.info("━" * 60)
    log.info(f"▶  Recording sequence starting ({mode_str} mode)")
    if _tray is not None:
        _tray.set_recording(True)
    try:
        _run_voice_input(ptt_mode=ptt_mode, skip_start_sound=skip_start_sound)
    finally:
        # Restore any BT profile we temporarily switched (A2DP → HFP) so the
        # speaker returns to high-quality playback mode.  Runs even on crash.
        _restore_bt_profile_if_switched()
        _ptt_stop_requested = False
        WATCH_SUSPENDED = False
        _recording_lock.release()
        _schedule_idle_close(seconds=IDLE_CLOSE_SECONDS if WATCH_ACTIVE else 0, reason="post-record-idle")
        if _tray is not None:
            _tray.set_recording(False)
        log.info("◀  Recording sequence finished")
        log.info("━" * 60)


def _run_voice_input(ptt_mode: bool = False, skip_start_sound: bool = False):
    """Actual recording logic (runs under _recording_lock).

    ptt_mode: If True, PTT mode - stop on key release, send with Enter at end.
    skip_start_sound: If True, start sound was already played externally.
    """

    _cancel_idle_close_timer()
    # Reuse existing parec if running (avoids BT mic disruption on close/reopen).
    # The epoch guard in _close_audio_stream prevents the watch-loop race condition
    # that originally motivated the "fresh parec" approach.
    # Only the watch loop keeps an open stream drained. Without it, audio from
    # before the key press piles up and would be transcribed → start fresh.
    if not WATCH_ACTIVE:
        _close_audio_stream("stale-buffer")
    _open_audio_stream()

    # ── 1. Check stream status ─────────────────────────────────────
    log.info(f"  [1] Input device: {_mic_device_info()}")

    if _audio_proc is None or _audio_proc.poll() is not None:
        log.error("  [1] ❌ parec failed to start")
        notify("❌ Audio error", "parec not running", "critical")
        return

    # ── 1b. If a BT speaker is in A2DP (playback) profile, switch it to a
    # headset profile so its mic transport becomes available.  The switch is
    # tracked and reverted in do_voice_input's finally block after recording.
    # Devices already in a headset profile are left alone (user's choice).
    if _maybe_switch_bt_to_headset():
        _close_audio_stream("bt-profile-switch")
        _open_audio_stream()

    # ── 2. Device readiness check (wait for Bluetooth reconnect) ───
    log.info("  [2] Checking if microphone delivers real data...")
    mic_ready = _check_mic_ready(max_wait_s=3.0)
    log.info(f"  [2] Mic-Ready: {mic_ready} | Device: {_mic_device_info()}")

    if not mic_ready:
        log.warning("  [2] Mic not ready — attempting stream reopen...")
        try:
            _close_audio_stream("mic-not-ready")
            _open_audio_stream()
            log.info("  [2] Stream reopened — second readiness check...")
            mic_ready = _check_mic_ready(max_wait_s=2.0)
            log.info(f"  [2] Second check: mic_ready={mic_ready}")
        except Exception as e:
            log.error(f"  [2] ❌ Stream restart failed: {e}")
            notify("❌ Mic not ready", f"Mic error: {e}", "critical")
            play_sound("mic_error")
            return

    if not mic_ready:
        # Try BT reconnect as last resort
        mic_ready = _try_bt_reconnect()

    if not mic_ready:
        log.error("  [2] ❌ Mic not ready after all retries — aborting")
        notify("❌ Mic not ready", "Microphone not available", "critical")
        play_sound("mic_error")
        return

    # Signal that recording pipeline is armed and mic is ready.
    _recording_ready_event.set()

    # ── 2b. Start-Sound ───────────────────────────────────────────
    if not skip_start_sound:
        play_sound("record_start")
        notify("🔴 Recording", "Speak now...")
    else:
        notify("🔴 PTT Recording", "Speak...")

    # ── 2c. Drain stale buffer after start sound ──────────────────
    # Read and discard ~0.5s of buffered audio to get fresh data. Not in PTT
    # mode: no start sound to skip, and it would cut off the first words.
    drain_count = 0 if skip_start_sound else max(1, int(0.5 * SAMPLE_RATE / CHUNK_SIZE))
    for _ in range(drain_count):
        try:
            _read_chunk(_audio_stream, CHUNK_SIZE)
        except Exception:
            break

    # ── 2d. Calibration (RMS fallback only) ──────────────────────
    use_vad = VAD_ENABLED and _vad_model is not None
    if not use_vad:
        dynamic_threshold = calibrate_silence_threshold(_audio_stream)
        log.info(f"  [2d] RMS-Fallback: threshold={dynamic_threshold}")
    else:
        dynamic_threshold = None

    if use_vad:
        log.info(f"  [3] 🔴 Recording (VAD, threshold={VAD_THRESHOLD}, "
                 f"min_silence={VAD_MIN_SILENCE_MS}ms)")
    else:
        log.info(f"  [3] 🔴 Recording (RMS, Silence-Limit={SILENCE_DURATION}s, "
                 f"Threshold={dynamic_threshold})")

    # ── 4. Recording ─────────────────────────────────────────────
    record_start_ts = time.time()
    try:
        if use_vad:
            frames = record_with_vad(_audio_stream, ptt_mode=ptt_mode)
        else:
            frames = record_with_silence_detection(_audio_stream, threshold=dynamic_threshold)
    except Exception as e:
        log.error(f"  [4] ❌ Recording-Error: {e}")
        notify("❌ Error", str(e), "critical")
        frames = []
    finally:
        elapsed_record = time.time() - record_start_ts
        # Keep parec running — closing and reopening disrupts BT mic.
        # The watch-loop will resume reading from the same stdout once
        # WATCH_SUSPENDED is cleared.  Stale pipe data is harmless (VAD
        # discards silence).
        log.info(f"  [4] ⏹  Recording stopped after {elapsed_record:.2f}s")
        _recording_stopped_event.set()

    # ── 5. Stop-Sound ───────────────────────────────────────────────
    if not ptt_mode:
        play_sound("record_end")
    time.sleep(0.3)

    if not frames:
        log.warning("  [5] No audio frames recorded")
        notify("⚠️ No recording", "No audio data")
        return

    # ── 6. Analyze audio ────────────────────────────────────────
    audio_data = b''.join(frames)
    audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
    duration = len(audio_np) / SAMPLE_RATE
    rms_overall = float(np.sqrt(np.mean(audio_np ** 2))) * 32768
    log.info(f"  [6] Audio: {duration:.2f}s, {len(frames)} chunks, RMS={rms_overall:.1f}")

    if duration < 0.5:
        log.warning("  [6] Recording too short (<0.5s) — discarded")
        return

    # ── 7. Transcription ─────────────────────────────────────────
    log.info(f"  [7] Transcribing ({duration:.1f}s Audio, engine={engine_type}, model={MODEL_SIZE})...")
    used_cpu = False
    t0 = time.time()
    try:
        if engine_type == "api":
            text, lang = transcribe_via_api(audio_np)
        elif engine_type == "faster":
            text, lang = transcribe_faster_whisper(audio_np)
        else:
            text, lang = transcribe_openai_whisper(audio_np)
        elapsed_trans = time.time() - t0
    except Exception as e:
        log.error(f"  [7] ❌ Transcription error: {e}")
        text = None
        if engine_type != "api" and _is_gpu_failure(e):
            gpu = _gpu_memory_summary()
            if gpu:
                log.error(f"  [7]    GPU memory: {gpu}")
            can_fallback = (engine_type == "faster" and CPU_FALLBACK_MAX_S > 0
                            and duration <= CPU_FALLBACK_MAX_S)
            if can_fallback:
                est = duration * 0.25 + 3
                log.warning(f"  [7] 🧮 GPU full → CPU fallback ({duration:.1f}s audio, est. ~{est:.0f}s)")
                notify("⚠️ GPU full – using CPU",
                       f"Transcribing on the CPU, takes about {est:.0f} s.")
                try:
                    t0 = time.time()
                    text, lang = transcribe_on_cpu(audio_np)
                    elapsed_trans = time.time() - t0
                    log.info(f"  [7] 🧮 CPU fallback done in {elapsed_trans:.1f}s")
                    used_cpu = True
                except Exception as e2:
                    log.error(f"  [7] ❌ CPU fallback failed: {e2}")
                    notify("❌ Transcription failed",
                           f"GPU full and CPU fallback failed: {e2}", "critical")
            else:
                limit = (f"Recording ({duration / 60:.1f} min) exceeds the CPU fallback "
                         f"limit ({CPU_FALLBACK_MAX_S / 60:.0f} min). "
                         if CPU_FALLBACK_MAX_S > 0 and duration > CPU_FALLBACK_MAX_S else "")
                notify("❌ Transcription failed",
                       "GPU memory is full – is a game or another GPU app running? "
                       f"{limit}Nothing was typed."
                       + (f"\n{gpu}" if gpu else ""), "critical")
        else:
            notify("❌ Transcription failed", str(e), "critical")
        if text is None:
            time.sleep(0.4)  # let the stop sound finish before the error tone
            play_sound("mic_error")
            return

    if not text:
        log.warning(f"  [7] No speech detected (duration={duration:.1f}s, RMS={rms_overall:.1f})")
        notify("⚠️ No text", "No speech detected")
        return

    log.info(f"  [7] 📝 [{lang}] ({elapsed_trans:.1f}s) {text}")
    model_label = WHISPER_API_MODEL if engine_type == "api" else MODEL_SIZE
    if used_cpu:
        model_label += " (CPU)"

    # ── 8. Type text into active window ─────────────────────────
    time.sleep(0.3)
    window = _active_window_name()
    typed = type_text(text)
    if _tray is not None:
        _tray.add_transcript(text)
    if typed:
        notify_transcript(text, title=f"💚 Transcription done · {model_label}", window=window)
        log.info("  [8] ✅ Text typed into window")

        # PTT mode: press Enter to send
        if ptt_mode:
            time.sleep(0.1)
            try:
                if _is_wayland():
                    _press_keys("KEY_ENTER")
                else:
                    subprocess.run(['xdotool', 'key', 'Return'], check=True, timeout=2)
                log.info("  [8] ⏎  PTT mode: Enter pressed (message sent)")
            except Exception as e:
                log.warning(f"  [8] ⚠️  PTT Enter failed: {e}")
    else:
        if TRANSCRIPT_NOTIFY_S > 0:
            notify_transcript(text, title="⚠️ Typing failed — copy it from the tray icon")
        else:
            notify("⚠️ Error", "Typing failed", urgency="critical")
        log.error("  [8] ❌ typing failed")


class HotkeyState:
    """Turns press/release of the hotkey into recordings, whatever detects the keys.

    Tap = toggle mode (stops on silence); hold for 300 ms = push-to-talk.
    """
    HOLD_S = 0.3

    def __init__(self):
        self._pressed_at = None
        self._ptt = False

    def press(self):
        if _recording_lock.locked():
            log.debug("🔑 Ignored (recording in progress)")
            return
        if self._pressed_at is not None:
            return  # auto-repeat while held
        self._pressed_at = time.time()
        self._ptt = False
        threading.Thread(target=self._check_hold, args=(self._pressed_at,), daemon=True).start()

    def cancel(self):
        """Another key was pressed: the hotkey is used as a modifier (e.g. right Ctrl+C)."""
        if not self._ptt:
            self._pressed_at = None

    def release(self):
        global _ptt_stop_requested
        if self._pressed_at is None:
            return  # press was ignored or cancelled
        duration = time.time() - self._pressed_at
        was_ptt, self._pressed_at, self._ptt = self._ptt, None, False
        if was_ptt:
            log.info(f"◀  PTT release after {duration:.1f}s — Stopping")
            _ptt_stop_requested = True
            threading.Thread(target=self._chime_when, args=(_recording_stopped_event, 2.5, "record_end"),
                             daemon=True).start()
        elif not _recording_lock.locked():
            log.info("▶  Short press — Toggle mode")
            threading.Thread(target=do_voice_input, daemon=True).start()

    def _check_hold(self, pressed_at):
        time.sleep(self.HOLD_S)
        if self._pressed_at != pressed_at or _recording_lock.locked():
            return
        self._ptt = True
        log.info("▶  PTT mode — Recording while key held")
        # Start recording first, so that the first words are not cut off.
        threading.Thread(target=do_voice_input, kwargs={"ptt_mode": True, "skip_start_sound": True},
                         daemon=True).start()
        self._chime_when(_recording_ready_event, 1.5, "record_start")

    @staticmethod
    def _chime_when(event, timeout, sound):
        if not event.wait(timeout=timeout):
            log.warning(f"  [ptt] event timeout; playing {sound} anyway")
        play_sound(sound)


# Portal shortcuts name keys like xkbcommon. A single modifier (right Ctrl, AltGr)
# cannot be a portal shortcut, so those hotkeys use DEFAULT_PORTAL_SHORTCUT.
DEFAULT_PORTAL_SHORTCUT = "CTRL+ALT+space"
PORTAL_KEY_NAMES = {"PAUSE": "Pause", "BREAK": "Pause", "SCROLL_LOCK": "Scroll_Lock",
                    **{f"F{i}": f"F{i}" for i in range(1, 13)}}


def _portal_trigger(hotkey: str) -> str:
    name = hotkey.upper().replace('-', '_').replace(' ', '_')
    return PORTAL_SHORTCUT or PORTAL_KEY_NAMES.get(name, DEFAULT_PORTAL_SHORTCUT)


def listen_portal_hotkey(hotkey):
    """Global shortcut assigned by the desktop (GlobalShortcuts portal)."""
    portal = _get_portal()
    if portal is None or not portal.version("org.freedesktop.portal.GlobalShortcuts"):
        log.info("  This desktop has no portal for global shortcuts")
        return False

    failures = 0
    while not should_exit:
        state = HotkeyState()
        try:
            keys = portal.bind_shortcut(_portal_trigger(hotkey), state.press, state.release)
        except Exception as e:
            failures += 1
            log.warning(f"  ⚠ Portal shortcut not available: {e}")
            if "denied" in str(e) or failures >= 3:
                notify("❌ No recording shortcut", "The desktop did not assign a shortcut. To try again: "
                       "systemctl --user restart okawhisp", "critical")
                while not should_exit:   # keep the service (tray, CLI) running
                    time.sleep(1)
                break
            time.sleep(5)
            continue
        failures = 0
        print(f"  🎹 Hotkey: {keys or _portal_trigger(hotkey)}")
        print("  📍 Method: desktop portal (GlobalShortcuts)")
        log.info(f"  📍 Portal shortcut ready: {keys or '(no description)'}")
        while not should_exit and not portal.shortcut_lost.wait(1):
            pass
        if not should_exit:
            log.warning("  ⚠ Portal shortcut lost — registering again")
            time.sleep(3)
    return True


def listen_keyboard_hotkey(hotkey):
    """Listen for global hotkey via pynput"""
    try:
        from pynput import keyboard

        alt_gr_key = getattr(keyboard.Key, 'alt_gr', None) or getattr(keyboard.Key, 'alt_r', None)
        if alt_gr_key is None:
            try:
                alt_gr_key = keyboard.KeyCode.from_vk(65027)
            except Exception:
                alt_gr_key = None

        key_map = {
            'F1': keyboard.Key.f1, 'F2': keyboard.Key.f2,
            'F3': keyboard.Key.f3, 'F4': keyboard.Key.f4,
            'F5': keyboard.Key.f5, 'F6': keyboard.Key.f6,
            'F7': keyboard.Key.f7, 'F8': keyboard.Key.f8,
            'F9': keyboard.Key.f9, 'F10': keyboard.Key.f10,
            'F11': keyboard.Key.f11, 'F12': keyboard.Key.f12,
        }
        pause_key = getattr(keyboard.Key, 'pause', None)
        if pause_key is not None:
            key_map.update({'PAUSE': pause_key, 'BREAK': pause_key})
        ctrl_r_key = getattr(keyboard.Key, 'ctrl_r', None)
        if ctrl_r_key is not None:
            key_map.update({'RIGHT_CTRL': ctrl_r_key, 'CTRL_R': ctrl_r_key, 'RCTRL': ctrl_r_key})
        scroll_lock_key = getattr(keyboard.Key, 'scroll_lock', None)
        if scroll_lock_key is not None:
            key_map['SCROLL_LOCK'] = scroll_lock_key

        # AltGr aliases (layout-dependent naming)
        if alt_gr_key is not None:
            key_map.update({
                'ALT_GR': alt_gr_key,
                'ALTGR': alt_gr_key,
                'RIGHT_ALT': alt_gr_key,
                'RALT': alt_gr_key,
            })

        hotkey_norm = hotkey.upper().replace('-', '_').replace(' ', '_')
        target_key = key_map.get(hotkey_norm)

        def _extract_vk(key_obj):
            if key_obj is None:
                return None
            vk = getattr(key_obj, 'vk', None)
            if vk is not None:
                return vk
            value = getattr(key_obj, 'value', None)
            if value is not None:
                vk = getattr(value, 'vk', None)
                if vk is not None:
                    return vk
            scan_code = getattr(key_obj, 'scan_code', None)
            if scan_code is not None:
                return scan_code
            return None

        # AltGr special handling: on Linux/X11 systems AltGr can be various keysyms
        # See: /usr/include/X11/keysymdef.h
        altgr_vk_codes = {
            65027,  # 0xFE03 = XK_ISO_Level3_Shift (AltGr on European ISO keyboards: DE, CH, FR, etc.)
            65406,  # 0xFF7E = XK_Alt_R (Right Alt on US keyboards)
            65312,  # 0xFF20 = XK_Multi_key (Compose, sometimes used)
            65511,  # 0xFFE7 = XK_Meta_L (rare)
            65512,  # 0xFFE8 = XK_Meta_R (rare)
            65513,  # 0xFFE9 = XK_Alt_L
            65514,  # 0xFFEA = XK_Alt_R (alternative)
        }
        altgr_key_vk = _extract_vk(alt_gr_key)
        if altgr_key_vk:
            altgr_vk_codes.add(altgr_key_vk)
        is_altgr_hotkey = hotkey_norm in ('ALT_GR', 'ALTGR', 'RIGHT_ALT', 'RALT')

        if not target_key and not is_altgr_hotkey:
            print(f"  ❌ Unknown hotkey: {hotkey}")
            print(f"     Available: {', '.join(sorted(set(key_map.keys())))}")
            sys.exit(1)

        state = HotkeyState()

        def is_hotkey(key):
            """Check if key matches configured hotkey"""
            if target_key and key == target_key:
                return True
            if is_altgr_hotkey:
                key_vk = _extract_vk(key)
                if key_vk in altgr_vk_codes:
                    return True
            return False

        def on_press(key):
            if is_hotkey(key):
                log.debug(f"🔑 Hotkey PRESS detected: {key}")
                state.press()
            else:
                state.cancel()

        def on_release(key):
            if is_hotkey(key):
                log.debug(f"🔑 Hotkey RELEASE detected: {key}")
                state.release()

        print(f"  🎹 Hotkey: {hotkey}")
        print("  📍 Method: pynput (global keyboard listener)")
        print("  📍 PTT mode: hold key ≥300ms = Push-to-Talk")

        # Retry loop: restart listener if X11 connection breaks
        # (e.g. screen lock, display manager restart, Xlib broken pipe)
        while not should_exit:
            try:
                with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
                    listener.join()
                if should_exit:
                    break
                log.warning("  ⚠ Hotkey listener exited unexpectedly — restarting in 3s...")
                time.sleep(3)
            except Exception as e:
                if should_exit:
                    break
                log.warning(f"  ⚠ Hotkey listener error: {e} — restarting in 3s...")
                time.sleep(3)

    except ImportError:
        return False

    return True


def listen_evdev_hotkey(hotkey):
    """Listen for global hotkey via evdev (raw /dev/input).

    pynput's Linux backend only sees key events the X server receives, which
    under a native Wayland session (gnome-wayland etc.) only happens while an
    XWayland client has focus. Reading /dev/input directly bypasses the
    compositor/X server entirely, so the hotkey works regardless of window focus.
    Requires read access to /dev/input/event* — granted via a uaccess udev
    tag (see install.sh), not group membership: group changes only apply
    after a fresh login, uaccess applies immediately.
    """
    try:
        import evdev
        from evdev import ecodes
    except ImportError:
        return False

    hotkey_norm = hotkey.upper().replace('-', '_').replace(' ', '_')
    is_altgr_hotkey = hotkey_norm in ('ALT_GR', 'ALTGR', 'RIGHT_ALT', 'RALT')

    key_code_map = {
        'F1': ecodes.KEY_F1, 'F2': ecodes.KEY_F2, 'F3': ecodes.KEY_F3, 'F4': ecodes.KEY_F4,
        'F5': ecodes.KEY_F5, 'F6': ecodes.KEY_F6, 'F7': ecodes.KEY_F7, 'F8': ecodes.KEY_F8,
        'F9': ecodes.KEY_F9, 'F10': ecodes.KEY_F10, 'F11': ecodes.KEY_F11, 'F12': ecodes.KEY_F12,
        'PAUSE': ecodes.KEY_PAUSE, 'BREAK': ecodes.KEY_PAUSE,
        'SCROLL_LOCK': ecodes.KEY_SCROLLLOCK,
        'RIGHT_CTRL': ecodes.KEY_RIGHTCTRL, 'CTRL_R': ecodes.KEY_RIGHTCTRL, 'RCTRL': ecodes.KEY_RIGHTCTRL,
    }
    target_code = key_code_map.get(hotkey_norm)
    if target_code is None and not is_altgr_hotkey:
        log.warning(f"  ⚠ evdev: unknown hotkey '{hotkey}' — falling back")
        return False

    def is_hotkey_code(code):
        return code == ecodes.KEY_RIGHTALT if is_altgr_hotkey else code == target_code

    try:
        devices = [evdev.InputDevice(p) for p in evdev.list_devices()]
    except Exception as e:
        log.warning(f"  ⚠ evdev: cannot list input devices: {e}")
        return False

    keyboards = [
        d for d in devices
        if d.name != UINPUT_NAME and ecodes.KEY_A in d.capabilities().get(ecodes.EV_KEY, [])
    ]
    for d in devices:
        if d not in keyboards:
            d.close()

    if not keyboards:
        log.warning("  ⚠ evdev: no readable keyboard devices found (missing udev uaccess rule? see install.sh) — falling back")
        return False

    print(f"  🎹 Hotkey: {hotkey}")
    print("  📍 Method: evdev (raw /dev/input, Wayland-safe)")
    print("  📍 PTT mode: hold key ≥300ms = Push-to-Talk")
    log.info(f"  📍 evdev: monitoring {len(keyboards)} keyboard device(s)")

    state = HotkeyState()
    sel = selectors.DefaultSelector()
    for dev in keyboards:
        sel.register(dev, selectors.EVENT_READ)

    try:
        while not should_exit:
            try:
                for sel_key, _ in sel.select(timeout=1.0):
                    dev = sel_key.fileobj
                    try:
                        for event in dev.read():
                            if event.type != ecodes.EV_KEY:
                                continue
                            if is_hotkey_code(event.code):
                                if event.value == 1:
                                    state.press()
                                elif event.value == 0:
                                    state.release()
                            elif event.value == 1:
                                state.cancel()
                    except BlockingIOError:
                        continue
            except Exception as e:
                if should_exit:
                    break
                log.warning(f"  ⚠ evdev listener error: {e} — restarting in 3s...")
                time.sleep(3)
    finally:
        for dev in keyboards:
            try:
                sel.unregister(dev)
                dev.close()
            except Exception:
                pass

    return True


def listen_xbindkeys_hotkey(hotkey):
    """Fallback: Enter-based input"""
    print("  ⚠️  pynput not installed.")
    print("  Install: pip install pynput")
    print()

    while not should_exit:
        try:
            input("  ⏎  Press ENTER to record (Ctrl+C to exit)... ")
            thread = threading.Thread(target=do_voice_input, daemon=True)
            thread.start()
            thread.join()
        except (EOFError, KeyboardInterrupt):
            break


def main():
    global model, should_exit, engine_type
    global MODEL_SIZE, LANGUAGE, ENGINE, BEAM_SIZE, INITIAL_PROMPT
    global SILENCE_DURATION, SILENCE_THRESHOLD
    global VAD_ENABLED, VAD_THRESHOLD, VAD_MIN_SILENCE_MS
    global INPUT_DEVICE
    global CUSTOM_RECORD_START_SOUND, CUSTOM_RECORD_END_SOUND, KEEP_OUTPUT_AWAKE
    global WHISPER_API_BASE_URL, WHISPER_API_KEY, WHISPER_API_MODEL
    global IDLE_CLOSE_SECONDS, ACTION_TRIGGERS, ACTION_COOLDOWN_MS, AUTO_PROMPT_FROM_TRIGGERS, WATCH_ACTIVE
    global WATCH_MAX_SEGMENT_MS, WATCH_SILENCE_MS, WATCH_MIN_SEGMENT_MS
    global WAYLAND_METHOD, PORTAL_SHORTCUT
    global COMPUTE_TYPE, CPU_FALLBACK_MAX_S, TRANSCRIPT_NOTIFY_S, TRAY_ENABLED, NOTIFY_SECONDS

    _setup_logging()
    if not shutil.which("parec"):
        print("❌ parec not found. Install pulseaudio-utils (Debian/Ubuntu/Fedora) or libpulse (Arch).")
        sys.exit(1)

    # ── Load config file (defaults) ──────────────────────────────
    cfg = load_config()
    rec = cfg.get("recording", {})
    vad = cfg.get("vad", {})
    sounds = cfg.get("sounds", {})
    api_cfg = cfg.get("api", {})
    watch_cfg = cfg.get("watch", {})
    actions_cfg = cfg.get("actions", {})

    # Input device override from [recording] section
    # Value is a PulseAudio source name (e.g. "bluez_input.XX:XX:XX:XX:XX:XX")
    if rec.get("device") is not None:
        INPUT_DEVICE = str(rec["device"])
        log.info(f"  Config: device override = {INPUT_DEVICE}")

    wayland_cfg = cfg.get("wayland", {})
    WAYLAND_METHOD = str(wayland_cfg.get("method", "auto")).lower()
    if WAYLAND_METHOD not in ("auto", "portal", "kernel"):
        log.warning(f"  Config: unknown wayland method {WAYLAND_METHOD!r} — using auto")
        WAYLAND_METHOD = "auto"
    PORTAL_SHORTCUT = wayland_cfg.get("portal_shortcut")

    # Config values as defaults (CLI overrides these)
    if rec.get("compute_type"):
        COMPUTE_TYPE = str(rec["compute_type"])
    if rec.get("cpu_fallback_max_seconds") is not None:
        CPU_FALLBACK_MAX_S = int(rec["cpu_fallback_max_seconds"])
    if vad.get("enabled") is not None:    VAD_ENABLED        = vad["enabled"]
    if vad.get("threshold") is not None:  VAD_THRESHOLD      = float(vad["threshold"])
    if vad.get("min_silence_ms"):         VAD_MIN_SILENCE_MS = int(vad["min_silence_ms"])
    if sounds.get("start"):               CUSTOM_RECORD_START_SOUND = sounds["start"]
    if sounds.get("stop"):                CUSTOM_RECORD_END_SOUND   = sounds["stop"]
    notif_cfg = cfg.get("notifications", {})
    if notif_cfg.get("transcript_seconds") is not None:
        TRANSCRIPT_NOTIFY_S = int(notif_cfg["transcript_seconds"])
    if notif_cfg.get("seconds") is not None:
        NOTIFY_SECONDS = int(notif_cfg["seconds"])
    if cfg.get("tray", {}).get("enabled") is not None:
        TRAY_ENABLED = bool(cfg["tray"]["enabled"])
    if sounds.get("keep_output_awake") is not None:
        KEEP_OUTPUT_AWAKE = bool(sounds["keep_output_awake"])
    if api_cfg.get("base_url"):           WHISPER_API_BASE_URL = api_cfg["base_url"]
    if api_cfg.get("api_key"):            WHISPER_API_KEY      = api_cfg["api_key"]
    if api_cfg.get("model"):              WHISPER_API_MODEL    = api_cfg["model"]

    if watch_cfg.get("idle_auto_close_seconds") is not None:
        try:
            IDLE_CLOSE_SECONDS = int(watch_cfg["idle_auto_close_seconds"])
        except Exception:
            pass
    WATCH_ACTIVE = watch_cfg.get("enabled") is True

    if watch_cfg.get("max_segment_ms") is not None:
        try:
            WATCH_MAX_SEGMENT_MS = int(watch_cfg["max_segment_ms"])
        except Exception:
            pass
    if watch_cfg.get("silence_ms") is not None:
        try:
            WATCH_SILENCE_MS = int(watch_cfg["silence_ms"])
        except Exception:
            pass
    if watch_cfg.get("min_segment_ms") is not None:
        try:
            WATCH_MIN_SEGMENT_MS = int(watch_cfg["min_segment_ms"])
        except Exception:
            pass

    if actions_cfg.get("action_cooldown_ms") is not None:
        try:
            ACTION_COOLDOWN_MS = int(actions_cfg["action_cooldown_ms"])
        except Exception:
            pass
    if actions_cfg.get("auto_prompt_from_triggers") is not None:
        AUTO_PROMPT_FROM_TRIGGERS = bool(actions_cfg.get("auto_prompt_from_triggers"))

    ACTION_TRIGGERS = actions_cfg.get("triggers", []) if isinstance(actions_cfg.get("triggers", []), list) else []

    parser = argparse.ArgumentParser(
        description='OkaWhisp - System-Level Voice Input',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python okawhisp.py                                       # Default (AltGr, medium, German)
  python okawhisp.py --model small --language en           # English, faster
  python okawhisp.py --engine api --api-key sk-...         # OpenAI API
  python okawhisp.py --engine api \\
    --api-url https://api.groq.com/openai/v1 --api-key gsk_  # Groq (free, fast)
  python okawhisp.py --prompt "NestJS, Flutter, API"        # Technical terms as context
  python okawhisp.py --beam-size 1                          # Faster, slightly less accurate

Config file: ~/.config/okawhisp/config.toml
        """
    )
    parser.add_argument('--key', default=rec.get('key', 'RIGHT_CTRL'),
                        help='Recording hotkey (RIGHT_CTRL, PAUSE, SCROLL_LOCK, ALT_GR, or F1-F12, default: RIGHT_CTRL)')
    parser.add_argument('--model', default=rec.get('model', 'medium'),
                        help='Whisper Model: tiny/base/small/medium/large-v3 (default: medium)')
    parser.add_argument('--language', default=rec.get('language', 'de'),
                        help='Language: de/en/fr/es/... or "auto" (default: de)')
    parser.add_argument('--engine', default=rec.get('engine', 'faster'),
                        choices=['faster', 'openai', 'api'],
                        help='Engine: faster | openai (local) | api (OpenAI-compatible)')
    parser.add_argument('--beam-size', type=int, default=rec.get('beam_size', 5),
                        help='Beam search size: 1=fast, 5=accurate (default: 5)')
    parser.add_argument('--prompt', default=rec.get('prompt', None),
                        help='Context prompt for better recognition of technical terms')
    parser.add_argument('--silence', type=float, default=rec.get('silence', 2.0),
                        help='Silence duration in seconds until auto-stop (default: 2.0)')
    parser.add_argument('--threshold', type=int, default=200,
                        help='Silence RMS threshold (default: 200)')
    parser.add_argument('--api-url', default=None,
                        help='API base URL for engine=api (default: OpenAI)')
    parser.add_argument('--api-key', default=None,
                        help='API key for engine=api (or OPENAI_API_KEY env var)')
    parser.add_argument('--api-model', default=None,
                        help='Model name for engine=api (default: whisper-1)')
    args = parser.parse_args()

    MODEL_SIZE = args.model
    LANGUAGE = None if args.language == "auto" else args.language
    ENGINE = args.engine
    BEAM_SIZE = args.beam_size
    INITIAL_PROMPT = args.prompt
    SILENCE_DURATION = args.silence
    SILENCE_THRESHOLD = args.threshold
    engine_type = args.engine

    _apply_auto_prompt_from_triggers()

    # API configuration (CLI overrides config file)
    if args.api_url:   WHISPER_API_BASE_URL = args.api_url
    if args.api_key:   WHISPER_API_KEY      = args.api_key
    if args.api_model: WHISPER_API_MODEL    = args.api_model

    print()
    print("=" * 60)
    print("🎤 OkaWhisp - System-Level Voice Input")
    print("=" * 60)
    print()
    log.info("=" * 60)
    log.info("🎤 OkaWhisp starting")
    log.info(f"   Log file: {LOG_FILE}")
    log.info("=" * 60)
    log.info(f"  ⚙️  idle_auto_close_seconds={IDLE_CLOSE_SECONDS} | triggers={len(ACTION_TRIGGERS)}")
    log.info(f"  ⚙️  watch: {'on' if WATCH_ACTIVE else 'off'} | VAD-based | max_seg={WATCH_MAX_SEGMENT_MS}ms silence={WATCH_SILENCE_MS}ms min_seg={WATCH_MIN_SEGMENT_MS}ms")

    # Signal Handler
    def signal_handler(sig, frame):
        global should_exit
        should_exit = True
        print("\n\n👋 OkaWhisp finished.")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Control socket (okawhispctl) — starts early, no audio interaction.
    # Watch thread is started after full init (model load + warmup + stream open)
    # to avoid a race where it opens the stream before full init completes.
    _start_control_server()
    start_tray()
    start_output_keepalive()

    # ── Pre-flight checks (before slow model loading) ─────────
    if _is_wayland():
        problems = [f"{t} not found (install wl-clipboard)" for t in ("wl-copy", "wl-paste") if not shutil.which(t)]
        typing_problem = _setup_wayland_typing()
        if typing_problem:
            problems.append(f"{typing_problem} — run the installer again")
        for problem in problems:
            print(f"  ⚠️  Wayland typing will not work: {problem}")
            log.warning(f"  Wayland typing will not work: {problem}")
        if not problems:
            how = "desktop portal" if _typing_via_portal else "virtual keyboard"
            print(f"  ✅ Wayland — typing via clipboard + {how}")
    else:
        # X11: xdotool is essential for typing — check early, before a model download.
        try:
            subprocess.run(['xdotool', '--version'], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("  ❌ xdotool not found! Install via: sudo apt install xdotool")
            sys.exit(1)
        print("  ✅ X11 — typing via xdotool")
        log.warning("  X11 support is deprecated and will be removed in OkaWhisp 2.0 — please use a Wayland session")
    print()

    # GPU check
    device = "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            device = "cuda"
            gpu_name = torch.cuda.get_device_name(0)
            print(f"  🖥️  GPU: {gpu_name}")
        else:
            print("  ⚠️  No CUDA GPU found, using CPU")
    except ImportError:
        if engine_type == "faster":
            device = "cuda"  # faster-whisper checks itself
        print("  ⚠️  PyTorch not available, engine decides device")

    # Check if whisper-server is already running (then no local loading needed)
    _server_available = False
    try:
        import urllib.request
        with urllib.request.urlopen(f"{WHISPER_SERVER_URL}/health", timeout=2) as r:
            if r.read().strip() == b'"ok"':
                _server_available = True
    except Exception:
        pass

    if engine_type == "api":
        # No local model needed — transcription via API
        api_host = WHISPER_API_BASE_URL.split("/")[2] if "//" in WHISPER_API_BASE_URL else WHISPER_API_BASE_URL
        print(f"  🌐 API-Engine: {api_host} (Model: {WHISPER_API_MODEL})")
        if not WHISPER_API_KEY:
            print("  ⚠️  No API key set — set OPENAI_API_KEY or use --api-key")
    elif _server_available:
        print(f"  ✅ whisper-server reachable ({WHISPER_SERVER_URL}) — no local model needed")
        print("  🔗 Using server GPU for transcription")
    else:
        # Load Whisper model locally
        print(f"  📦 Loading Whisper model '{MODEL_SIZE}' ({engine_type} engine)...")
        print("     (loaded from local cache; only the very first start downloads it)")
        load_start = time.time()
        try:
            if engine_type == "faster":
                model = load_model_faster_whisper(MODEL_SIZE, device)
                print(f"  ✅ faster-whisper loaded ({time.time() - load_start:.1f}s)")
            else:
                model = load_model_openai_whisper(MODEL_SIZE, device)
                print(f"  ✅ openai-whisper loaded ({time.time() - load_start:.1f}s)")
        except Exception as e:
            print(f"  ⚠️  GPU failed ({e}), trying CPU...")
            try:
                if engine_type == "faster":
                    model = load_model_faster_whisper(MODEL_SIZE, "cpu")
                else:
                    model = load_model_openai_whisper(MODEL_SIZE, "cpu")
                print("  ✅ Model loaded (CPU Fallback)")
            except Exception as e2:
                print(f"  ❌ Model could not be loaded: {e2}")
                sys.exit(1)

    print()

    # Load silero-vad
    if VAD_ENABLED:
        print("  📦 Loading silero-vad model...")
        vad_start = time.time()
        load_vad_model()
        if _vad_model is not None:
            print(f"  ✅ silero-vad loaded ({time.time() - vad_start:.1f}s)")
        else:
            print("  ⚠️  silero-vad not available → RMS-Fallback active")
    print()

    # Whisper warmup — first CUDA inference compiles kernels (3–8s).
    # Run a tiny silent dummy through transcribe_faster_whisper now so the
    # first real speech segment is not dropped.
    if engine_type in ("faster", "api") or _server_available:
        print("  🔥 Warming up Whisper (first CUDA run)...", end=" ", flush=True)
        try:
            _warmup_audio = np.zeros(int(SAMPLE_RATE * 0.5), dtype=np.float32)
            transcribe_faster_whisper(_warmup_audio)
            print("done")
        except Exception as _we:
            print(f"skipped ({_we})")
    elif engine_type == "openai" and model is not None:
        print("  🔥 Warming up Whisper (first CUDA run)...", end=" ", flush=True)
        try:
            import torch
            _warmup_audio = np.zeros(int(SAMPLE_RATE * 0.5), dtype=np.float32)
            model.transcribe(_warmup_audio)
            print("done")
        except Exception as _we:
            print(f"skipped ({_we})")
    print()

    vad_status = f"silero-vad (threshold={VAD_THRESHOLD}, silence={VAD_MIN_SILENCE_MS}ms)" \
                 if (VAD_ENABLED and _vad_model is not None) \
                 else f"RMS (threshold={SILENCE_THRESHOLD}, silence={SILENCE_DURATION}s)"
    print()
    print("─" * 60)
    print("  ⚙️  Configuration:")
    if engine_type == "api":
        api_host = WHISPER_API_BASE_URL.split("/")[2] if "//" in WHISPER_API_BASE_URL else WHISPER_API_BASE_URL
        print(f"     Engine:      api  ({api_host})")
        print(f"     API-Model:  {WHISPER_API_MODEL}")
    else:
        print(f"     Engine:      {engine_type}-whisper")
        print(f"     Model:      {MODEL_SIZE}")
        print(f"     Beam Size:   {BEAM_SIZE}")
    print(f"     Language:     {LANGUAGE or 'auto-detect'}")
    print(f"     Prompt:      {INITIAL_PROMPT or '(none)'}")
    print(f"     VAD:         {vad_status}")
    print(f"     Max duration: {MAX_RECORD_SECONDS}s")
    print("─" * 60)
    print()

    # parec warm start; close again after idle timeout.
    try:
        _open_audio_stream()
        dev_info = _mic_device_info()
        print(f"  ✅ Audio initialized via parec (idle-close={IDLE_CLOSE_SECONDS}s)")
        log.info(f"  ✅ parec initialized | Input device: {dev_info}")
        _schedule_idle_close(seconds=IDLE_CLOSE_SECONDS if WATCH_ACTIVE else 0, reason="startup-idle")
    except Exception as e:
        log.error(f"  ❌ Audio initialization failed: {e}")
        print(f"  ❌ Audio initialization failed: {e}")
        sys.exit(1)

    # Start hotkey listener
    print("  🔊 Starting hotkey listener...")
    print()
    print("  ┌─────────────────────────────────────────────────┐")
    print(f"  │  Press [{args.key}] to record                │")
    print("  │  Speak → Silence → Auto-stop → Type       │")
    print("  │  Text is typed into the active window             │")
    print("  │                                                 │")
    print("  │  Ctrl+C to exit                                 │")
    print("  └─────────────────────────────────────────────────┘")
    print()

    # Signal readiness — plays after model load + warmup, right before hotkey loop.
    play_sound("startup_ready")
    log.info("  ✅ Startup complete — watch mode ready")

    # Start watch thread here, after full init (model loaded, stream opened).
    # This ensures the watch loop gets a clean parec process.
    _start_watch_thread()

    # Wayland: kernel devices if accessible, else the desktop portal.
    # X11 (deprecated): pynput, then evdev, then Enter-key input.
    is_linux = sys.platform.startswith("linux")
    started = False
    if _is_wayland():
        if WAYLAND_METHOD != "portal":
            started = listen_evdev_hotkey(args.key)
        if not started and WAYLAND_METHOD != "kernel":
            started = listen_portal_hotkey(args.key)
        if not started:
            # Typical after switching from X11 to Wayland: the installer has to run once more.
            log.warning("  ⚠ No way to detect the hotkey on this Wayland desktop — run the installer again")
            notify("❌ Hotkey does not work yet", "OkaWhisp needs keyboard access on Wayland. "
                   "Please run the installer again in this session.", "critical")
    if not started:
        started = listen_keyboard_hotkey(args.key)
    if not started and is_linux:
        started = listen_evdev_hotkey(args.key)
    if not started:
        listen_xbindkeys_hotkey(args.key)

    # Cleanup on exit
    _cancel_idle_close_timer()
    _close_audio_stream("shutdown")


if __name__ == "__main__":
    main()
