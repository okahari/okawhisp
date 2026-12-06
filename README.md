# OkaWhisp

[![CI](https://github.com/okahari/okawhisp/actions/workflows/ci.yml/badge.svg)](https://github.com/okahari/okawhisp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Linux](https://img.shields.io/badge/platform-Linux-lightgrey)

**Local voice typing for Linux** — press a key, speak, and your words are typed into whatever window has focus: terminal, browser, chat, editor.

Speech recognition runs **entirely on your machine** with [Whisper](https://github.com/SYSTRAN/faster-whisper). No account, no cloud, no audio leaves your computer.

## Features

- **Global hotkey** (Pause by default; F1–F12, Scroll Lock, AltGr configurable) — works in any window
- **Wayland and X11** — detected automatically at startup
- **Push-to-talk or toggle** — hold the key while speaking, or tap to start and stop
- **Automatic stop** when you stop talking (voice activity detection with [silero-vad](https://github.com/snakers4/silero-vad))
- **GPU-accelerated** (CUDA) — and if the GPU runs out of memory (e.g. while gaming), short recordings are transcribed on the CPU instead
- **Audio and desktop feedback** — start/stop sounds, a notification with the full transcript, error notifications
- **Tray icon** — turns red while recording and lists the last 10 transcripts; click one to copy it (handy when text went to the wrong window)
- **Watch mode** (optional) — always-on listening for spoken commands that run your own scripts
- **Runs as a systemd user service** — starts with your session, restarts on crash

## Requirements

- Linux with **systemd** and **PipeWire or PulseAudio**
- Python **3.10+**
- Developed and tested on Ubuntu / Pop!_OS 24.04. The installer also supports the Fedora, Arch and openSUSE package managers.
- Optional: NVIDIA GPU with CUDA for fast, high-quality transcription. Without a GPU a small model runs on the CPU.
- ~3–6 GB disk space (PyTorch + Whisper model)

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/okahari/okawhisp/main/install.sh | bash
```

Prefer to read the script first? Download it, inspect it, then run it:

```bash
curl -fsSLO https://raw.githubusercontent.com/okahari/okawhisp/main/install.sh
less install.sh
bash install.sh
```

The installer:

1. installs system packages (`xdotool`, `pulseaudio-utils`, `ydotool`, `wl-clipboard`, `python3-venv`) — asks for `sudo`
2. adds a udev rule for keyboard access on Wayland (see [Privacy & permissions](#privacy--permissions)) — asks for `sudo`
3. creates a **private virtual environment** in `~/.local/share/okawhisp/venv` and installs the Python dependencies there (your system Python stays untouched)
4. picks a Whisper model that fits your GPU and downloads it once
5. installs and starts the `okawhisp` systemd user service

Then press **Pause** and start talking.

Running the installer again updates OkaWhisp and keeps your config.

## Usage

| Action | How |
|---|---|
| Dictate (toggle) | Tap **Pause**, speak, it stops automatically after a pause |
| Dictate (push-to-talk) | Hold **Pause** while speaking, release to finish — text is sent with Enter |
| Watch the logs | `journalctl --user -u okawhisp -f` |
| Restart after config changes | `systemctl --user restart okawhisp` |

### CLI

Control the running service with `okawhisp`:

```bash
okawhisp status                       # daemon status
okawhisp type "hello world"           # type text into the focused window
okawhisp watch start | stop           # enable / disable watch mode
okawhisp watch duration 5m            # enable watch mode for 5 minutes
okawhisp model status                 # active engine/model and cached models
okawhisp model set faster large-v3    # switch model and restart
okawhisp test trigger type_here --text "hello"   # test a voice command
```

## Configuration

All settings live in `~/.config/okawhisp/config.toml` (created by the installer). See [`config.example.toml`](config.example.toml) for every option.

```toml
[recording]
key = "PAUSE"
model = "large-v3"
language = "de"            # or "en", or "auto"
engine = "faster"
# cpu_fallback_max_seconds = 180   # GPU out of memory → CPU for recordings up to 3 min

[vad]
min_silence_ms = 2500      # stop after 2.5 s of silence

# Voice commands (watch mode): run any command when a phrase is heard.
# The recognized text is passed in $OKAWHISP_TEXT.
[[actions.triggers]]
name = "type_here"
match = ["type here", "write here"]
command = "/bin/bash"
args = ["-lc", "okawhispctl type \"$OKAWHISP_TEXT\""]
```

Changes take effect after `systemctl --user restart okawhisp`.

## Models

| Model | Download | GPU memory (approx.) | Quality |
|-------|----------|----------------------|---------|
| tiny | 75 MB | ~0.5 GB | Basic |
| base | 145 MB | ~0.7 GB | Good |
| small | 470 MB | ~1 GB | High |
| medium | 1.5 GB | ~2.5 GB | Very high |
| large-v3 | 3 GB | ~4 GB | Best |

The installer picks the largest model that comfortably fits your GPU. Systems without a CUDA GPU use `tiny` with int8 quantization on the CPU.

**CPU fallback:** if the GPU is out of memory, recordings up to `cpu_fallback_max_seconds` (default 3 min) are transcribed with the same model on the CPU. Quality is identical; it is slower (large-v3 on a modern 8-core CPU ≈ 1/5 of real time, so 1 min of speech takes ~12 s).

## How it works

```
hotkey ──▶ parec (PipeWire/PulseAudio, 16 kHz mono) ──▶ silero-vad stops on silence
       ──▶ faster-whisper (GPU, CPU fallback) ──▶ text typed via xdotool (X11) or clipboard + ydotool (Wayland)
```

The model stays loaded in the background service, so transcription starts immediately.

## Privacy & permissions

OkaWhisp is designed to keep your voice on your machine. Because it listens to the microphone and the keyboard, here is exactly what it does:

- **Fully offline after installation.** Audio is transcribed locally. The model is loaded from the local cache; the network is only used once to download it (and by the installer). Nothing is uploaded — unless you explicitly configure the optional `api` engine to use a remote transcription service.
- **Microphone:** in normal use the microphone is read only while you are dictating. If you enable **watch mode**, the microphone stays open and speech is transcribed continuously so that voice commands can be detected. Transcripts are written to the local log file.
- **Keyboard access (Wayland):** to see the hotkey under Wayland, OkaWhisp reads keyboard events from `/dev/input`. The installer grants the logged-in user read access to keyboard devices via the udev rule `/etc/udev/rules.d/70-okawhisp-input.rules` (`TAG+="uaccess"`). OkaWhisp only reacts to the configured hotkey and does not record other keys — but be aware that this rule allows any program running as your user to read keyboard input. The uninstaller removes it.
- **Typing:** text is inserted with `xdotool` (X11) or via the clipboard and `ydotool` (Wayland). On Wayland the clipboard is used briefly for pasting and then restored.
- **Logs:** `~/.local/share/okawhisp/okawhisp.log` (rotating, max. 4 × 2 MB) contains timing information and the transcribed text. Delete it at any time.

## Troubleshooting

| Problem | Check |
|---------|-------|
| No audio input | `pactl list sources short` — is the mic listed and not muted? |
| No start/stop sound | `grep "Sound\[" ~/.local/share/okawhisp/okawhisp.log \| tail` — shows output device, mute state and volume for every sound |
| Text not typed (X11) | `xdotool getactivewindow` — confirms xdotool can see the window |
| Text not typed (Wayland) | `systemctl --user status ydotoold` — ydotoold must run and wl-clipboard be installed |
| Hotkey not detected (Wayland) | `ls /etc/udev/rules.d/70-okawhisp-input.rules` — if missing, re-run the installer |
| "CUDA out of memory" | Another program (often a game) uses the GPU. Short recordings fall back to the CPU automatically. |
| No GPU used | `~/.local/share/okawhisp/venv/bin/python -c "import torch; print(torch.cuda.is_available())"` |

## Uninstall

```bash
curl -fsSL https://raw.githubusercontent.com/okahari/okawhisp/main/install.sh | bash -s -- --uninstall
```

Removes the service, the program files, the virtual environment and the udev rule. Your config (`~/.config/okawhisp`) and downloaded models (`~/.cache/huggingface`) are kept.

### Upgrading from versions before 1.0

Older installers put the Python packages into your user site-packages (`pip install --user --break-system-packages`). The current installer uses a private venv instead. After upgrading you can remove the old packages if no other tool needs them:

```bash
python3 -m pip uninstall --break-system-packages torch faster-whisper silero-vad pynput evdev hf-transfer   # hf-transfer is no longer used
```

## Development

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
ruff check .
shellcheck -S warning install.sh okawhisp-launcher.sh
pytest
```

The tests cover config parsing, trigger matching and helpers; they need neither a GPU nor PyTorch. Run the daemon from a checkout with `python3 okawhisp.py`. It needs the runtime dependencies: `pip install torch --index-url https://download.pytorch.org/whl/cu126` (CUDA 12 build — the default PyPI wheel targets CUDA 13, which faster-whisper cannot use) and `pip install -r requirements.txt`.

Issues and pull requests are welcome.

## License

[MIT](LICENSE) © okahari
