#!/usr/bin/env bash
# okawhisp installer — Linux (systemd user service)
#
# Install / update:  curl -fsSL https://raw.githubusercontent.com/okahari/okawhisp/main/install.sh | bash
# From a checkout:   bash install.sh              (installs the files of that checkout)
# Uninstall:         bash install.sh --uninstall  (or: curl … | bash -s -- --uninstall)
# Single-key hotkey: bash install.sh --kernel-input  (Wayland: use /dev/input instead of the desktop portals)
# Packages only:     bash install.sh --deps-only  (used by CI to test distributions)
#
# Python dependencies go into a private virtual environment
# (~/.local/share/okawhisp/venv) — nothing is installed into the system or
# user-wide Python.
set -euo pipefail

REPO="${OKAWHISP_REPO:-https://raw.githubusercontent.com/okahari/okawhisp/main}"  # override for testing
INSTALL_DIR="$HOME/.local/share/okawhisp"
CONFIG_DIR="$HOME/.config/okawhisp"
CONFIG_FILE="$CONFIG_DIR/config.toml"
BIN_DIR="$HOME/.local/bin"
SERVICE_DIR="$HOME/.config/systemd/user"
SCRIPT="$INSTALL_DIR/okawhisp.py"
VENV_DIR="$INSTALL_DIR/venv"
VENV_PY="$VENV_DIR/bin/python"
DESKTOP_FILE="$HOME/.local/share/applications/io.github.okahari.okawhisp.desktop"
UDEV_RULE="/etc/udev/rules.d/70-okawhisp-input.rules"

# Run from a checkout → install that checkout, not whatever is on GitHub.
SRC_DIR=""
if [ -z "${OKAWHISP_REPO:-}" ] && [ -f "${BASH_SOURCE[0]:-}" ]; then
    SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    [ -f "$SRC_DIR/okawhisp.py" ] || SRC_DIR=""
fi

# ── Colors ────────────────────────────────────────────────────────────────────
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
ok()   { echo -e "${GREEN}✓${NC} $*"; }
info() { echo -e "${YELLOW}→${NC} $*"; }
warn() { echo -e "${YELLOW}⚠${NC} $*"; }
err()  { echo -e "${RED}✗${NC} $*" >&2; exit 1; }

echo ""
echo "  🎤  okawhisp installer"
echo "  ─────────────────────────────────────"
echo ""

ACTION="install"
KERNEL_INPUT=0
case "${1:-}" in
    "")          ;;
    --uninstall) ACTION="uninstall" ;;
    --deps-only) ACTION="deps" ;;
    --kernel-input) KERNEL_INPUT=1 ;;
    *)           err "Unknown option: $1 (known: --uninstall, --kernel-input, --deps-only)" ;;
esac

[ "$(uname -s)" = "Linux" ] || err "Unsupported OS: $(uname -s). okawhisp supports Linux only."

if [ "$(id -u)" -eq 0 ]; then
    [ "$ACTION" = "deps" ] || err "Run this as your normal user, not as root — it asks for sudo when needed."
    SUDO=()
else
    SUDO=(sudo)
fi

# fetch <file in repo> <destination>
fetch() {
    if [ -n "$SRC_DIR" ]; then
        cp "$SRC_DIR/$1" "$2"
    else
        # -f: fail on HTTP errors instead of saving an error page
        curl -fsSL "$REPO/$1" -o "$2"
    fi
}

# ── Uninstall ─────────────────────────────────────────────────────────────────
if [ "$ACTION" = "uninstall" ]; then
    info "Uninstalling okawhisp..."
    if command -v systemctl &>/dev/null; then
        systemctl --user disable --now okawhisp.service 2>/dev/null || true
        rm -f "$SERVICE_DIR/okawhisp.service"
        systemctl --user daemon-reload 2>/dev/null || true
    fi
    rm -rf "$INSTALL_DIR"
    rm -f "$DESKTOP_FILE" "$BIN_DIR/okawhisp" "$BIN_DIR/okawhispctl" "$BIN_DIR/okawhisp-launcher.sh"
    ok "Removed service, program files and virtual environment"
    if [ -f "$UDEV_RULE" ]; then
        info "Removing keyboard access rule (needs sudo)..."
        sudo rm -f "$UDEV_RULE" && sudo udevadm control --reload-rules \
            && ok "Removed $UDEV_RULE" || warn "Could not remove $UDEV_RULE — delete it manually"
    fi
    echo ""
    echo "  Kept (delete manually if you want):"
    echo "    Config:          $CONFIG_DIR"
    echo "    Whisper models:  ~/.cache/huggingface/hub/models--Systran--faster-whisper-*"
    exit 0
fi

# ── 1. System dependencies ───────────────────────────────────────────────────
info "Checking system dependencies..."
SESSION_TYPE="${XDG_SESSION_TYPE:-}"

# A usable Python: the distribution's own one first. A conda/pyenv python3 that
# happens to come first in PATH would tie the venv to that installation.
PYTHON=""
find_python() {
    local c
    for c in /usr/bin/python3 python3 python3.13 python3.12 python3.11 python3.10; do
        if command -v "$c" &>/dev/null \
            && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
            PYTHON="$(command -v "$c")"
            return 0
        fi
    done
    return 1
}

# Prints everything that is still missing, one per line.
missing_deps() {
    local cmd
    for cmd in curl pactl parec paplay; do
        command -v "$cmd" &>/dev/null || echo "$cmd"
    done
    [ "$SESSION_TYPE" = "wayland" ] || command -v xdotool &>/dev/null || echo "xdotool"  # X11 only
    if ! find_python; then
        echo "python3 (3.10+)"
        return
    fi
    "$PYTHON" -c 'import venv, ensurepip' 2>/dev/null || echo "python3-venv"
    # evdev has no binary wheels: pip compiles it, which needs gcc and Python.h
    if [ ! -x "$VENV_PY" ] || ! "$VENV_PY" -c 'import evdev' 2>/dev/null; then
        command -v gcc &>/dev/null || echo "gcc"
        "$PYTHON" -c 'import os, sysconfig, sys
sys.exit(not os.path.exists(os.path.join(sysconfig.get_path("include"), "Python.h")))' \
            || echo "Python headers (python3-dev)"
    fi
}
missing_optional() {
    command -v wl-copy &>/dev/null || echo "wl-clipboard"   # typing + tray copy on Wayland
    [ "$SESSION_TYPE" = "wayland" ] || command -v xclip &>/dev/null || command -v xsel &>/dev/null || echo "xclip"  # tray copy on X11
}

# pkg_install <required|optional> <package...>
pkg_install() {
    local kind="$1"; shift
    case "$PKG" in
        apt)    "${SUDO[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y "$@" ;;
        dnf)    "${SUDO[@]}" dnf install -y "$@" ;;
        pacman) "${SUDO[@]}" pacman -S --needed --noconfirm "$@" ;;
        zypper) "${SUDO[@]}" zypper --non-interactive install "$@" ;;
    esac || { [ "$kind" = "required" ] && warn "Package installation reported an error (see above)."; return 0; }
}

PKG=""
for c in apt-get dnf pacman zypper; do
    command -v "$c" &>/dev/null && { PKG="${c%-get}"; break; }
done
case "$PKG" in
    apt)    REQUIRED=(pulseaudio-utils python3 python3-venv python3-dev gcc) ;;
    dnf)    REQUIRED=(pulseaudio-utils python3 python3-devel gcc) ;;
    pacman) REQUIRED=(libpulse python gcc) ;;
    zypper) REQUIRED=(pulseaudio-utils python3 python3-devel gcc) ;;
    *)      REQUIRED=() ;;
esac

[ "$SESSION_TYPE" = "wayland" ] || REQUIRED+=(xdotool)

MISSING="$(missing_deps)"
OPTIONAL="$(missing_optional)"
if [ -n "$MISSING$OPTIONAL" ]; then
    info "Missing: $(echo "$MISSING" "$OPTIONAL" | xargs)"
    if [ -n "$PKG" ]; then
        if [ "$PKG" = "apt" ]; then
            "${SUDO[@]}" apt-get update -qq || warn "apt-get update failed — trying with the existing package lists."
        fi
        if [ -n "$MISSING" ]; then
            command -v curl &>/dev/null || REQUIRED+=(curl)
            pkg_install required "${REQUIRED[@]}"
        fi
        # One by one: a package that a distribution does not have must not block the others.
        for p in $OPTIONAL; do pkg_install optional "$p"; done
    fi
    MISSING="$(missing_deps)"
    if [ -n "$MISSING" ]; then
        while IFS= read -r m; do echo "    - $m" >&2; done <<<"$MISSING"
        [ "$PKG" = "pacman" ] && warn "If packages were not found, update first: sudo pacman -Syu"
        err "Still missing (see list above). Install it with your package manager and run the installer again."
    fi
    OPTIONAL="$(missing_optional)"
    [ -z "$OPTIONAL" ] || warn "Optional tools not installed: $(echo "$OPTIONAL" | xargs) (clipboard functions)"
fi
find_python
ok "System dependencies OK ($("$PYTHON" --version), $PYTHON)"

# Wayland: a normal program can neither see global key presses nor type into
# other windows. Two ways:
#  - Desktop portals (standard): the desktop asks the user for permission.
#    Needs GlobalShortcuts + RemoteDesktop, e.g. GNOME 48+.
#  - Kernel devices: /dev/input and /dev/uinput, opened to the logged-in user by
#    a udev rule (uaccess: applies at once, without a new login). Works on every
#    desktop and allows single-key hotkeys, but for all programs of the user.
# X11 needs none of this.
has_portal() {
    busctl --user get-property org.freedesktop.portal.Desktop /org/freedesktop/portal/desktop \
        "org.freedesktop.portal.$1" version &>/dev/null
}
USE_PORTALS=0
if [ "$ACTION" = "install" ] && [ "$SESSION_TYPE" = "x11" ]; then
    warn "X11 support is deprecated and will be removed in OkaWhisp 2.0."
elif [ "$ACTION" = "install" ] && [ "$KERNEL_INPUT" -eq 0 ] && [ ! -f "$UDEV_RULE" ] \
    && has_portal GlobalShortcuts && has_portal RemoteDesktop; then
    USE_PORTALS=1
    ok "Using the desktop portals for shortcut and typing (no system rule needed)"
elif [ "$ACTION" = "install" ]; then
    RULES='SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_KEYBOARD}=="1", TAG+="uaccess"
KERNEL=="uinput", SUBSYSTEM=="misc", TAG+="uaccess", OPTIONS+="static_node=uinput"'
    if [ "$(cat "$UDEV_RULE" 2>/dev/null || true)" != "$RULES" ]; then
        info "Granting keyboard access for Wayland (hotkey and typing)..."
        if echo "$RULES" | sudo tee "$UDEV_RULE" >/dev/null && sudo udevadm control --reload-rules; then
            sudo modprobe uinput 2>/dev/null || true
            sudo udevadm trigger --subsystem-match=input || true
            sudo udevadm trigger --subsystem-match=misc --sysname-match=uinput || true
            ok "Keyboard access granted (no logout needed)"
        else
            warn "Could not install $UDEV_RULE — hotkey and typing will not work in Wayland windows."
        fi
    fi
fi

# ── 2. Virtual environment ───────────────────────────────────────────────────
if [ "$ACTION" = "deps" ]; then
    info "Testing virtual environment and evdev build..."
    TEST_VENV="$(mktemp -d)"
    trap 'rm -rf "$TEST_VENV"' EXIT
    "$PYTHON" -m venv "$TEST_VENV/venv"
    "$TEST_VENV/venv/bin/python" -m pip install --quiet evdev pynput numpy dbus-fast
    "$TEST_VENV/venv/bin/python" -c 'import evdev, numpy, dbus_fast'
    ok "Dependencies work on this system"
    exit 0
fi

# After a distribution upgrade (new Python version) an old venv is broken.
if [ -e "$VENV_DIR" ] && ! "$VENV_PY" -m pip --version &>/dev/null; then
    warn "Existing virtual environment no longer works (Python upgrade?) — recreating it."
    rm -rf "$VENV_DIR"
fi
if [ ! -x "$VENV_PY" ]; then
    mkdir -p "$INSTALL_DIR"
    "$PYTHON" -m venv "$VENV_DIR" || err "Could not create the virtual environment in $VENV_DIR."
fi
"$VENV_PY" -m pip install --quiet --upgrade pip
ok "Virtual environment ready ($VENV_DIR)"

# ── 3. Program files ─────────────────────────────────────────────────────────
info "Installing okawhisp from ${SRC_DIR:-$REPO}..."
mkdir -p "$INSTALL_DIR/sounds" "$BIN_DIR"
for f in okawhisp.py okawhispctl.py okawhisp_tray.py okawhisp_portal.py requirements.txt sounds/start.mp3 sounds/stop.mp3; do
    fetch "$f" "$INSTALL_DIR/$f"
done
fetch okawhisp-launcher.sh "$BIN_DIR/okawhisp-launcher.sh"
chmod +x "$SCRIPT" "$INSTALL_DIR/okawhispctl.py" "$BIN_DIR/okawhisp-launcher.sh"
ln -sf "$INSTALL_DIR/okawhispctl.py" "$BIN_DIR/okawhisp"
ln -sf "$INSTALL_DIR/okawhispctl.py" "$BIN_DIR/okawhispctl"  # name used by voice command triggers
mkdir -p "$(dirname "$DESKTOP_FILE")"
fetch io.github.okahari.okawhisp.desktop "$DESKTOP_FILE"  # identifies the app to the portals
ok "Program files installed to $INSTALL_DIR"

# ── 3b. GPU and default config ───────────────────────────────────────────────
VRAM_MB=0
if nvidia-smi -L &>/dev/null; then
    VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
    [[ "$VRAM_MB" =~ ^[0-9]+$ ]] || VRAM_MB=0
fi
if [ "$VRAM_MB" -gt 0 ]; then
    ok "NVIDIA GPU with $VRAM_MB MB memory"
else
    for d in /sys/bus/pci/devices/*; do
        if [ "$(cat "$d/vendor" 2>/dev/null)" = "0x10de" ] && [[ "$(cat "$d/class" 2>/dev/null)" == 0x03* ]]; then
            warn "NVIDIA GPU found, but its driver is not working (nvidia-smi fails) — using the CPU."
            warn "Common causes: driver not installed, reboot pending, or Secure Boot blocks an"
            warn "unsigned driver module (check: mokutil --sb-state). Fix it, then run this installer again."
            break
        fi
    done
fi

# Speech language from the system locale; Whisper detects it if we cannot tell.
LOCALE="${LC_ALL:-${LC_MESSAGES:-${LANG:-}}}"
SPEECH_LANG="${LOCALE%%[_.@]*}"
case "$SPEECH_LANG" in
    nb) SPEECH_LANG="no" ;;
    ar|bg|ca|cs|da|de|el|en|es|et|fa|fi|fr|he|hi|hr|hu|id|it|ja|ko|lt|lv|nl|nn|no|pl|pt|ro|ru|sk|sl|sr|sv|th|tr|uk|ur|vi|zh) ;;
    *) SPEECH_LANG="auto" ;;
esac

# Model for this hardware. int8_float16 needs about half the memory of float16.
COMPUTE=""
if   [ "$VRAM_MB" -ge 7500 ]; then MODEL="large-v3"
elif [ "$VRAM_MB" -ge 3800 ]; then MODEL="medium"; COMPUTE="int8_float16"
elif [ "$VRAM_MB" -ge 1900 ]; then MODEL="small";  COMPUTE="int8_float16"
elif [ "$(nproc)" -ge 8 ];    then MODEL="small"
else                               MODEL="base"
fi

if [ ! -f "$CONFIG_FILE" ]; then
    mkdir -p "$CONFIG_DIR"
    fetch config.example.toml "$CONFIG_FILE"
    sed -i -E \
        -e "s/^(model +=) \"[^\"]*\"/\1 \"$MODEL\"/" \
        -e "s/^(language +=) \"[^\"]*\"/\1 \"$SPEECH_LANG\"/" "$CONFIG_FILE"
    [ -z "$COMPUTE" ] || sed -i -E "s/^# (compute_type = )\"[^\"]*\"/\1\"$COMPUTE\"/" "$CONFIG_FILE"
    ok "Config created: $CONFIG_FILE (model $MODEL, language $SPEECH_LANG)"
else
    ok "Config exists at $CONFIG_FILE (kept unchanged)"
fi

# ── 4. Python dependencies ───────────────────────────────────────────────────
echo ""
info "Installing Python dependencies into the venv (the first run downloads several GB with an NVIDIA GPU)..."
echo ""
# PyTorch first, from the matching index:
#  - NVIDIA GPU: CUDA 12 build. faster-whisper's CTranslate2 needs the CUDA 12
#    cuBLAS/cuDNN libraries that this build ships; the default PyPI wheel is
#    built for CUDA 13 and breaks GPU transcription ("libcublas.so.12 not found").
#  - No NVIDIA GPU: CPU-only build (much smaller download).
if [ "$VRAM_MB" -gt 0 ]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cu126"
else
    TORCH_INDEX="https://download.pytorch.org/whl/cpu"
fi
info "Installing PyTorch from $TORCH_INDEX"
"$VENV_PY" -m pip install --upgrade torch --index-url "$TORCH_INDEX" \
    || err "Installing PyTorch failed (see output above)."
# The rest from PyPI. Default upgrade strategy (only-if-needed) keeps the torch build above.
"$VENV_PY" -m pip install --upgrade -r "$INSTALL_DIR/requirements.txt" \
    || err "Installing Python dependencies failed (see output above)."
echo ""
ok "Python dependencies ready"

# ── 5. Whisper model ─────────────────────────────────────────────────────────
# Fetch exactly the model the config selects, so the first start is offline.
echo ""
"$VENV_PY" - "$CONFIG_FILE" <<'PYEOF' || warn "Model download failed — it is retried when the service starts."
import sys
try:
    import tomllib
except ImportError:
    import tomli as tomllib
from faster_whisper.utils import _MODELS
from huggingface_hub import snapshot_download

with open(sys.argv[1], "rb") as f:
    rec = tomllib.load(f).get("recording", {})
model = rec.get("model", "medium")
if rec.get("engine", "faster") != "faster":
    print(f"  Engine {rec['engine']!r} selected — no Whisper model to download.")
else:
    print(f"  Whisper model {model!r} (downloaded once, then cached)...", flush=True)
    snapshot_download(_MODELS.get(model, model),
                      allow_patterns=["config.json", "preprocessor_config.json", "model.bin",
                                      "tokenizer.json", "vocabulary.*"])
PYEOF
ok "Model step done"

# ── 6. Install and start service ─────────────────────────────────────────────
# All settings come from config.toml — no CLI args in the service file.
# This means changes to config.toml take effect on service restart without
# needing to re-run the installer.
echo ""
info "Installing user service (systemctl --user)..."

READY=0
if ! systemctl --user show-environment &>/dev/null; then
    warn "No systemd user session available (no systemd, or installed via su/ssh without login)."
    warn "Start manually: $BIN_DIR/okawhisp-launcher.sh"
else
    mkdir -p "$SERVICE_DIR"
    fetch okawhisp.service "$SERVICE_DIR/okawhisp.service"

    # Versions before 1.1 used ydotoold for typing on Wayland. Remove the unit
    # only if it is the one this installer wrote.
    if grep -q "virtual uinput keyboard for Wayland typing" "$SERVICE_DIR/ydotoold.service" 2>/dev/null; then
        systemctl --user disable --now ydotoold.service 2>/dev/null || true
        rm -f "$SERVICE_DIR/ydotoold.service"
        ok "Removed the ydotoold service (no longer needed)"
    fi

    systemctl --user daemon-reload
    systemctl --user enable okawhisp.service

    # Timestamp BEFORE starting — journal polling will only look at entries after this
    START_TIME="$(date +'%Y-%m-%d %H:%M:%S')"

    if systemctl --user is-active --quiet okawhisp.service 2>/dev/null; then
        systemctl --user restart okawhisp.service
    else
        systemctl --user start okawhisp.service
    fi

    # Display: stream filtered journal output in background (visual only)
    # Detection: poll journal snapshots in foreground (avoids journalctl -f deadlock)
    echo ""
    info "Waiting for model to load..."
    echo ""

    ( journalctl --user -u okawhisp.service \
          --since "$START_TIME" -f -o cat 2>/dev/null | \
      grep --line-buffered -vE \
          "^(Stopping|Stopped|Started|Failed|okawhisp\.service:)|={5,}|OkaWhisp (finished|starting|- System)|Log file:|Progress may not|^[[:space:]]*[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}" | \
      while IFS= read -r line; do
          [ -n "$line" ] && printf "  %s\n" "$line"
      done ) &
    STREAM_PID=$!

    MAX_WAIT=600
    WAITED=0
    while [ "$WAITED" -lt "$MAX_WAIT" ]; do
        if ! systemctl --user is-active --quiet okawhisp.service 2>/dev/null; then
            break
        fi
        if grep -qiE "(Starting hotkey|🎹|Hotkey listener|Audio initialized|parec initialized|input stream)" \
                < <(journalctl --user -u okawhisp.service --since "$START_TIME" --no-pager -o cat 2>/dev/null); then
            READY=1
            break
        fi
        sleep 2
        WAITED=$((WAITED + 2))
    done

    kill "$STREAM_PID" 2>/dev/null || true
    wait "$STREAM_PID" 2>/dev/null || true   # exits 143 after kill; must not trip set -e
    echo ""

    # Read hotkey from config for display
    HOTKEY="RIGHT_CTRL"
    if [ -f "$CONFIG_FILE" ]; then
        CFG_KEY="$(grep -E '^\s*key\s*=' "$CONFIG_FILE" 2>/dev/null | head -1 | sed 's/.*=\s*"\?\([^"]*\)"\?.*/\1/' || true)"
        [ -n "$CFG_KEY" ] && HOTKEY="$CFG_KEY"
    fi

    if [ "$READY" -eq 1 ]; then
        if [ "$USE_PORTALS" -eq 1 ]; then
            ok "Service ready! Your desktop now asks for permission: confirm the shortcut and the remote control request."
            echo "    Prefer a single key such as right Ctrl? Run: bash install.sh --kernel-input"
        else
            ok "Service ready! Press ${HOTKEY} to record."
        fi
    elif ! systemctl --user is-active --quiet okawhisp.service 2>/dev/null; then
        warn "Service stopped. Check: journalctl --user -u okawhisp -f"
    else
        warn "Timeout. Check: journalctl --user -u okawhisp -f"
    fi
fi

# ── Done ──────────────────────────────────────────────────────────────────────
echo ""
case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) warn "$BIN_DIR is not in your PATH — log in again or call $BIN_DIR/okawhisp directly." ;;
esac
if [ "$READY" -eq 1 ] && ! systemctl --user is-active --quiet graphical-session.target; then
    warn "Your desktop does not start graphical-session.target (common with plain window managers)."
    warn "Autostart OkaWhisp from its startup file with: systemctl --user start okawhisp"
fi
echo "  Logs:    journalctl --user -u okawhisp -f"
echo "  Restart: systemctl --user restart okawhisp"
echo "  Config:  $CONFIG_FILE"
echo ""
if [ "$READY" -ne 1 ]; then
    err "okawhisp is installed, but the service is not running yet (see the messages above)."
fi
echo -e "${GREEN}  ✓ okawhisp installed and ready!${NC}"
echo ""
