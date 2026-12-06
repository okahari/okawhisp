#!/usr/bin/env bash
# okawhisp installer — Linux (systemd user service)
#
# Install / update:  curl -fsSL https://raw.githubusercontent.com/okahari/okawhisp/main/install.sh | bash
# Uninstall:         curl -fsSL https://raw.githubusercontent.com/okahari/okawhisp/main/install.sh | bash -s -- --uninstall
#
# Python dependencies go into a private virtual environment
# (~/.local/share/okawhisp/venv) — nothing is installed into the system or
# user-wide Python.
set -euo pipefail

REPO="${OKAWHISP_REPO:-https://raw.githubusercontent.com/okahari/okawhisp/main}"  # override for testing, e.g. file://$PWD
INSTALL_DIR="$HOME/.local/share/okawhisp"
CONFIG_DIR="$HOME/.config/okawhisp"
BIN_DIR="$HOME/.local/bin"
SCRIPT="$INSTALL_DIR/okawhisp.py"
VENV_DIR="$INSTALL_DIR/venv"
VENV_PY="$VENV_DIR/bin/python"
UDEV_RULE="/etc/udev/rules.d/70-okawhisp-input.rules"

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

# ── Uninstall ─────────────────────────────────────────────────────────────────
if [ "${1:-}" = "--uninstall" ]; then
    info "Uninstalling okawhisp..."
    if command -v systemctl &>/dev/null; then
        systemctl --user disable --now okawhisp.service 2>/dev/null || true
        rm -f "$HOME/.config/systemd/user/okawhisp.service"
        systemctl --user daemon-reload 2>/dev/null || true
    fi
    rm -rf "$INSTALL_DIR"
    rm -f "$BIN_DIR/okawhisp" "$BIN_DIR/okawhispctl" "$BIN_DIR/okawhisp-launcher.sh"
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
    echo "    ydotoold service (may be used by other tools): ~/.config/systemd/user/ydotoold.service"
    exit 0
fi

# ── Detect OS ─────────────────────────────────────────────────────────────────
[ "$(uname -s)" = "Linux" ] || err "Unsupported OS: $(uname -s). okawhisp supports Linux only."

# ── 1. System dependencies ───────────────────────────────────────────────────
info "Checking system dependencies..."

MISSING=()
for cmd in xdotool pactl parec python3; do
    command -v "$cmd" &>/dev/null || MISSING+=("$cmd")
done

# Wayland typing needs these too (ydotool/ydotoold for the hotkey+paste
# keystroke, wl-copy/wl-paste for the clipboard step — xdotool/XTEST never
# reaches native Wayland clients like gnome-terminal). Installed
# unconditionally so switching session types later just works.
WAYLAND_MISSING=()
for cmd in ydotool ydotoold wl-copy wl-paste; do
    command -v "$cmd" &>/dev/null || WAYLAND_MISSING+=("$cmd")
done

if [ ${#MISSING[@]} -gt 0 ] || [ ${#WAYLAND_MISSING[@]} -gt 0 ]; then
    info "Installing missing packages: ${MISSING[*]} ${WAYLAND_MISSING[*]}"
    if command -v apt-get &>/dev/null; then
        sudo apt-get install -y xdotool pulseaudio-utils python3 python3-venv ydotool ydotoold wl-clipboard 2>/dev/null \
            || warn "Auto-install failed. Run: sudo apt install xdotool pulseaudio-utils python3-venv ydotool ydotoold wl-clipboard"
    elif command -v dnf &>/dev/null; then
        sudo dnf install -y xdotool pulseaudio-utils python3 ydotool wl-clipboard 2>/dev/null \
            || warn "Auto-install failed. Run: sudo dnf install xdotool pulseaudio-utils ydotool wl-clipboard"
    elif command -v pacman &>/dev/null; then
        sudo pacman -S --noconfirm xdotool libpulse python ydotool wl-clipboard 2>/dev/null \
            || warn "Auto-install failed. Run: sudo pacman -S xdotool libpulse python ydotool wl-clipboard"
    elif command -v zypper &>/dev/null; then
        sudo zypper install -y xdotool pulseaudio-utils python3 ydotool wl-clipboard 2>/dev/null \
            || warn "Auto-install failed."
    else
        warn "Unknown package manager. Install manually: ${MISSING[*]} ${WAYLAND_MISSING[*]}"
    fi
fi

# Wayland hotkey detection reads /dev/input directly (pynput/X11 can't see
# keys under a native Wayland compositor). That needs read access to the
# keyboard device — granted via a uaccess udev tag, which applies
# immediately to the logged-in seat user. Deliberately NOT done via group
# membership: group changes only take effect after a fresh login/reboot,
# and this installer must not require that.
if [ ! -f "$UDEV_RULE" ]; then
    info "Granting keyboard device access for Wayland hotkey detection..."
    if echo 'SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_KEYBOARD}=="1", TAG+="uaccess"' \
            | sudo tee "$UDEV_RULE" >/dev/null \
        && sudo udevadm control --reload-rules \
        && sudo udevadm trigger --subsystem-match=input; then
        ok "Keyboard access granted (no logout needed)"
    else
        warn "Could not install udev rule — Wayland hotkey detection may fall back to pynput (X11-only)"
    fi
fi

ok "System dependencies OK"

# ── 2. Python + virtual environment ──────────────────────────────────────────
info "Checking Python..."
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
    || err "Python 3.10+ required (found $(python3 --version 2>&1))."
if [ ! -x "$VENV_PY" ]; then
    mkdir -p "$INSTALL_DIR"
    if ! python3 -m venv "$VENV_DIR" 2>/dev/null; then
        # Debian/Ubuntu ship the venv module separately.
        rm -rf "$VENV_DIR"
        if command -v apt-get &>/dev/null; then
            info "Installing python3-venv..."
            sudo apt-get install -y python3-venv >/dev/null 2>&1 || true
        fi
        python3 -m venv "$VENV_DIR" \
            || err "Could not create virtual environment. Install python3-venv for your distribution."
    fi
fi
"$VENV_PY" -m pip install --quiet --upgrade pip
ok "Virtual environment ready ($VENV_DIR)"

# ── 3. Download script + assets ──────────────────────────────────────────────
info "Installing okawhisp script..."
mkdir -p "$INSTALL_DIR" "$BIN_DIR" "$INSTALL_DIR/sounds"
# -f: fail on HTTP errors instead of saving an error page as the script
curl -fsSL "$REPO/okawhisp.py"          -o "$SCRIPT"
curl -fsSL "$REPO/okawhispctl.py"       -o "$INSTALL_DIR/okawhispctl.py"
curl -fsSL "$REPO/okawhisp_tray.py"     -o "$INSTALL_DIR/okawhisp_tray.py"
curl -fsSL "$REPO/requirements.txt"     -o "$INSTALL_DIR/requirements.txt"
chmod +x "$SCRIPT" "$INSTALL_DIR/okawhispctl.py"
curl -fsSL "$REPO/sounds/start.mp3"     -o "$INSTALL_DIR/sounds/start.mp3"
curl -fsSL "$REPO/sounds/stop.mp3"      -o "$INSTALL_DIR/sounds/stop.mp3"
curl -fsSL "$REPO/okawhisp-launcher.sh" -o "$BIN_DIR/okawhisp-launcher.sh"
chmod +x "$BIN_DIR/okawhisp-launcher.sh"
ln -sf "$INSTALL_DIR/okawhispctl.py" "$BIN_DIR/okawhisp"
ok "Script installed to $INSTALL_DIR"

# ── 3b. Default config (only if none exists) ─────────────────────────────────
if [ ! -f "$CONFIG_DIR/config.toml" ]; then
    info "Creating default config..."
    mkdir -p "$CONFIG_DIR"
    curl -fsSL "$REPO/config.example.toml" -o "$CONFIG_DIR/config.toml"
    ok "Config created at $CONFIG_DIR/config.toml"
else
    ok "Config exists at $CONFIG_DIR/config.toml (preserved)"
fi

# ── 4. Python dependencies ───────────────────────────────────────────────────
echo ""
info "Installing Python dependencies into the venv (first run downloads ~2-5 GB, mostly PyTorch)..."
echo ""
# PyTorch first, from the matching index:
#  - NVIDIA GPU: CUDA 12 build. faster-whisper's CTranslate2 needs the CUDA 12
#    cuBLAS/cuDNN libraries that this build ships; the default PyPI wheel is
#    built for CUDA 13 and breaks GPU transcription ("libcublas.so.12 not found").
#  - No NVIDIA GPU: CPU-only build (much smaller download).
if command -v nvidia-smi &>/dev/null && nvidia-smi -L &>/dev/null; then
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

# ── 5. Model selection (GPU-aware) ───────────────────────────────────────────
echo ""
info "Detecting GPU capabilities..."

VRAM_GB=0
if command -v nvidia-smi &>/dev/null; then
    VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
    if [ -n "$VRAM_MB" ] && [ "$VRAM_MB" -gt 0 ] 2>/dev/null; then
        VRAM_GB=$((VRAM_MB / 1024))
        echo "  GPU detected: ${VRAM_GB} GB VRAM"
    fi
fi

if   [ "$VRAM_GB" -ge 8 ]; then WHISPER_MODEL="large-v3"; REASON="8+ GB VRAM"
elif [ "$VRAM_GB" -ge 6 ]; then WHISPER_MODEL="medium";   REASON="6-8 GB VRAM"
elif [ "$VRAM_GB" -ge 4 ]; then WHISPER_MODEL="small";    REASON="4-6 GB VRAM"
elif [ "$VRAM_GB" -ge 2 ]; then WHISPER_MODEL="base";     REASON="2-4 GB VRAM"
else                             WHISPER_MODEL="tiny";     REASON="CPU / low VRAM"
fi

info "Model: ${WHISPER_MODEL} (${REASON})"

case "$WHISPER_MODEL" in
    tiny)     HF_REPO="Systran/faster-whisper-tiny" ;;
    base)     HF_REPO="Systran/faster-whisper-base" ;;
    small)    HF_REPO="Systran/faster-whisper-small" ;;
    medium)   HF_REPO="Systran/faster-whisper-medium" ;;
    large-v3) HF_REPO="Systran/faster-whisper-large-v3" ;;
    *)        HF_REPO="Systran/faster-whisper-${WHISPER_MODEL}" ;;
esac

# ── 6. Pre-download Whisper model ────────────────────────────────────────────
echo ""
info "Downloading Whisper model '${WHISPER_MODEL}' (once — cached for future starts)..."
echo ""

"$VENV_PY" - <<PYEOF
import sys, os
from pathlib import Path

# ── Fast parallel download (huggingface_hub >= 1.0 uses the Xet backend) ─────
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)

# ── Force tqdm to stdout, always enabled (patch BEFORE importing huggingface_hub)
import tqdm as _tqdm
import tqdm.auto as _tqdm_auto

class _Tqdm(_tqdm.tqdm):
    def __init__(self, *args, **kwargs):
        kwargs["disable"] = False
        kwargs["file"]    = sys.stdout
        super().__init__(*args, **kwargs)

_tqdm.tqdm      = _Tqdm
_tqdm_auto.tqdm = _Tqdm

# ── Now import huggingface_hub (will use our patched tqdm) ───────────────────
from huggingface_hub import repo_info, hf_hub_download, try_to_load_from_cache

GREEN  = "\033[0;32m"
YELLOW = "\033[1;33m"
NC     = "\033[0m"

def fmt_size(n):
    if not n: return "?"
    if n >= 1 << 30: return f"{n / (1<<30):.1f} GB"
    if n >= 1 << 20: return f"{n / (1<<20):.0f} MB"
    if n >= 1 << 10: return f"{n / (1<<10):.0f} KB"
    return f"{n} B"

try:
    repo_id = "${HF_REPO}"
    sys.stdout.write("  Fetching file list from HuggingFace...\n")
    sys.stdout.flush()

    meta  = repo_info(repo_id, files_metadata=True)
    files = sorted(
        [(s.rfilename, getattr(s, "size", None) or 0) for s in meta.siblings],
        key=lambda x: x[1], reverse=True
    )

    to_dl    = []
    n_cached = 0
    for fname, size in files:
        cached = try_to_load_from_cache(repo_id, fname)
        if cached and Path(cached).exists():
            n_cached += 1
        else:
            to_dl.append((fname, size))

    total_size = sum(s for _, s in files)

    if not to_dl:
        sys.stdout.write(
            f"  {GREEN}All {len(files)} files already cached{NC}"
            f" ({fmt_size(total_size)} total)\n\n"
        )
        sys.stdout.flush()
    else:
        dl_size  = sum(s for _, s in to_dl)
        cached_s = f", {n_cached} already cached" if n_cached else ""
        sys.stdout.write(
            f"  {len(to_dl)} file(s) to download"
            f" ({fmt_size(dl_size)}{cached_s})\n\n"
        )
        sys.stdout.flush()

        for i, (fname, size) in enumerate(to_dl, 1):
            sys.stdout.write(f"  [{i}/{len(to_dl)}] {fname}  ({fmt_size(size)})\n")
            sys.stdout.flush()
            hf_hub_download(repo_id=repo_id, filename=fname)
            sys.stdout.write(f"  [{i}/{len(to_dl)}] {GREEN}done{NC}  {fname}\n\n")
            sys.stdout.flush()

except Exception as exc:
    sys.stdout.write(f"\n  {YELLOW}Warning:{NC} {exc}\n")
    sys.stdout.write("  Model will be downloaded when the service first starts.\n\n")
    sys.stdout.flush()
PYEOF

ok "Model ready"

# ── 7. Install and start service ─────────────────────────────────────────────
# All settings come from config.toml — no CLI args in the service file.
# This means changes to config.toml take effect on service restart without
# needing to re-run the installer.
echo ""
info "Installing user service (systemctl --user)..."

if ! command -v systemctl &>/dev/null; then
    warn "systemd not found."
    warn "Start manually: $BIN_DIR/okawhisp-launcher.sh"
else
    SERVICE_DIR="$HOME/.config/systemd/user"
    SERVICE_FILE="$SERVICE_DIR/okawhisp.service"
    YDOTOOLD_SERVICE_FILE="$SERVICE_DIR/ydotoold.service"
    mkdir -p "$SERVICE_DIR"

    # ydotoold — virtual uinput keyboard daemon, needed for Wayland typing
    # (clipboard+paste) and the PTT Enter keystroke. Harmless on X11: it
    # just sits idle since xdotool is used there instead.
    cat > "$YDOTOOLD_SERVICE_FILE" <<EOF
[Unit]
Description=ydotool daemon (virtual uinput keyboard for Wayland typing)
After=graphical-session.target

[Service]
Type=simple
ExecStart=/usr/bin/ydotoold
Restart=on-failure
RestartSec=2s

[Install]
WantedBy=graphical-session.target
EOF

    cat > "$SERVICE_FILE" <<EOF
[Unit]
Description=OkaWhisp — System-Level Voice Input
After=graphical-session.target pipewire.service ydotoold.service
Wants=ydotoold.service
StartLimitBurst=3
StartLimitIntervalSec=60s

[Service]
Type=simple
ExecStart=%h/.local/bin/okawhisp-launcher.sh
Environment="CUDA_VISIBLE_DEVICES=0"
Restart=always
RestartSec=5s
MemoryMax=7G
MemoryHigh=6G
StandardOutput=journal
StandardError=journal
SyslogIdentifier=okawhisp

[Install]
WantedBy=graphical-session.target
EOF

    systemctl --user daemon-reload
    systemctl --user enable --now ydotoold.service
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
    READY=0
    while [ "$WAITED" -lt "$MAX_WAIT" ]; do
        if ! systemctl --user is-active --quiet okawhisp.service 2>/dev/null; then
            break
        fi
        if journalctl --user -u okawhisp.service \
                --since "$START_TIME" --no-pager -o cat 2>/dev/null | \
           grep -qiE "(Starting hotkey|🎹|Hotkey listener|Audio initialized|parec initialized|input stream)"; then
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
    HOTKEY="PAUSE"
    if [ -f "$CONFIG_DIR/config.toml" ]; then
        CFG_KEY="$(grep -E '^\s*key\s*=' "$CONFIG_DIR/config.toml" 2>/dev/null | head -1 | sed 's/.*=\s*"\?\([^"]*\)"\?.*/\1/' || true)"
        [ -n "$CFG_KEY" ] && HOTKEY="$CFG_KEY"
    fi

    if [ "$READY" -eq 1 ]; then
        ok "Service ready! Press ${HOTKEY} to record."
    elif ! systemctl --user is-active --quiet okawhisp.service 2>/dev/null; then
        warn "Service stopped. Check: journalctl --user -u okawhisp -f"
    else
        warn "Timeout. Check: journalctl --user -u okawhisp -f"
    fi
fi

# ── Done ──────────────────────────────────────────────────────────────────────
echo ""
echo -e "${GREEN}  ✓ okawhisp installed and ready!${NC}"
echo ""
if command -v systemctl &>/dev/null; then
    echo "  Logs:    journalctl --user -u okawhisp -f"
    echo "  Status:  systemctl --user status okawhisp"
    echo "  Restart: systemctl --user restart okawhisp"
fi
echo "  Config:  $CONFIG_DIR/config.toml"
echo ""
