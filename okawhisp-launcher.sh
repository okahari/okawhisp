#!/usr/bin/env bash
set -euo pipefail

INSTALL_DIR="${OKAWHISP_INSTALL_DIR:-$HOME/.local/share/okawhisp}"

# Prefer the private venv created by install.sh; fall back to system python3
# (e.g. for development checkouts).
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "${INSTALL_DIR}/venv/bin/python" ]]; then
    PYTHON_BIN="${INSTALL_DIR}/venv/bin/python"
  else
    PYTHON_BIN="$(command -v python3 || true)"
  fi
fi
if [[ -z "${PYTHON_BIN}" ]]; then
  echo "okawhisp-launcher: python3 not found" >&2
  exit 1
fi
SCRIPT_PATH="${INSTALL_DIR}/okawhisp.py"

# After a distribution upgrade the venv points to a new Python version without our packages.
if ! "${PYTHON_BIN}" -c 'import sys, importlib.util as u; sys.exit(u.find_spec("numpy") is None)'; then
  echo "okawhisp-launcher: Python packages missing for $("${PYTHON_BIN}" --version 2>&1) — run the installer again" >&2
  notify-send -u critical "❌ OkaWhisp needs a reinstall" \
    "The system's Python version has changed. Please run the installer again." 2>/dev/null || true
  exit 78
fi
USER_ID="$(id -u)"
USER_NAME="${USER:-$(id -un)}"

session_id="${XDG_SESSION_ID:-}"
if [[ -z "${session_id}" ]]; then
  session_id="$(loginctl list-sessions --no-legend 2>/dev/null | awk -v user="${USER_NAME}" '$3==user {print $1; exit}')"
fi

display_name=""
if [[ -n "${session_id}" ]]; then
  display_name="$(loginctl show-session "${session_id}" -p Display --value 2>/dev/null | tr -d '\n')"
fi
if [[ -z "${display_name}" ]]; then
  if compgen -G "/tmp/.X11-unix/X*" >/dev/null 2>&1; then
    latest_socket="$(ls -1 /tmp/.X11-unix/X* 2>/dev/null | sort | tail -n1)"
    if [[ -n "${latest_socket}" ]]; then
      display_name=":${latest_socket##*/X}"
    fi
  fi
fi
if [[ -z "${display_name}" ]]; then
  display_name=":0"
fi

remote_flag=""
if [[ -n "${session_id}" ]]; then
  remote_flag="$(loginctl show-session "${session_id}" -p Remote --value 2>/dev/null | tr -d '\n')"
fi

if [[ -n "${XAUTHORITY:-}" ]]; then
  xauthority_path="${XAUTHORITY}"
else
  if [[ "${remote_flag}" == "yes" ]]; then
    xauthority_path="/run/user/${USER_ID}/gdm/Xauthority"
  elif [[ -f "${HOME}/.Xauthority" ]]; then
    xauthority_path="${HOME}/.Xauthority"
  else
    xauthority_path="/run/user/${USER_ID}/gdm/Xauthority"
  fi
fi

# Some compositors do not import these into the systemd user environment;
# OkaWhisp needs them to choose between the X11 and the Wayland method.
if [[ -z "${XDG_SESSION_TYPE:-}" && -n "${session_id}" ]]; then
  XDG_SESSION_TYPE="$(loginctl show-session "${session_id}" -p Type --value 2>/dev/null | tr -d '\n')"
fi
export XDG_SESSION_TYPE="${XDG_SESSION_TYPE:-}"
if [[ "${XDG_SESSION_TYPE}" == "wayland" && -z "${WAYLAND_DISPLAY:-}" ]]; then
  for wl_socket in "/run/user/${USER_ID}"/wayland-*; do
    if [[ -S "${wl_socket}" ]]; then
      export WAYLAND_DISPLAY="${wl_socket##*/}"
      break
    fi
  done
fi

export DISPLAY="${display_name}"
export XAUTHORITY="${xauthority_path}"
export XDG_RUNTIME_DIR="/run/user/${USER_ID}"
export PYTHONUNBUFFERED=1

echo "okawhisp-launcher: session=${session_id:-unknown} display=${display_name} xauth=${xauthority_path} remote=${remote_flag:-unknown}" >&2

exec "${PYTHON_BIN}" "${SCRIPT_PATH}"
