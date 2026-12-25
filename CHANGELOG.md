# Changelog

## 1.2.0

### Added
- Wayland: OkaWhisp can use the **desktop portals** (GlobalShortcuts and RemoteDesktop) for the shortcut and for typing. New installations use them where the desktop offers both (e.g. GNOME 48+); no system rule is needed then. The desktop asks for permission once and suggests Ctrl+Alt+Space.
- `[wayland] method` and `portal_shortcut` in the config; `install.sh --kernel-input` for a single-key hotkey.

### Changed
- Existing installations and desktops without these portals (e.g. COSMIC, GNOME before 48) keep using `/dev/input` and `/dev/uinput`.
- On Wayland `xdotool` and `xclip` are no longer required.

### Deprecated
- **X11** still works, but will be removed in 2.0.

## 1.1.0

### Changed
- **Watch mode is off by default** and stays off after dictating. Enable it with `enabled = true` in `[watch]` or `okawhisp watch start`. **Existing users who rely on voice commands must add this setting.**
- The default hotkey for new installations is **right Ctrl**; many laptops have no Pause key. Existing configs are kept. Key combinations such as right Ctrl+C do not start a recording.
- The microphone closes right after each recording.
- Wayland: typing uses a built-in virtual keyboard instead of `ydotool`/`ydotoold`.
- The installer writes a config that fits the hardware (model, precision) and the system language.

### Fixed
- Recordings could contain audio from before the key press.
- Speech detection (silero-vad) silently fell back to a simple volume threshold with new PyTorch versions.
- Push-to-talk cut off the first half second.
- Voice commands could not find `okawhispctl`.
- The microphone stayed open after `okawhisp watch duration` expired.
- The bundled start/stop sounds needed `ffmpeg`.
- GNOME: one left click opens the tray menu.
- Installer: failed on Ubuntu 26.04 and Debian 13 (no `ydotoold` package); missing `python3-dev`/`gcc` broke the `evdev` build; package errors were hidden; it downloaded a different model than the config used; it reported success even if the service did not run.
- Installer: `bash install.sh` in a checkout installs that checkout; a conda/pyenv Python is no longer picked up; a virtual environment broken by a distribution upgrade is recreated.

### Added
- `compute_type` in `[recording]`, e.g. `int8_float16` for GPUs with little memory.
- The installer reports NVIDIA GPUs whose driver is not working (e.g. blocked by Secure Boot).
- German example phrases for voice commands.
- CI tests the system dependencies on Ubuntu, Debian, Fedora, Arch and openSUSE.
