# Sound Files

Optional sound files for recording start/stop feedback.
Played via `paplay` (PulseAudio/PipeWire) for correct audio routing.

- **start.mp3**: Recording start sound
- **stop.mp3**: Recording stop sound

The installer copies them to `~/.local/share/okawhisp/sounds/`. On first use they are converted to WAV via ffmpeg (paplay plays WAV directly). Custom sounds can be set in `config.toml` under `[sounds]`.

If no custom sound files are found, the script generates synthetic sounds (switch click for start, soft buzzer for stop).
