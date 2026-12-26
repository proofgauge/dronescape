# dronescape

**Seamless loopable ambient drones, historical atmosphere beds, and documentary room tones — pure deterministic NumPy DSP (CPU-only).**

![dronescape animated spectral evolution demo](docs/demo.gif)

`dronescape` is a standalone Python CLI, library, and local dark-mode Web UI (`dronescape studio`) built for historical documentaries, video essays, podcasts, and museum-grade soundscapes. Every atmosphere is synthesized in pure NumPy using **circular FFT DSP** and **loop-quantized integer-cycle oscillators**, guaranteeing mathematically seamless zero-click loop boundaries with deterministic seeds.

---

## Acoustic Proof Sheet (All 6 Atmospheres)

![dronescape 6-panel acoustic proof sheet](docs/proof-sheet.png)

Each panel above verifies log-frequency spectral evolution (30 Hz – 10 kHz), stereo waveform envelope (L/R), M/S stereo phase goniometer, loudness calibration, and loop-boundary continuity (`LOOP Δ`).

---

## Curated Atmosphere Presets

| Preset | Default Key | Character & Sound Design |
| --- | :---: | --- |
| `cathedral-stone` | `D2` | Shimmering just-intonation modal fifths & octaves, diffuse stone-nave air, 4.2s circular cathedral reverb |
| `desert-wind` | `E2` | Deep dune rumble, multi-band stereo-sweeping canyon wind whistles, drifting fine sand texture |
| `candlelit-library` | `C2` | Warm wood-paneled historical room tone, gentle ember rumble, circularly wrapped distant hearth crackles |
| `ocean-swell` | `G1` | Deep coastal undertow, stereo-offset surging pink-noise surf body, trailing foaming crests |
| `tense-sub` | `C1` | Mono-locked documentary sub-bass tension pulse, warm saturation, ominous minor-2nd & tritone halo |
| `ancient-ruins` | `A1` | Phrygian stone-corridor modal resonances, sparse crystalline harmonic overtone swells, 4.8s vault reverb |

---

## Installation

```bash
pip install git+https://github.com/proofgauge/dronescape.git
```

For local development & tests:

```bash
git clone https://github.com/proofgauge/dronescape.git
cd dronescape
pip install -e ".[dev]"
ruff check src tests
pytest
```

> **Note:** 48 kHz stereo WAV export (16-bit and 24-bit) works out of the box with zero external binaries. MP3, OGG, and FLAC exports use `ffmpeg` if available on `PATH`.

---

## CLI Usage

```bash
# List all presets and defaults
dronescape presets

# Render a 12-second seamless 48 kHz stereo WAV loop
dronescape render cathedral-stone -o cathedral.wav --duration 12 --key D2 --seed 42

# Customize darkness/warmth, stereo width, 24-bit WAV, or FFmpeg MP3/OGG/FLAC
dronescape render desert-wind -o desert.mp3 --duration 16 --darkness 0.55 --width 1.35 --seed 7
dronescape render tense-sub -o tension.flac --duration 10 --key C1 --darkness 0.72
dronescape render ancient-ruins -o ruins.ogg --duration 15 --key A1 --seed 108

# Quantitatively verify seamless loop boundaries across all presets
dronescape verify all --duration 8 --seed 42

# Launch the local dark-mode Web UI (in-browser <audio loop>, sliders, live spectrogram, WAV download)
dronescape studio --port 8765

# Regenerate visual assets
dronescape proof-sheet -o docs/proof-sheet.png
dronescape demo-gif -o docs/demo.gif
```

---

## Python API

```python
from dronescape import DroneConfig, generate_drone, render_to_file

cfg = DroneConfig(
    preset="cathedral-stone",
    duration=12.0,
    key="D2",
    darkness=0.42,
    width=1.15,
    seed=42,
    sample_rate=48000,
)

# In-memory NumPy array (shape: [N, 2], float64 in [-1.0, 1.0]) + telemetry
result = generate_drone(cfg)
print(result.rms_dbfs, result.peak_dbfs, result.continuity.is_seamless)

# Or render directly to WAV / MP3 / OGG / FLAC
result, out_path = render_to_file(cfg, "cathedral.wav", bit_depth=24)
```

---

## How Seamless Looping Works

Standard audio generators produce clicks or reverb tail cutoffs at the loop point (`t = T -> 0`). `dronescape` prevents boundary discontinuities by construction:

1. **FFT-Domain Periodic Noise**: Colored and band-limited noise layers are synthesized directly in the frequency domain (`rfft` / `irfft`) on exact length `N`, making them mathematically periodic across `x[N-1] -> x[0]`.
2. **Loop-Quantized Oscillators & LFOs**: Every harmonic partial and modulation LFO is snapped to an exact integer cycle count over `duration`, preserving both amplitude and slope across the seam.
3. **Circular FFT Convolution Reverb**: Stereo impulse responses are convolved modulo `N`, so reverb tails at the end of the loop wrap naturally into the beginning with no silence gap.
4. **Modulo Transient Wrapping**: Sparse micro-events (hearth crackles, ancient overtone blooms) are accumulated with `(start + arange(L)) % N` so events straddling the boundary wrap smoothly.
5. **Bass Mono-Compatibility & Soft Limiting**: Mid/Side width processing applies a steep high-pass on the Side channel below 90 Hz so sub-bass stays phase-coherent, followed by loudness calibration and true-peak safe soft limiting.

---

## License

MIT License — Copyright (c) 2026 proofgauge.

## Replacing an existing export

For PCM WAV and transcoded audio, choose a regular file in a writable directory with enough room for a new copy. The exporter prepares the replacement beside the destination. It only replaces the previous file after a successful write and a nonempty result. Symlinks and directory destinations are rejected for these file outputs. A nonempty file can still contain invalid media.

Uncompressed PCM is written through the same publication step as compressed formats. The existing file remains readable during conversion.

Covered entry points include `write_wav`, `export_audio`. Run `python -m pytest -q tests/test_output_commit.py` to exercise interrupted and successful writes.

## Long WAV exports

Use `write_wav` to convert stereo samples in blocks of 16,384 frames. The source
array stays in memory, but file output needs no second full-length PCM buffer.
`encode_wav_bytes` returns the entire WAV in memory for callers that need bytes.
Both use signed little-endian PCM and clip finite levels to the range −1 to 1.
The writer rejects non-finite samples, invalid sample rates and recordings too
large for classic RIFF. Split those recordings before encoding. A failed write
leaves the existing file intact.

### Check keyboard access and preview sizing

The check verifies form labels and confirms that the preview and controls fit at eight window widths, including 320 px.

Start Studio on the loopback interface. With Node.js, Playwright and its Chromium
browser installed for testing, run this command in another terminal from the
repository root, substituting the local URL printed by Studio.

```sh
node tests/check-studio.cjs http://127.0.0.1:8000/
```

Set `STUDIO_BROWSER` to `firefox` or `webkit` to run the same test with the
corresponding installed Playwright browser.
