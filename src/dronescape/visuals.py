"""Studio-grade acoustic visualizations: spectral evolution, waveform, goniometer, proof sheet, and demo GIF."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dronescape.engine import DroneConfig, DroneResult, generate_drone
from dronescape.presets import list_presets

_SANS_BOLD_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
)
_SANS_REG_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
)
_MONO_BOLD_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
)
_MONO_REG_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
)


def _load_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _blend_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    u = float(np.clip(t, 0.0, 1.0))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * u)),
        int(round(c1[1] + (c2[1] - c1[1]) * u)),
        int(round(c1[2] + (c2[2] - c1[2]) * u)),
    )


def compute_log_spectrogram(
    audio: np.ndarray,
    sample_rate: int,
    n_fft: int = 2048,
    n_time_bins: int = 260,
    n_freq_bins: int = 128,
    f_min: float = 30.0,
    f_max: float = 10000.0,
    db_floor: float = -78.0,
) -> np.ndarray:
    """Compute a normalized [0, 1] log-frequency STFT spectrogram (shape: n_freq_bins x n_time_bins).

    Row 0 corresponds to f_max (top of plot) and row -1 corresponds to f_min (bottom).
    """
    mono = 0.5 * (audio[:, 0] + audio[:, 1])
    n = mono.shape[0]
    window = np.hanning(n_fft)
    win_norm = float(np.sum(window)) * 0.5

    centers = np.linspace(0, n - 1, n_time_bins, endpoint=False).astype(np.int64)
    offsets = np.arange(n_fft, dtype=np.int64) - (n_fft // 2)
    # Circular indexing matches the seamless loop semantics
    idx = (centers[:, None] + offsets[None, :]) % n
    frames = mono[idx] * window[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1)) / max(win_norm, 1e-9)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

    # Interpolate linearly onto logarithmic frequency grid
    log_freqs = np.geomspace(f_min, min(f_max, sample_rate * 0.48), n_freq_bins)
    grid = np.empty((n_time_bins, n_freq_bins), dtype=np.float64)
    for t_i in range(n_time_bins):
        grid[t_i] = np.interp(log_freqs, freqs, spec[t_i])

    db = 20.0 * np.log10(np.maximum(grid, 1e-7))
    # Auto-reference top to 99.5th percentile for crisp studio contrast
    db_top = max(float(np.percentile(db, 99.5)), db_floor + 24.0)
    norm = np.clip((db - db_floor) / max(db_top - db_floor, 1e-6), 0.0, 1.0)
    # Flip vertically so low frequencies sit at the bottom
    return norm.T[::-1, :]


def _build_colormap(accent_hex: str, secondary_hex: str) -> np.ndarray:
    """Build a 256x3 studio heatmap LUT anchored on obsidian -> secondary -> accent -> warm white."""
    c0 = (9, 12, 19)
    c1 = _blend_rgb((16, 22, 36), _hex_to_rgb(secondary_hex), 0.35)
    c2 = _hex_to_rgb(secondary_hex)
    c3 = _hex_to_rgb(accent_hex)
    c4 = _blend_rgb(c3, (252, 250, 245), 0.78)

    stops = [(0.0, c0), (0.24, c1), (0.54, c2), (0.82, c3), (1.0, c4)]
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        u = i / 255.0
        for (s0, col0), (s1, col1) in zip(stops[:-1], stops[1:], strict=True):
            if s0 <= u <= s1:
                local_t = (u - s0) / max(s1 - s0, 1e-6)
                lut[i] = _blend_rgb(col0, col1, local_t)
                break
    return lut


def _render_spectrogram_image(
    spec_norm: np.ndarray,
    width: int,
    height: int,
    accent_hex: str,
    secondary_hex: str,
) -> Image.Image:
    lut = _build_colormap(accent_hex, secondary_hex)
    indices = np.clip(np.round(spec_norm * 255.0), 0, 255).astype(np.uint8)
    rgb = lut[indices]
    img = Image.fromarray(rgb, mode="RGB")
    return img.resize((width, height), resample=Image.Resampling.BICUBIC)


def _draw_waveform_envelope(
    draw: ImageDraw.ImageDraw,
    audio: np.ndarray,
    box: tuple[int, int, int, int],
    accent_hex: str,
    secondary_hex: str,
    font_mono: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    playhead_frac: float | None = None,
) -> None:
    x0, y0, x1, y1 = box
    w = x1 - x0
    h = y1 - y0
    mid_y = y0 + h // 2

    draw.rounded_rectangle(box, radius=8, fill=(11, 15, 24), outline=(34, 43, 62), width=1)
    draw.line([(x0 + 2, mid_y), (x1 - 2, mid_y)], fill=(45, 56, 78), width=1)

    n = audio.shape[0]
    n_cols = max(16, w - 8)
    edges = np.linspace(0, n, n_cols + 1).astype(np.int64)

    acc_rgb = _hex_to_rgb(accent_hex)
    sec_rgb = _hex_to_rgb(secondary_hex)
    acc_dim = _blend_rgb((11, 15, 24), acc_rgb, 0.42)
    sec_dim = _blend_rgb((11, 15, 24), sec_rgb, 0.42)

    half_h = (h * 0.44)
    global_peak = max(float(np.max(np.abs(audio))), 1e-4)

    for col in range(n_cols):
        s0, s1 = int(edges[col]), max(int(edges[col + 1]), int(edges[col]) + 1)
        seg_l = audio[s0:s1, 0]
        seg_r = audio[s0:s1, 1]
        pk_l = float(np.max(np.abs(seg_l))) / global_peak
        rms_l = float(np.sqrt(np.mean(seg_l * seg_l))) / global_peak
        pk_r = float(np.max(np.abs(seg_r))) / global_peak
        rms_r = float(np.sqrt(np.mean(seg_r * seg_r))) / global_peak

        px = x0 + 4 + col
        # Left channel extends upward from midline
        yl_pk = int(mid_y - pk_l * half_h)
        yl_rms = int(mid_y - rms_l * half_h)
        draw.line([(px, mid_y), (px, yl_pk)], fill=acc_dim, width=1)
        draw.line([(px, mid_y), (px, yl_rms)], fill=acc_rgb, width=1)

        # Right channel extends downward from midline
        yr_pk = int(mid_y + pk_r * half_h)
        yr_rms = int(mid_y + rms_r * half_h)
        draw.line([(px, mid_y), (px, yr_pk)], fill=sec_dim, width=1)
        draw.line([(px, mid_y), (px, yr_rms)], fill=sec_rgb, width=1)

    if playhead_frac is not None:
        ph_x = x0 + 4 + int(np.clip(playhead_frac, 0.0, 1.0) * (n_cols - 1))
        draw.line([(ph_x, y0 + 3), (ph_x, y1 - 3)], fill=(250, 250, 255), width=2)

    draw.text((x0 + 8, y0 + 5), "L", fill=acc_rgb, font=font_mono)
    draw.text((x0 + 8, y1 - 18), "R", fill=sec_rgb, font=font_mono)
    draw.text((x1 - 78, y0 + 5), "STEREO ENV", fill=(125, 138, 165), font=font_mono)


def _draw_goniometer(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    audio: np.ndarray,
    box: tuple[int, int, int, int],
    accent_hex: str,
    secondary_hex: str,
    font_mono: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    sample_window: tuple[int, int] | None = None,
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=8, fill=(11, 15, 24), outline=(34, 43, 62), width=1)

    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    radius = max(16, min(x1 - x0, y1 - y0) // 2 - 12)

    # Reticle circles & axes
    draw.ellipse(
        [(cx - radius, cy - radius), (cx + radius, cy + radius)],
        outline=(38, 48, 68),
        width=1,
    )
    r_inner = int(radius * 0.52)
    draw.ellipse(
        [(cx - r_inner, cy - r_inner), (cx + r_inner, cy + r_inner)],
        outline=(28, 36, 52),
        width=1,
    )
    draw.line([(cx, cy - radius), (cx, cy + radius)], fill=(38, 48, 68), width=1)
    draw.line([(cx - radius, cy), (cx + radius, cy)], fill=(38, 48, 68), width=1)

    # Subsample audio for clean Lissajous scatter
    seg = audio[sample_window[0] : sample_window[1]] if sample_window else audio
    n = seg.shape[0]
    step = max(1, n // 3200)
    sub = seg[::step]
    scale = max(float(np.percentile(np.abs(sub), 99.2)), 1e-4)
    left = sub[:, 0] / scale
    right = sub[:, 1] / scale

    # M/S rotation: X = (R - L) / sqrt(2), Y = (L + R) / sqrt(2)
    side = (right - left) * 0.7071
    mid = (left + right) * 0.7071

    px = np.clip(np.round(cx + side * radius * 0.85).astype(np.int64), x0 + 2, x1 - 3)
    py = np.clip(np.round(cy - mid * radius * 0.85).astype(np.int64), y0 + 2, y1 - 3)

    acc_rgb = _hex_to_rgb(accent_hex)
    sec_rgb = _hex_to_rgb(secondary_hex)
    # Accumulate point density into small local buffer for silky glow
    gw = x1 - x0
    gh = y1 - y0
    density = np.zeros((gh, gw), dtype=np.float32)
    np.add.at(density, (py - y0, px - x0), 1.0)
    if np.max(density) > 0:
        d_norm = np.clip(np.sqrt(density / float(np.percentile(density[density > 0], 92) + 1e-5)), 0.0, 1.0)
        ys, xs = np.nonzero(d_norm > 0.05)
        for yy, xx in zip(ys, xs, strict=True):
            v = float(d_norm[yy, xx])
            col = _blend_rgb(sec_rgb, acc_rgb, min(1.0, v * 1.15))
            if v > 0.78:
                col = _blend_rgb(col, (250, 250, 255), (v - 0.78) / 0.22 * 0.55)
            img.putpixel((x0 + int(xx), y0 + int(yy)), col)

    draw.text((x0 + 7, y0 + 4), "L", fill=(125, 138, 165), font=font_mono)
    draw.text((x1 - 14, y0 + 4), "R", fill=(125, 138, 165), font=font_mono)
    draw.text((cx - 10, y1 - 15), "M/S", fill=(110, 124, 150), font=font_mono)


def _draw_preset_card(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    result: DroneResult,
    card_box: tuple[int, int, int, int],
    playhead_frac: float | None = None,
) -> None:
    x0, y0, x1, y1 = card_box
    w = x1 - x0
    preset = result.preset
    acc_rgb = _hex_to_rgb(preset.accent_color)

    f_title = _load_font(_SANS_BOLD_CANDIDATES, 22)
    f_sub = _load_font(_SANS_REG_CANDIDATES, 13)
    f_mono_b = _load_font(_MONO_BOLD_CANDIDATES, 12)
    f_mono = _load_font(_MONO_REG_CANDIDATES, 11)

    # Card shell
    draw.rounded_rectangle(card_box, radius=14, fill=(18, 23, 35), outline=(36, 46, 66), width=2)
    # Top accent bar
    draw.rounded_rectangle([(x0 + 14, y0 + 1), (x1 - 14, y0 + 5)], radius=2, fill=acc_rgb)

    # Header
    pad = 18
    draw.text((x0 + pad, y0 + 16), preset.title, fill=(242, 245, 252), font=f_title)
    draw.text((x0 + pad, y0 + 44), preset.tagline, fill=(148, 161, 188), font=f_sub)

    # Right-side Key & Preset Slug Pill
    pill_text = f"{result.key} · {result.root_hz:.1f} Hz"
    pill_w = 118
    pill_box = (x1 - pad - pill_w, y0 + 18, x1 - pad, y0 + 42)
    draw.rounded_rectangle(
        pill_box,
        radius=10,
        fill=_blend_rgb((18, 23, 35), acc_rgb, 0.18),
        outline=_blend_rgb((36, 46, 66), acc_rgb, 0.55),
        width=1,
    )
    draw.text((pill_box[0] + 10, pill_box[1] + 5), pill_text, fill=acc_rgb, font=f_mono_b)

    # Spectrogram box
    spec_x0 = x0 + pad + 42
    spec_y0 = y0 + 70
    spec_x1 = x1 - pad
    spec_y1 = y0 + 292
    spec_w = spec_x1 - spec_x0
    spec_h = spec_y1 - spec_y0

    spec_norm = compute_log_spectrogram(
        result.audio, result.sample_rate, n_fft=2048, n_time_bins=240, n_freq_bins=120
    )
    spec_img = _render_spectrogram_image(
        spec_norm, spec_w, spec_h, preset.accent_color, preset.secondary_color
    )
    img.paste(spec_img, (spec_x0, spec_y0))
    draw.rectangle([(spec_x0, spec_y0), (spec_x1, spec_y1)], outline=(44, 56, 78), width=1)

    # Log-frequency axis ticks (30 Hz to 10 kHz)
    f_min, f_max = 30.0, 10000.0
    for freq, label in ((60, "60"), (250, "250"), (1000, "1k"), (4000, "4k")):
        frac = (np.log(freq) - np.log(f_min)) / (np.log(f_max) - np.log(f_min))
        ty = int(spec_y1 - frac * spec_h)
        draw.line([(spec_x0 - 4, ty), (spec_x0, ty)], fill=(115, 128, 155), width=1)
        draw.text((x0 + pad, ty - 6), label, fill=(132, 145, 172), font=f_mono)
    draw.text((x0 + pad, spec_y0), "Hz", fill=(95, 108, 134), font=f_mono)

    # Subtle loop-wrap markers on spectrogram edges
    draw.text((spec_x0 + 6, spec_y0 + 5), "SPECTRAL EVOLUTION (LOG 30Hz–10kHz)", fill=(215, 224, 240), font=f_mono)
    draw.text((spec_x1 - 86, spec_y0 + 5), f"[LOOP {result.duration:.1f}s]", fill=acc_rgb, font=f_mono_b)

    if playhead_frac is not None:
        ph_x = spec_x0 + int(np.clip(playhead_frac, 0.0, 1.0) * (spec_w - 1))
        draw.line([(ph_x, spec_y0), (ph_x, spec_y1)], fill=(252, 252, 255), width=2)

    # Lower row: Stereo Waveform Envelope (left 70%) + Phase Goniometer (right 30%)
    low_y0 = spec_y1 + 14
    low_y1 = y1 - 54
    gap = 12
    gonio_w = min(158, int((w - 2 * pad) * 0.28))
    wave_box = (x0 + pad, low_y0, x1 - pad - gonio_w - gap, low_y1)
    gonio_box = (x1 - pad - gonio_w, low_y0, x1 - pad, low_y1)

    _draw_waveform_envelope(
        draw, result.audio, wave_box, preset.accent_color, preset.secondary_color, f_mono, playhead_frac=playhead_frac
    )
    win = None
    if playhead_frac is not None:
        n = result.audio.shape[0]
        c = int(playhead_frac * n)
        half = min(n // 8, result.sample_rate // 2)
        s0 = max(0, c - half)
        s1 = min(n, s0 + 2 * half)
        win = (s0, s1)
    _draw_goniometer(
        img, draw, result.audio, gonio_box, preset.accent_color, preset.secondary_color, f_mono, sample_window=win
    )

    # Bottom telemetry bar
    bar_y0 = y1 - 40
    bar_y1 = y1 - 14
    metrics = [
        (f"RMS {result.rms_dbfs:+.1f} dB", (195, 206, 226)),
        (f"PEAK {result.peak_dbfs:+.1f} dB", (195, 206, 226)),
        (f"CORR {result.stereo_correlation:+.2f}", (195, 206, 226)),
        (
            f"LOOP Δ {result.continuity.boundary_jump_db:.1f} dB {'OK' if result.continuity.is_seamless else 'WARN'}",
            (115, 232, 165) if result.continuity.is_seamless else (248, 113, 113),
        ),
    ]
    n_m = len(metrics)
    cell_w = (w - 2 * pad - (n_m - 1) * 8) // n_m
    for idx, (label, col) in enumerate(metrics):
        mx0 = x0 + pad + idx * (cell_w + 8)
        mx1 = mx0 + cell_w
        draw.rounded_rectangle([(mx0, bar_y0), (mx1, bar_y1)], radius=6, fill=(12, 16, 26), outline=(30, 39, 56), width=1)
        draw.text((mx0 + 9, bar_y0 + 6), label, fill=col, font=f_mono_b)


def render_single_spectrum_png(result: DroneResult, width: int = 840, height: int = 490) -> bytes:
    """Render a standalone studio acoustic analysis card as PNG bytes (used by Studio Web UI)."""
    img = Image.new("RGB", (width, height), (11, 14, 20))
    draw = ImageDraw.Draw(img)
    _draw_preset_card(img, draw, result, (10, 10, width - 10, height - 10))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def render_proof_sheet(
    output_path: str | Path,
    duration: float = 8.0,
    seed: int = 42,
    sample_rate: int = 48000,
) -> tuple[Path, list[DroneResult]]:
    """Generate the high-res 6-panel acoustic proof sheet for all 6 atmospheres."""
    presets = list_presets()
    results = [
        generate_drone(
            DroneConfig(preset=p.name, duration=duration, seed=seed, sample_rate=sample_rate)
        )
        for p in presets
    ]

    width, height = 2400, 1420
    img = Image.new("RGB", (width, height), (10, 13, 20))
    draw = ImageDraw.Draw(img)

    # Top header strip
    f_h1 = _load_font(_SANS_BOLD_CANDIDATES, 34)
    f_h2 = _load_font(_SANS_REG_CANDIDATES, 16)
    f_badge = _load_font(_MONO_BOLD_CANDIDATES, 14)

    draw.rectangle([(0, 0), (width, 108)], fill=(14, 18, 28))
    draw.line([(0, 108), (width, 108)], fill=(36, 46, 68), width=2)

    draw.text((36, 22), "DRONESCAPE v1.0.0 — ACOUSTIC PROOF SHEET", fill=(246, 248, 252), font=f_h1)
    draw.text(
        (36, 66),
        f"6 Seamless Loopable Historical & Documentary Atmospheres  ·  {sample_rate // 1000} kHz Stereo  ·  "
        f"{duration:.1f}s Circular FFT Loops  ·  Seed {seed}  ·  Pure Deterministic NumPy DSP",
        fill=(148, 162, 190),
        font=f_h2,
    )

    all_ok = all(r.continuity.is_seamless for r in results)
    badge_text = (
        f"SEAMLESS VERIFIED: {sum(r.continuity.is_seamless for r in results)}/{len(results)} ZERO-CLICK LOOPS"
        if all_ok
        else "LOOP CHECK WARNING"
    )
    badge_col = (115, 232, 165) if all_ok else (248, 113, 113)
    badge_box = (width - 425, 34, width - 36, 74)
    draw.rounded_rectangle(
        badge_box,
        radius=12,
        fill=_blend_rgb((14, 18, 28), badge_col, 0.14),
        outline=_blend_rgb((36, 46, 68), badge_col, 0.65),
        width=2,
    )
    draw.text((badge_box[0] + 18, badge_box[1] + 12), badge_text, fill=badge_col, font=f_badge)

    # 3 columns x 2 rows grid
    margin_x = 32
    margin_top = 132
    margin_bottom = 44
    gap_x = 24
    gap_y = 24
    cols, rows = 3, 2
    card_w = (width - 2 * margin_x - (cols - 1) * gap_x) // cols
    card_h = (height - margin_top - margin_bottom - (rows - 1) * gap_y) // rows

    for idx, res in enumerate(results[:6]):
        r_i = idx // cols
        c_i = idx % cols
        cx0 = margin_x + c_i * (card_w + gap_x)
        cy0 = margin_top + r_i * (card_h + gap_y)
        _draw_preset_card(img, draw, res, (cx0, cy0, cx0 + card_w, cy0 + card_h))

    # Footer
    f_foot = _load_font(_MONO_REG_CANDIDATES, 12)
    draw.text(
        (36, height - 28),
        "proofgauge/dronescape  ·  MIT License  ·  Log-Frequency Spectral Evolution + Stereo Waveform Envelope + M/S Phase Goniometer",
        fill=(102, 116, 144),
        font=f_foot,
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)
    return out_path, results


def render_demo_gif(
    output_path: str | Path,
    duration: float = 6.0,
    seed: int = 42,
    sample_rate: int = 24000,
    frames_per_preset: int = 8,
) -> Path:
    """Render an animated GIF showcasing live spectral evolution, stereo phase, and seamless loop wrap."""
    featured = ["cathedral-stone", "desert-wind", "tense-sub", "ancient-ruins"]
    results = [
        generate_drone(
            DroneConfig(preset=name, duration=duration, seed=seed, sample_rate=sample_rate)
        )
        for name in featured
    ]

    width, height = 860, 520
    f_h1 = _load_font(_SANS_BOLD_CANDIDATES, 22)
    f_mono_b = _load_font(_MONO_BOLD_CANDIDATES, 12)

    frames: list[Image.Image] = []
    for p_idx, res in enumerate(results):
        acc_rgb = _hex_to_rgb(res.preset.accent_color)
        for f_i in range(frames_per_preset):
            frac = f_i / frames_per_preset
            img = Image.new("RGB", (width, height), (10, 13, 20))
            draw = ImageDraw.Draw(img)

            # Top animated header with preset selector pills
            draw.rectangle([(0, 0), (width, 62)], fill=(14, 18, 28))
            draw.line([(0, 62), (width, 62)], fill=(34, 44, 64), width=1)
            draw.text((22, 18), "dronescape", fill=(245, 248, 255), font=f_h1)

            px = 190
            for idx, r_item in enumerate(results):
                active = idx == p_idx
                p_rgb = _hex_to_rgb(r_item.preset.accent_color)
                label = r_item.preset.name
                pw = len(label) * 8 + 22
                fill_c = _blend_rgb((14, 18, 28), p_rgb, 0.24) if active else (18, 23, 35)
                out_c = p_rgb if active else (36, 46, 66)
                txt_c = (248, 250, 255) if active else (130, 142, 168)
                draw.rounded_rectangle([(px, 18), (px + pw, 44)], radius=10, fill=fill_c, outline=out_c, width=1)
                draw.text((px + 11, 24), label, fill=txt_c, font=f_mono_b)
                px += pw + 8

            # Live loop wrap pulse badge
            wrap_flash = f_i == 0 or f_i == frames_per_preset - 1
            loop_col = (115, 232, 165) if wrap_flash else acc_rgb
            draw.text((width - 135, 24), f"t={frac * duration:4.1f}s / {duration:.0f}s", fill=loop_col, font=f_mono_b)

            _draw_preset_card(img, draw, res, (20, 76, width - 20, height - 16), playhead_frac=frac)
            frames.append(img.convert("P", palette=Image.Palette.ADAPTIVE, colors=256))

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=135,
        loop=0,
        optimize=True,
    )
    return out_path
