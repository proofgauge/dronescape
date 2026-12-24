"""Pure deterministic NumPy DSP primitives engineered for seamless circular loops."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dronescape.music import quantize_freq_to_loop


@dataclass(frozen=True)
class LoopContinuityReport:
    """Quantitative measurement of seamlessness at the loop wrap boundary."""

    boundary_jump: float
    boundary_jump_db: float
    median_internal_step: float
    max_internal_step: float
    slope_jump: float
    is_seamless: bool

    def to_dict(self) -> dict[str, float | bool]:
        return {
            "boundary_jump": round(self.boundary_jump, 7),
            "boundary_jump_db": round(self.boundary_jump_db, 2),
            "median_internal_step": round(self.median_internal_step, 7),
            "max_internal_step": round(self.max_internal_step, 7),
            "slope_jump": round(self.slope_jump, 7),
            "is_seamless": self.is_seamless,
        }


def periodic_shaped_noise(
    n_samples: int,
    sample_rate: int,
    rng: np.random.Generator,
    slope: float = 1.0,
    f_lo: float = 20.0,
    f_hi: float | None = None,
    rolloff_order: float = 2.5,
) -> np.ndarray:
    """Synthesize strictly periodic colored/band-limited noise via rfft/irfft.

    Because the signal is constructed directly from integer harmonic bins of length
    n_samples, x[n_samples - 1] wraps smoothly into x[0] with zero boundary click.

    Args:
        n_samples: Exact loop length in samples.
        sample_rate: Audio sample rate in Hz.
        rng: Deterministic NumPy random generator.
        slope: Spectral magnitude exponent (0=white, 0.5=pink, 1.0=brown).
        f_lo: High-pass corner frequency in Hz.
        f_hi: Optional low-pass corner frequency in Hz.
        rolloff_order: Butterworth-like filter steepness in frequency domain.
    """
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    mag = np.zeros_like(freqs)
    nz = freqs > 0.0
    f = freqs[nz]

    # Power-law color shaping
    color = np.power(np.maximum(f, 1.0), -slope)

    # Smooth high-pass response
    hp = 1.0 / np.sqrt(1.0 + np.power(f_lo / np.maximum(f, 1e-6), 2.0 * rolloff_order))

    # Optional smooth low-pass response
    if f_hi is not None and f_hi > 0.0:
        lp = 1.0 / np.sqrt(1.0 + np.power(f / f_hi, 2.0 * rolloff_order))
    else:
        lp = 1.0

    # Nyquist guard taper
    nyq = sample_rate * 0.5
    nyq_taper = np.clip((nyq - f) / (nyq * 0.06), 0.0, 1.0)

    mag[nz] = color * hp * lp * nyq_taper

    phases = rng.uniform(0.0, 2.0 * np.pi, size=freqs.shape)
    phases[0] = 0.0
    if n_samples % 2 == 0:
        phases[-1] = 0.0

    spectrum = mag * np.exp(1j * phases)
    sig = np.fft.irfft(spectrum, n=n_samples)
    rms = float(np.sqrt(np.mean(sig * sig)))
    if rms > 1e-12:
        sig = sig / rms
    return sig


def periodic_stereo_noise(
    n_samples: int,
    sample_rate: int,
    rng: np.random.Generator,
    slope: float = 0.5,
    f_lo: float = 25.0,
    f_hi: float | None = None,
    correlation: float = 0.35,
    rolloff_order: float = 2.5,
) -> np.ndarray:
    """Create a correlated stereo pair of strictly periodic shaped noise."""
    common = periodic_shaped_noise(
        n_samples, sample_rate, rng, slope=slope, f_lo=f_lo, f_hi=f_hi, rolloff_order=rolloff_order
    )
    diff_l = periodic_shaped_noise(
        n_samples, sample_rate, rng, slope=slope, f_lo=f_lo, f_hi=f_hi, rolloff_order=rolloff_order
    )
    diff_r = periodic_shaped_noise(
        n_samples, sample_rate, rng, slope=slope, f_lo=f_lo, f_hi=f_hi, rolloff_order=rolloff_order
    )
    c = float(np.clip(correlation, 0.0, 1.0))
    s = np.sqrt(max(0.0, 1.0 - c * c))
    left = c * common + s * diff_l
    right = c * common + s * diff_r
    return np.stack([left, right], axis=-1)


def periodic_lfo(
    n_samples: int,
    cycles: int,
    phase: float = 0.0,
    min_val: float = 0.0,
    max_val: float = 1.0,
    power: float = 1.0,
) -> np.ndarray:
    """Integer-cycle periodic LFO guaranteed to match value and slope at loop wrap."""
    cyc = max(1, int(cycles))
    theta = (2.0 * np.pi * cyc) * (np.arange(n_samples, dtype=np.float64) / n_samples) + phase
    unit = 0.5 * (1.0 + np.sin(theta))
    if power != 1.0:
        unit = np.power(np.clip(unit, 0.0, 1.0), power)
    return min_val + (max_val - min_val) * unit


def periodic_harmonic_pad(
    n_samples: int,
    sample_rate: int,
    freqs_hz: list[float],
    amps: list[float],
    rng: np.random.Generator,
    chorus_cycles: int = 1,
    stereo_spread: float = 0.7,
) -> np.ndarray:
    """Synthesize a lush, strictly loop-locked stereo harmonic pad.

    Every oscillator is quantized to an exact integer number of cycles over the loop
    duration, with paired +/- chorus_cycles detuning panned across the stereo field
    for organic slow beating that still wraps with zero phase jump.
    """
    duration = n_samples / sample_rate
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)

    for idx, (f_hz, amp) in enumerate(zip(freqs_hz, amps, strict=True)):
        if amp <= 0.0 or f_hz <= 0.0 or f_hz >= sample_rate * 0.45:
            continue
        base_cycles = max(1, round(f_hz * duration))
        detune = max(1, int(chorus_cycles)) if f_hz > 65.0 else 0

        # Center + slight +/- integer-cycle chorus pair
        voices = [(base_cycles, 0.55, 0.0)]
        if detune > 0:
            pan_sign = 1.0 if idx % 2 == 0 else -1.0
            voices.append((base_cycles + detune, 0.25, pan_sign * stereo_spread))
            voices.append((max(1, base_cycles - detune), 0.25, -pan_sign * stereo_spread))

        # Slow breathing amplitude envelope (integer cycles)
        env_cycles = max(1, round(duration / (5.5 + (idx % 4) * 1.7)))
        env = periodic_lfo(
            n_samples,
            cycles=env_cycles,
            phase=float(rng.uniform(0.0, 2.0 * np.pi)),
            min_val=0.72,
            max_val=1.0,
        )

        for v_cycles, v_weight, pan in voices:
            vf = v_cycles / duration
            ph = float(rng.uniform(0.0, 2.0 * np.pi))
            osc = np.sin(2.0 * np.pi * vf * t + ph) * (amp * v_weight) * env
            pan_angle = (np.clip(pan, -1.0, 1.0) + 1.0) * (np.pi * 0.25)
            left += osc * np.cos(pan_angle)
            right += osc * np.sin(pan_angle)

    return np.stack([left, right], axis=-1)


def circular_convolve_reverb(
    stereo: np.ndarray,
    sample_rate: int,
    rng: np.random.Generator,
    rt60: float = 3.0,
    damping_hz: float = 2800.0,
    predelay_ms: float = 18.0,
    wet: float = 0.45,
) -> np.ndarray:
    """Apply true circular FFT convolution reverb so tails wrap seamlessly around the loop.

    Because both the dry signal and the reverb IR are convolved modulo n_samples,
    reverb energy from the end of the loop spills naturally into the start with
    zero silence gap and zero wrap click.
    """
    n_samples = stereo.shape[0]
    if wet <= 0.0 or rt60 <= 0.05:
        return stereo.copy()

    ir_len = min(n_samples, int(sample_rate * min(rt60 * 1.35, 8.0)))
    t_ir = np.arange(ir_len, dtype=np.float64) / sample_rate
    decay = np.exp(-6.907755278982137 * t_ir / max(rt60, 0.1))

    # Smooth onset ramp after predelay to avoid harsh metallic slap
    predelay_samp = min(ir_len // 4, int(sample_rate * predelay_ms / 1000.0))
    env = np.zeros(ir_len, dtype=np.float64)
    active = ir_len - predelay_samp
    if active > 0:
        onset = min(active, int(sample_rate * 0.035))
        ramp = np.ones(active, dtype=np.float64)
        if onset > 0:
            ramp[:onset] = np.sin(np.linspace(0.0, np.pi * 0.5, onset)) ** 2
        env[predelay_samp:] = decay[:active] * ramp

    # Generate decorrelated stereo velvet/Gaussian impulse responses
    ir_full = np.zeros((n_samples, 2), dtype=np.float64)
    freqs_ir = np.fft.rfftfreq(ir_len, d=1.0 / sample_rate)
    damp_filter = 1.0 / np.sqrt(1.0 + np.power(freqs_ir / max(damping_hz, 200.0), 3.0))
    hp_filter = 1.0 / np.sqrt(1.0 + np.power(45.0 / np.maximum(freqs_ir, 1.0), 4.0))

    for ch in range(2):
        noise = rng.standard_normal(ir_len) * env
        # Frequency-dependent damping in spectral domain
        spec = np.fft.rfft(noise) * damp_filter * hp_filter
        shaped = np.fft.irfft(spec, n=ir_len) * (0.3 + 0.7 * decay)
        norm = float(np.sqrt(np.sum(shaped * shaped)))
        if norm > 1e-12:
            shaped /= norm
        ir_full[:ir_len, ch] = shaped

    # Circular convolution via rfft of length n_samples
    out = np.empty_like(stereo)
    dry_gain = np.sqrt(max(0.0, 1.0 - wet))
    wet_gain = np.sqrt(np.clip(wet, 0.0, 1.0))
    for ch in range(2):
        sig_spec = np.fft.rfft(stereo[:, ch])
        ir_spec = np.fft.rfft(ir_full[:, ch])
        conv = np.fft.irfft(sig_spec * ir_spec, n=n_samples)
        out[:, ch] = dry_gain * stereo[:, ch] + wet_gain * conv

    return out


def circular_add_event(
    buf: np.ndarray,
    start_sample: int,
    event_stereo: np.ndarray,
) -> None:
    """Add a short stereo transient/swell into buf with modulo wraparound."""
    n = buf.shape[0]
    ev_len = event_stereo.shape[0]
    idx = (start_sample + np.arange(ev_len)) % n
    np.add.at(buf, idx, event_stereo)


def apply_darkness_tilt(
    stereo: np.ndarray,
    sample_rate: int,
    darkness: float,
) -> np.ndarray:
    """Apply smooth circular FFT-domain warmth/darkness spectral shaping.

    darkness in [0.0, 1.0]:
      0.0 -> bright, airy sheen (+3 dB tilt above 1.2 kHz, open top end)
      0.5 -> neutral documentary balance
      1.0 -> deeply warm/muffled (low-pass around 900 Hz + warm low-mid boost)
    """
    d = float(np.clip(darkness, 0.0, 1.0))
    n_samples = stereo.shape[0]
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)

    # Low-pass cutoff sweeps logarithmically from 16 kHz (d=0) to 780 Hz (d=1)
    cutoff = 16000.0 * np.power(780.0 / 16000.0, d)
    lp = 1.0 / np.sqrt(1.0 + np.power(freqs / cutoff, 2.6))

    # Gentle spectral tilt around 500 Hz
    tilt_exp = (0.5 - d) * 0.45
    tilt = np.power(np.maximum(freqs, 40.0) / 500.0, tilt_exp)
    tilt = np.clip(tilt, 0.35, 2.2)

    # DC & sub-sonic cleanup (below 22 Hz)
    dc_hp = 1.0 / np.sqrt(1.0 + np.power(22.0 / np.maximum(freqs, 0.5), 4.0))
    dc_hp[0] = 0.0

    response = lp * tilt * dc_hp
    out = np.empty_like(stereo)
    for ch in range(2):
        spec = np.fft.rfft(stereo[:, ch]) * response
        out[:, ch] = np.fft.irfft(spec, n=n_samples)
    return out


def apply_stereo_width(
    stereo: np.ndarray,
    sample_rate: int,
    width: float,
    bass_mono_hz: float = 90.0,
) -> np.ndarray:
    """Adjust stereo width via Mid/Side processing with bass mono-compatibility."""
    w = float(np.clip(width, 0.0, 2.0))
    n_samples = stereo.shape[0]
    mid = 0.5 * (stereo[:, 0] + stereo[:, 1])
    side = 0.5 * (stereo[:, 0] - stereo[:, 1])

    # Steep 36 dB/oct high-pass on Side channel so sub-bass stays mono-coherent
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    side_hp = 1.0 / np.sqrt(1.0 + np.power((bass_mono_hz * 1.15) / np.maximum(freqs, 0.5), 12.0))
    side_hp[0] = 0.0
    side_clean = np.fft.irfft(np.fft.rfft(side) * side_hp, n=n_samples) * w

    left = mid + side_clean
    right = mid - side_clean
    return np.stack([left, right], axis=-1)


def soft_limit_and_normalize(
    stereo: np.ndarray,
    target_rms_dbfs: float = -18.0,
    ceiling_dbfs: float = -1.2,
) -> np.ndarray:
    """Normalize stereo bed to documentary loudness and apply smooth soft limiting."""
    # Remove any residual DC offset
    out = stereo - np.mean(stereo, axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(out * out)))
    if rms > 1e-12:
        target_rms = 10.0 ** (target_rms_dbfs / 20.0)
        out = out * (target_rms / rms)

    ceiling = 10.0 ** (ceiling_dbfs / 20.0)
    peak = float(np.max(np.abs(out)))
    if peak > ceiling:
        # Smooth tanh knee above 0.7 * ceiling
        knee = ceiling * 0.72
        over = np.abs(out) > knee
        if np.any(over):
            sign = np.sign(out[over])
            excess = (np.abs(out[over]) - knee) / max(ceiling - knee, 1e-6)
            out[over] = sign * (knee + (ceiling - knee) * np.tanh(excess))
        # Final safety scale if needed
        peak2 = float(np.max(np.abs(out)))
        if peak2 > ceiling:
            out = out * (ceiling / peak2)

    return np.clip(out, -1.0, 1.0)


def measure_loop_continuity(stereo: np.ndarray) -> LoopContinuityReport:
    """Measure sample-level and slope-level continuity across the loop wrap boundary."""
    if stereo.shape[0] < 8:
        raise ValueError("Audio buffer too short to measure loop continuity.")

    diffs = np.abs(np.diff(stereo, axis=0))
    median_step = float(np.median(diffs))
    max_step = float(np.max(diffs))

    wrap_vec = stereo[0] - stereo[-1]
    prev_vec = stereo[-1] - stereo[-2]
    boundary_jump = float(np.max(np.abs(wrap_vec)))
    slope_jump = float(np.max(np.abs(wrap_vec - prev_vec)))
    boundary_jump_db = float(20.0 * np.log10(max(boundary_jump, 1e-12)))

    # A seamless loop has a boundary transition statistically indistinguishable
    # from internal sample-to-sample steps (no anomalous click/jump at the seam).
    p99_step = float(np.percentile(diffs, 99.5))
    is_seamless = (
        boundary_jump <= max(max_step * 1.15, p99_step * 1.5, 0.015)
        and boundary_jump < 0.25
    )
    return LoopContinuityReport(
        boundary_jump=boundary_jump,
        boundary_jump_db=boundary_jump_db,
        median_internal_step=median_step,
        max_internal_step=max_step,
        slope_jump=slope_jump,
        is_seamless=is_seamless,
    )


def compute_stereo_correlation(stereo: np.ndarray) -> float:
    """Compute Pearson L/R stereo phase correlation in [-1.0, +1.0]."""
    left = stereo[:, 0] - np.mean(stereo[:, 0])
    right = stereo[:, 1] - np.mean(stereo[:, 1])
    denom = float(np.sqrt(np.sum(left * left) * np.sum(right * right)))
    if denom < 1e-12:
        return 1.0
    return float(np.clip(np.sum(left * right) / denom, -1.0, 1.0))


def quantize_hz(freq_hz: float, duration_s: float) -> float:
    """Convenience re-export for loop-locked oscillator frequencies."""
    return quantize_freq_to_loop(freq_hz, duration_s)
