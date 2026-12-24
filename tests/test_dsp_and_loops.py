"""Unit tests for pure NumPy DSP, determinism, tonal/stereo controls, and seamless loop boundaries."""

from __future__ import annotations

import numpy as np
import pytest

from dronescape.dsp import measure_loop_continuity, periodic_lfo, periodic_shaped_noise
from dronescape.engine import DroneConfig, generate_drone
from dronescape.presets import PRESETS, get_preset, list_presets


def test_six_presets_registered() -> None:
    names = {p.name for p in list_presets()}
    expected = {
        "cathedral-stone",
        "desert-wind",
        "candlelit-library",
        "ocean-swell",
        "tense-sub",
        "ancient-ruins",
    }
    assert expected.issubset(names)
    assert len(PRESETS) >= 6


@pytest.mark.parametrize("preset_name", list(PRESETS.keys()))
def test_all_presets_seamless_loop_boundary(preset_name: str) -> None:
    """Verify zero-click seamless loop boundary for every atmosphere preset."""
    res = generate_drone(DroneConfig(preset=preset_name, duration=3.0, seed=42, sample_rate=24000))
    audio = res.audio
    assert audio.ndim == 2
    assert audio.shape[1] == 2
    assert np.all(np.isfinite(audio))
    assert res.peak_dbfs <= -1.0
    assert -24.0 <= res.rms_dbfs <= -12.0

    # Direct boundary continuity report
    assert res.continuity.is_seamless, (
        f"{preset_name} failed seamless check: jump={res.continuity.boundary_jump:.5f} "
        f"({res.continuity.boundary_jump_db:.1f} dB)"
    )
    assert res.continuity.boundary_jump <= max(res.continuity.max_internal_step * 1.15, 0.015)

    # Concatenated 2x loop check: step across the seam audio[-1] -> audio[0] must not spike
    doubled = np.concatenate([audio, audio], axis=0)
    seam_idx = audio.shape[0]
    seam_step = float(np.max(np.abs(doubled[seam_idx] - doubled[seam_idx - 1])))
    assert seam_step == pytest.approx(res.continuity.boundary_jump, abs=1e-12)
    assert seam_step <= max(res.continuity.max_internal_step * 1.25, 0.015)


def test_determinism_same_and_different_seed() -> None:
    r1 = generate_drone(DroneConfig(preset="cathedral-stone", duration=2.0, seed=101, sample_rate=24000))
    r2 = generate_drone(DroneConfig(preset="cathedral-stone", duration=2.0, seed=101, sample_rate=24000))
    r3 = generate_drone(DroneConfig(preset="cathedral-stone", duration=2.0, seed=202, sample_rate=24000))
    np.testing.assert_array_equal(r1.audio, r2.audio)
    assert not np.allclose(r1.audio, r3.audio)


def test_darkness_reduces_high_frequency_energy() -> None:
    bright = generate_drone(
        DroneConfig(preset="desert-wind", duration=2.0, darkness=0.05, seed=7, sample_rate=24000)
    )
    dark = generate_drone(
        DroneConfig(preset="desert-wind", duration=2.0, darkness=0.95, seed=7, sample_rate=24000)
    )

    def high_band_ratio(audio: np.ndarray, sr: int) -> float:
        mono = 0.5 * (audio[:, 0] + audio[:, 1])
        spec = np.abs(np.fft.rfft(mono)) ** 2
        freqs = np.fft.rfftfreq(mono.shape[0], d=1.0 / sr)
        hi = float(np.sum(spec[freqs >= 1800.0]))
        total = float(np.sum(spec[freqs >= 30.0])) + 1e-12
        return hi / total

    assert high_band_ratio(dark.audio, 24000) < high_band_ratio(bright.audio, 24000) * 0.35


def test_stereo_width_mono_and_wide() -> None:
    mono_res = generate_drone(
        DroneConfig(preset="ocean-swell", duration=2.0, width=0.0, seed=9, sample_rate=24000)
    )
    wide_res = generate_drone(
        DroneConfig(preset="ocean-swell", duration=2.0, width=1.6, seed=9, sample_rate=24000)
    )
    # width=0.0 must be exact mono
    np.testing.assert_allclose(mono_res.audio[:, 0], mono_res.audio[:, 1], atol=1e-7)
    assert mono_res.stereo_correlation == pytest.approx(1.0, abs=1e-4)

    # width=1.6 must have noticeably lower correlation (more side energy)
    assert wide_res.stereo_correlation < 0.85


def test_bass_mono_coherence_below_90hz() -> None:
    res = generate_drone(
        DroneConfig(preset="tense-sub", duration=2.0, width=1.5, seed=5, sample_rate=24000)
    )
    side = 0.5 * (res.audio[:, 0] - res.audio[:, 1])
    mid = 0.5 * (res.audio[:, 0] + res.audio[:, 1])
    freqs = np.fft.rfftfreq(side.shape[0], d=1.0 / 24000)
    sub_mask = (freqs >= 25.0) & (freqs <= 75.0)
    side_sub = float(np.sum(np.abs(np.fft.rfft(side)[sub_mask]) ** 2))
    mid_sub = float(np.sum(np.abs(np.fft.rfft(mid)[sub_mask]) ** 2)) + 1e-12
    assert side_sub / mid_sub < 0.15


def test_root_key_override_changes_pitch() -> None:
    low = generate_drone(DroneConfig(preset="cathedral-stone", duration=2.0, key="C2", seed=3, sample_rate=24000))
    high = generate_drone(DroneConfig(preset="cathedral-stone", duration=2.0, key="A2", seed=3, sample_rate=24000))
    assert high.root_hz > low.root_hz * 1.5
    assert not np.allclose(low.audio, high.audio)


def test_measure_loop_continuity_detects_click() -> None:
    # A raw ramp from -0.8 to +0.8 has a huge 1.6 jump at wrap boundary
    n = 4800
    ramp = np.linspace(-0.8, 0.8, n, dtype=np.float64)
    bad = np.stack([ramp, ramp], axis=-1)
    rep = measure_loop_continuity(bad)
    assert not rep.is_seamless
    assert rep.boundary_jump > 1.5


def test_periodic_primitives_wrap_smoothly() -> None:
    rng = np.random.default_rng(123)
    noise = periodic_shaped_noise(4800, 24000, rng, slope=1.0, f_lo=30.0, f_hi=1200.0)
    lfo = periodic_lfo(4800, cycles=3, phase=0.7, min_val=0.2, max_val=0.9)
    assert abs(float(lfo[0] - lfo[-1])) < 0.01
    rep = measure_loop_continuity(np.stack([noise, noise], axis=-1) * 0.1)
    assert rep.is_seamless


def test_config_validation_errors() -> None:
    with pytest.raises(KeyError):
        get_preset("nonexistent-atmosphere")
    with pytest.raises(ValueError):
        generate_drone(DroneConfig(duration=0.2))
    with pytest.raises(ValueError):
        generate_drone(DroneConfig(darkness=1.5))
    with pytest.raises(ValueError):
        generate_drone(DroneConfig(width=-0.1))
    with pytest.raises(ValueError):
        generate_drone(DroneConfig(sample_rate=12345))
