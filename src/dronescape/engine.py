"""Core dronescape generation engine and configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dronescape.dsp import (
    LoopContinuityReport,
    apply_darkness_tilt,
    apply_stereo_width,
    compute_stereo_correlation,
    measure_loop_continuity,
    soft_limit_and_normalize,
)
from dronescape.music import note_to_hz
from dronescape.presets import AtmospherePreset, get_preset


@dataclass(frozen=True)
class DroneConfig:
    """Full deterministic parameter specification for a seamless ambient drone loop."""

    preset: str = "cathedral-stone"
    duration: float = 12.0
    key: str | None = None
    darkness: float | None = None
    width: float | None = None
    seed: int = 42
    sample_rate: int = 48000
    target_rms_dbfs: float | None = None

    def resolved(self) -> tuple[AtmospherePreset, str, float, float, float]:
        """Validate config and resolve preset defaults."""
        if self.duration < 1.0 or self.duration > 600.0:
            raise ValueError(f"duration must be between 1.0 and 600.0 seconds, got {self.duration}")
        if self.sample_rate not in (22050, 24000, 44100, 48000, 96000):
            raise ValueError(
                f"sample_rate must be one of 22050, 24000, 44100, 48000, 96000; got {self.sample_rate}"
            )
        p = get_preset(self.preset)
        key = self.key if self.key else p.default_key
        # Validate note string early
        _ = note_to_hz(key)
        darkness = p.default_darkness if self.darkness is None else float(self.darkness)
        width = p.default_width if self.width is None else float(self.width)
        target_rms = p.target_rms_dbfs if self.target_rms_dbfs is None else float(self.target_rms_dbfs)

        if not (0.0 <= darkness <= 1.0):
            raise ValueError(f"darkness must be in [0.0, 1.0], got {darkness}")
        if not (0.0 <= width <= 2.0):
            raise ValueError(f"width must be in [0.0, 2.0], got {width}")
        if not (-40.0 <= target_rms <= -6.0):
            raise ValueError(f"target_rms_dbfs must be in [-40.0, -6.0], got {target_rms}")
        return p, key, darkness, width, target_rms


@dataclass(frozen=True)
class DroneResult:
    """Generated stereo loop buffer paired with quantitative acoustic telemetry."""

    audio: np.ndarray  # shape (N, 2), float64 in [-1.0, 1.0]
    sample_rate: int
    preset: AtmospherePreset
    key: str
    root_hz: float
    darkness: float
    width: float
    seed: int
    duration: float
    rms_dbfs: float
    peak_dbfs: float
    stereo_correlation: float
    continuity: LoopContinuityReport

    def telemetry_dict(self) -> dict[str, object]:
        return {
            "preset": self.preset.name,
            "title": self.preset.title,
            "key": self.key,
            "root_hz": round(self.root_hz, 2),
            "duration": round(self.duration, 3),
            "sample_rate": self.sample_rate,
            "darkness": round(self.darkness, 3),
            "width": round(self.width, 3),
            "seed": self.seed,
            "rms_dbfs": round(self.rms_dbfs, 2),
            "peak_dbfs": round(self.peak_dbfs, 2),
            "stereo_correlation": round(self.stereo_correlation, 3),
            "continuity": self.continuity.to_dict(),
        }


def generate_drone(config: DroneConfig) -> DroneResult:
    """Synthesize a deterministic, seamlessly loopable stereo ambient drone."""
    preset, key, darkness, width, target_rms = config.resolved()
    root_hz = note_to_hz(key)
    n_samples = int(round(config.duration * config.sample_rate))
    # Even sample count keeps rfft/irfft Nyquist bin strictly symmetric
    if n_samples % 2 != 0:
        n_samples += 1

    rng = np.random.default_rng(int(config.seed))

    # 1. Preset synthesis (strictly circular / loop-locked)
    stereo = preset.synth(n_samples, config.sample_rate, root_hz, rng)

    # 2. Darkness / warmth spectral shaping (circular FFT)
    stereo = apply_darkness_tilt(stereo, config.sample_rate, darkness=darkness)

    # 3. Stereo width with bass mono-compatibility (circular FFT)
    stereo = apply_stereo_width(stereo, config.sample_rate, width=width, bass_mono_hz=90.0)

    # 4. Loudness calibration & true-peak safe soft limiting
    stereo = soft_limit_and_normalize(stereo, target_rms_dbfs=target_rms, ceiling_dbfs=-1.2)

    # 5. Measure acoustic & loop-boundary telemetry
    rms = float(np.sqrt(np.mean(stereo * stereo)))
    peak = float(np.max(np.abs(stereo)))
    rms_dbfs = float(20.0 * np.log10(max(rms, 1e-12)))
    peak_dbfs = float(20.0 * np.log10(max(peak, 1e-12)))
    stereo_corr = compute_stereo_correlation(stereo)
    continuity = measure_loop_continuity(stereo)

    return DroneResult(
        audio=stereo,
        sample_rate=config.sample_rate,
        preset=preset,
        key=key,
        root_hz=root_hz,
        darkness=darkness,
        width=width,
        seed=int(config.seed),
        duration=n_samples / config.sample_rate,
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
        stereo_correlation=stereo_corr,
        continuity=continuity,
    )
