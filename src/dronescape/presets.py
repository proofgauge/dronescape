"""Curated historical, documentary, and cinematic atmosphere presets."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from dronescape.dsp import (
    circular_add_event,
    circular_convolve_reverb,
    periodic_harmonic_pad,
    periodic_lfo,
    periodic_stereo_noise,
    quantize_hz,
)
from dronescape.music import MODAL_RATIOS, note_to_hz

SynthFn = Callable[[int, int, float, np.random.Generator], np.ndarray]


@dataclass(frozen=True)
class AtmospherePreset:
    """Definition and metadata for a dronescape atmosphere preset."""

    name: str
    title: str
    tagline: str
    description: str
    default_key: str
    default_darkness: float
    default_width: float
    target_rms_dbfs: float
    accent_color: str
    secondary_color: str
    synth: SynthFn

    def to_metadata(self) -> dict[str, str | float]:
        return {
            "name": self.name,
            "title": self.title,
            "tagline": self.tagline,
            "description": self.description,
            "default_key": self.default_key,
            "default_darkness": self.default_darkness,
            "default_width": self.default_width,
            "accent_color": self.accent_color,
            "secondary_color": self.secondary_color,
        }


def _synth_cathedral_stone(
    n_samples: int,
    sample_rate: int,
    root_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Shimmering modal fifths, stone-nave air, and cavernous circular reverb."""
    duration = n_samples / sample_rate
    freqs = [
        root_hz * MODAL_RATIOS["unison"],
        root_hz * MODAL_RATIOS["fifth"],
        root_hz * MODAL_RATIOS["octave"],
        root_hz * MODAL_RATIOS["ninth"],
        root_hz * MODAL_RATIOS["twelfth"],
        root_hz * MODAL_RATIOS["double_octave"],
        root_hz * MODAL_RATIOS["double_octave"] * MODAL_RATIOS["fifth"],
    ]
    amps = [0.42, 0.34, 0.28, 0.14, 0.18, 0.10, 0.06]
    pad = periodic_harmonic_pad(
        n_samples, sample_rate, freqs, amps, rng, chorus_cycles=1, stereo_spread=0.72
    )

    # High shimmer veil breathing slowly in and out
    shimmer_freqs = [
        root_hz * 4.0,
        root_hz * 6.0,
        root_hz * 8.0,
    ]
    shimmer_amps = [0.09, 0.07, 0.04]
    shimmer = periodic_harmonic_pad(
        n_samples, sample_rate, shimmer_freqs, shimmer_amps, rng, chorus_cycles=2, stereo_spread=0.88
    )
    shimmer_lfo_l = periodic_lfo(
        n_samples, cycles=max(1, round(duration / 7.0)), phase=0.2, min_val=0.25, max_val=1.0, power=1.5
    )
    shimmer_lfo_r = periodic_lfo(
        n_samples, cycles=max(1, round(duration / 7.0)), phase=1.9, min_val=0.25, max_val=1.0, power=1.5
    )
    shimmer[:, 0] *= shimmer_lfo_l
    shimmer[:, 1] *= shimmer_lfo_r

    # Stone-nave diffuse air bed
    nave_air = periodic_stereo_noise(
        n_samples, sample_rate, rng, slope=0.65, f_lo=160.0, f_hi=1400.0, correlation=0.35
    ) * 0.075

    mix = pad + shimmer + nave_air
    return circular_convolve_reverb(
        mix, sample_rate, rng, rt60=4.2, damping_hz=2600.0, predelay_ms=28.0, wet=0.58
    )


def _synth_desert_wind(
    n_samples: int,
    sample_rate: int,
    root_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Modulated bandpass sand and sweeping desert wind gusts."""
    duration = n_samples / sample_rate

    # Deep low dune rumble
    rumble = periodic_stereo_noise(
        n_samples, sample_rate, rng, slope=0.95, f_lo=38.0, f_hi=190.0, correlation=0.55
    ) * 0.34
    rumble_lfo = periodic_lfo(
        n_samples, cycles=max(1, round(duration / 6.0)), phase=0.0, min_val=0.55, max_val=1.0
    )
    rumble *= rumble_lfo[:, None]

    # Resonant mid-low and mid-high wind whistle bands tuned gently near root overtones
    f_mid1 = float(np.clip(root_hz * 4.0, 220.0, 520.0))
    f_mid2 = float(np.clip(root_hz * 7.5, 480.0, 1250.0))

    gust_a = periodic_stereo_noise(
        n_samples, sample_rate, rng, slope=0.45, f_lo=f_mid1 * 0.65, f_hi=f_mid1 * 1.55, correlation=0.25, rolloff_order=3.2
    )
    gust_b = periodic_stereo_noise(
        n_samples, sample_rate, rng, slope=0.4, f_lo=f_mid2 * 0.7, f_hi=f_mid2 * 1.45, correlation=0.2, rolloff_order=3.5
    )

    cyc_a = max(1, round(duration / 4.5))
    cyc_b = max(1, round(duration / 3.2))
    env_a_l = periodic_lfo(n_samples, cycles=cyc_a, phase=0.3, min_val=0.18, max_val=1.0, power=1.8)
    env_a_r = periodic_lfo(n_samples, cycles=cyc_a, phase=1.4, min_val=0.18, max_val=1.0, power=1.8)
    env_b_l = periodic_lfo(n_samples, cycles=cyc_b, phase=2.6, min_val=0.10, max_val=0.95, power=2.2)
    env_b_r = periodic_lfo(n_samples, cycles=cyc_b, phase=4.1, min_val=0.10, max_val=0.95, power=2.2)

    gust_a[:, 0] *= env_a_l * 0.36
    gust_a[:, 1] *= env_a_r * 0.36
    gust_b[:, 0] *= env_b_l * 0.24
    gust_b[:, 1] *= env_b_r * 0.24

    # Fine drifting sand hiss
    sand = periodic_stereo_noise(
        n_samples, sample_rate, rng, slope=0.2, f_lo=2100.0, f_hi=6500.0, correlation=0.15, rolloff_order=2.2
    )
    sand_l = periodic_lfo(n_samples, cycles=max(2, round(duration / 2.8)), phase=0.8, min_val=0.06, max_val=0.14, power=2.0)
    sand_r = periodic_lfo(n_samples, cycles=max(2, round(duration / 2.8)), phase=2.1, min_val=0.06, max_val=0.14, power=2.0)
    sand[:, 0] *= sand_l
    sand[:, 1] *= sand_r

    mix = rumble + gust_a + gust_b + sand
    return circular_convolve_reverb(
        mix, sample_rate, rng, rt60=1.35, damping_hz=3100.0, predelay_ms=14.0, wet=0.22
    )


def _synth_candlelit_library(
    n_samples: int,
    sample_rate: int,
    root_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Warm wood-paneled room tone with distant circularly-wrapped hearth crackle."""
    duration = n_samples / sample_rate

    # Warm intimate room tone
    room_low = periodic_stereo_noise(
        n_samples, sample_rate, rng, slope=0.9, f_lo=55.0, f_hi=420.0, correlation=0.5
    ) * 0.36
    room_air = periodic_stereo_noise(
        n_samples, sample_rate, rng, slope=0.65, f_lo=380.0, f_hi=2400.0, correlation=0.3
    ) * 0.11

    # Subtle comforting harmonic bed (barely-there musical warmth)
    warm_pad = periodic_harmonic_pad(
        n_samples,
        sample_rate,
        [root_hz, root_hz * MODAL_RATIOS["fifth"], root_hz * MODAL_RATIOS["octave"]],
        [0.11, 0.08, 0.05],
        rng,
        chorus_cycles=1,
        stereo_spread=0.45,
    )

    # Distant hearth ember rumble
    hearth_rumble = periodic_stereo_noise(
        n_samples, sample_rate, rng, slope=1.05, f_lo=40.0, f_hi=175.0, correlation=0.6
    ) * 0.28
    ember_lfo = periodic_lfo(
        n_samples, cycles=max(2, round(duration / 2.4)), phase=0.5, min_val=0.6, max_val=1.0, power=1.4
    )
    hearth_rumble *= ember_lfo[:, None]

    # Circularly-wrapped distant fire crackles (soft filtered micro-pops)
    crackle_buf = np.zeros((n_samples, 2), dtype=np.float64)
    n_crackles = max(14, int(duration * 5.5))
    for _ in range(n_crackles):
        ev_ms = float(rng.uniform(4.0, 18.0))
        ev_len = max(32, int(sample_rate * ev_ms / 1000.0))
        t_ev = np.arange(ev_len, dtype=np.float64) / sample_rate
        # Soft attack + crisp exponential decay
        attack = np.minimum(1.0, np.arange(ev_len) / max(3.0, ev_len * 0.08))
        decay = np.exp(-t_ev / (ev_ms / 1000.0 * 0.28))
        # Band-limited pop burst
        raw = rng.standard_normal(ev_len) * attack * decay
        f_ev = np.fft.rfftfreq(ev_len, d=1.0 / sample_rate)
        center = float(rng.uniform(900.0, 3600.0))
        bp = 1.0 / np.sqrt(1.0 + np.power((f_ev - center) / (center * 0.55), 4.0))
        bp[0] = 0.0
        pop = np.fft.irfft(np.fft.rfft(raw) * bp, n=ev_len)
        pk = float(np.max(np.abs(pop)))
        if pk > 1e-9:
            pop /= pk
        amp = float(rng.uniform(0.035, 0.16))
        # Hearth slightly off-center (warm right-of-center fireplace image)
        pan = float(rng.uniform(-0.15, 0.55))
        pan_angle = (pan + 1.0) * (np.pi * 0.25)
        ev_stereo = np.stack([pop * amp * np.cos(pan_angle), pop * amp * np.sin(pan_angle)], axis=-1)
        start = int(rng.integers(0, n_samples))
        circular_add_event(crackle_buf, start, ev_stereo)

    mix = room_low + room_air + warm_pad + hearth_rumble + crackle_buf
    return circular_convolve_reverb(
        mix, sample_rate, rng, rt60=0.95, damping_hz=1900.0, predelay_ms=10.0, wet=0.30
    )


def _synth_ocean_swell(
    n_samples: int,
    sample_rate: int,
    root_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Slowly surging pink/brown-noise surf rolling across a wide coastal stereo horizon."""
    duration = n_samples / sample_rate
    wave_cycles = max(1, round(duration / 6.5))

    # Deep continuous ocean undertow
    undertow = periodic_stereo_noise(
        n_samples, sample_rate, rng, slope=1.05, f_lo=28.0, f_hi=145.0, correlation=0.55
    ) * 0.36
    undertow_lfo = periodic_lfo(
        n_samples, cycles=wave_cycles, phase=0.0, min_val=0.65, max_val=1.0
    )
    undertow *= undertow_lfo[:, None]

    # Rolling wave body (mid-low surf)
    body = periodic_stereo_noise(
        n_samples, sample_rate, rng, slope=0.65, f_lo=130.0, f_hi=880.0, correlation=0.25
    )
    swell_l = periodic_lfo(
        n_samples, cycles=wave_cycles, phase=0.3, min_val=0.22, max_val=1.0, power=2.0
    )
    swell_r = periodic_lfo(
        n_samples, cycles=wave_cycles, phase=0.95, min_val=0.22, max_val=1.0, power=2.0
    )
    body[:, 0] *= swell_l * 0.42
    body[:, 1] *= swell_r * 0.42

    # Foaming surf crest (slightly trailing the main swell)
    foam = periodic_stereo_noise(
        n_samples, sample_rate, rng, slope=0.35, f_lo=750.0, f_hi=4200.0, correlation=0.15
    )
    foam_l = periodic_lfo(
        n_samples, cycles=wave_cycles, phase=0.95, min_val=0.07, max_val=0.95, power=2.6
    )
    foam_r = periodic_lfo(
        n_samples, cycles=wave_cycles, phase=1.6, min_val=0.07, max_val=0.95, power=2.6
    )
    foam[:, 0] *= foam_l * 0.24
    foam[:, 1] *= foam_r * 0.24

    # Secondary gentle counter-wave for organic complexity
    sub_cycles = max(1, wave_cycles + 1)
    counter = periodic_stereo_noise(
        n_samples, sample_rate, rng, slope=0.55, f_lo=220.0, f_hi=1500.0, correlation=0.2
    )
    c_l = periodic_lfo(n_samples, cycles=sub_cycles, phase=2.4, min_val=0.05, max_val=0.22, power=1.8)
    c_r = periodic_lfo(n_samples, cycles=sub_cycles, phase=3.1, min_val=0.05, max_val=0.22, power=1.8)
    counter[:, 0] *= c_l
    counter[:, 1] *= c_r

    # Hint of deep tonal sea-horizon resonance tied to root_hz
    horizon = periodic_harmonic_pad(
        n_samples, sample_rate, [root_hz, root_hz * 1.5], [0.06, 0.035], rng, chorus_cycles=1, stereo_spread=0.8
    )

    mix = undertow + body + foam + counter + horizon
    return circular_convolve_reverb(
        mix, sample_rate, rng, rt60=2.1, damping_hz=2400.0, predelay_ms=20.0, wet=0.28
    )


def _synth_tense_sub(
    n_samples: int,
    sample_rate: int,
    root_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Dark documentary sub-bass tension pulse with ominous tritone/minor-2nd overtones."""
    duration = n_samples / sample_rate
    t = np.arange(n_samples, dtype=np.float64) / sample_rate

    # Keep fundamental firmly in sub-bass range (36 - 75 Hz)
    sub_hz = root_hz
    while sub_hz > 75.0:
        sub_hz *= 0.5
    while sub_hz < 36.0:
        sub_hz *= 2.0

    f1 = quantize_hz(sub_hz, duration)
    f2 = quantize_hz(sub_hz * 2.0, duration)
    f3 = quantize_hz(sub_hz * 3.0, duration)

    # Slow documentary tension pulse
    pulse_cycles = max(2, round(duration / 2.5))
    pulse = periodic_lfo(n_samples, cycles=pulse_cycles, phase=0.0, min_val=0.52, max_val=1.0, power=1.6)
    sub_mono = (
        0.58 * np.sin(2.0 * np.pi * f1 * t)
        + 0.24 * np.sin(2.0 * np.pi * f2 * t + 0.4)
        + 0.08 * np.sin(2.0 * np.pi * f3 * t + 1.1)
    ) * pulse
    # Gentle warm saturation on the sub
    sub_mono = np.tanh(sub_mono * 1.15)
    sub_stereo = np.stack([sub_mono, sub_mono], axis=-1)

    # Ominous tension halo (minor second + tritone + octave)
    halo_freqs = [
        sub_hz * 2.0 * MODAL_RATIOS["minor_second"],
        sub_hz * 2.0 * MODAL_RATIOS["tritone"],
        sub_hz * 4.0,
        sub_hz * 4.0 * MODAL_RATIOS["minor_sixth"],
    ]
    halo_amps = [0.11, 0.14, 0.10, 0.07]
    halo = periodic_harmonic_pad(
        n_samples, sample_rate, halo_freqs, halo_amps, rng, chorus_cycles=2, stereo_spread=0.85
    )
    halo_lfo = periodic_lfo(
        n_samples, cycles=max(1, round(duration / 5.0)), phase=1.2, min_val=0.3, max_val=1.0, power=1.7
    )
    halo *= halo_lfo[:, None]

    # Dark bowed/metallic air friction
    friction = periodic_stereo_noise(
        n_samples, sample_rate, rng, slope=0.55, f_lo=420.0, f_hi=1750.0, correlation=0.22, rolloff_order=3.0
    ) * 0.085

    mix = sub_stereo * 0.72 + halo + friction
    return circular_convolve_reverb(
        mix, sample_rate, rng, rt60=2.6, damping_hz=1550.0, predelay_ms=18.0, wet=0.34
    )


def _synth_ancient_ruins(
    n_samples: int,
    sample_rate: int,
    root_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Eerie resonant stone-corridor air with sparse drifting harmonic overtone blooms."""
    duration = n_samples / sample_rate

    # Modal resonant air bands tuned to Phrygian ancient intervals
    modal_intervals = [
        MODAL_RATIOS["octave"],
        MODAL_RATIOS["octave"] * MODAL_RATIOS["minor_second"],
        MODAL_RATIOS["octave"] * MODAL_RATIOS["fourth"],
        MODAL_RATIOS["octave"] * MODAL_RATIOS["fifth"],
        MODAL_RATIOS["double_octave"],
    ]
    corridor = np.zeros((n_samples, 2), dtype=np.float64)
    for idx, ratio in enumerate(modal_intervals):
        center = float(np.clip(root_hz * ratio * 2.0, 140.0, 2600.0))
        band = periodic_stereo_noise(
            n_samples,
            sample_rate,
            rng,
            slope=0.5,
            f_lo=center * 0.86,
            f_hi=center * 1.16,
            correlation=0.25,
            rolloff_order=4.0,
        )
        cyc = max(1, round(duration / (4.2 + idx * 1.1)))
        env_l = periodic_lfo(n_samples, cycles=cyc, phase=idx * 1.1, min_val=0.25, max_val=1.0, power=1.6)
        env_r = periodic_lfo(n_samples, cycles=cyc, phase=idx * 1.1 + 1.5, min_val=0.25, max_val=1.0, power=1.6)
        weight = 0.14 / (1.0 + 0.18 * idx)
        corridor[:, 0] += band[:, 0] * env_l * weight
        corridor[:, 1] += band[:, 1] * env_r * weight

    # Low stone-chamber draft
    draft = periodic_stereo_noise(
        n_samples, sample_rate, rng, slope=0.95, f_lo=35.0, f_hi=170.0, correlation=0.45
    ) * 0.24

    # Sparse circularly-wrapped crystalline harmonic overtone swells
    blooms = np.zeros((n_samples, 2), dtype=np.float64)
    n_blooms = max(4, int(duration * 0.65))
    overtone_ratios = [2.0, 3.0, 4.0, 4.5, 6.0, 2.0 * MODAL_RATIOS["minor_sixth"]]
    for _ in range(n_blooms):
        ev_hi = min(3.8, max(0.45, duration * 0.55))
        ev_lo = min(1.6, ev_hi * 0.55)
        ev_dur = float(rng.uniform(ev_lo, ev_hi))
        ev_len = max(256, int(sample_rate * ev_dur))
        t_ev = np.arange(ev_len, dtype=np.float64) / sample_rate
        # Smooth Hann swell envelope (zero click at both ends)
        env = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(ev_len) / ev_len))
        ratio = float(overtone_ratios[int(rng.integers(0, len(overtone_ratios)))])
        f_tone = root_hz * ratio * 2.0
        tone = (
            np.sin(2.0 * np.pi * f_tone * t_ev)
            + 0.35 * np.sin(2.0 * np.pi * (f_tone * 1.003) * t_ev + 0.7)
            + 0.18 * np.sin(2.0 * np.pi * (f_tone * 2.0) * t_ev + 1.3)
        ) * env * float(rng.uniform(0.08, 0.16))
        pan = float(rng.uniform(-0.85, 0.85))
        pan_angle = (pan + 1.0) * (np.pi * 0.25)
        ev_stereo = np.stack([tone * np.cos(pan_angle), tone * np.sin(pan_angle)], axis=-1)
        start = int(rng.integers(0, n_samples))
        circular_add_event(blooms, start, ev_stereo)

    # Quiet root anchor drone
    anchor = periodic_harmonic_pad(
        n_samples, sample_rate, [root_hz, root_hz * MODAL_RATIOS["fifth"]], [0.16, 0.09], rng, chorus_cycles=1, stereo_spread=0.6
    )

    mix = corridor + draft + blooms + anchor
    return circular_convolve_reverb(
        mix, sample_rate, rng, rt60=4.8, damping_hz=3000.0, predelay_ms=32.0, wet=0.60
    )


PRESETS: dict[str, AtmospherePreset] = {
    "cathedral-stone": AtmospherePreset(
        name="cathedral-stone",
        title="Cathedral Stone",
        tagline="Shimmering modal fifths & cavernous nave reverb",
        description=(
            "Loop-locked just-intonation fifths, octaves, and airy stone-nave acoustics "
            "wrapped in a 4.2s circular cathedral reverb."
        ),
        default_key="D2",
        default_darkness=0.42,
        default_width=1.15,
        target_rms_dbfs=-18.0,
        accent_color="#7EB8FF",
        secondary_color="#C9A0FF",
        synth=_synth_cathedral_stone,
    ),
    "desert-wind": AtmospherePreset(
        name="desert-wind",
        title="Desert Wind",
        tagline="Modulated bandpass sand & sweeping dune gusts",
        description=(
            "Multi-band stereo-sweeping desert winds with deep dune rumble, resonant "
            "canyon whistles, and drifting fine sand texture."
        ),
        default_key="E2",
        default_darkness=0.48,
        default_width=1.25,
        target_rms_dbfs=-18.5,
        accent_color="#F2B463",
        secondary_color="#E87A4F",
        synth=_synth_desert_wind,
    ),
    "candlelit-library": AtmospherePreset(
        name="candlelit-library",
        title="Candlelit Library",
        tagline="Warm wood-paneled room tone & distant hearth crackle",
        description=(
            "Intimate historical study room tone layered with gentle ember rumble and "
            "circularly wrapped soft fireplace crackles."
        ),
        default_key="C2",
        default_darkness=0.62,
        default_width=0.90,
        target_rms_dbfs=-19.0,
        accent_color="#F59E56",
        secondary_color="#D96B43",
        synth=_synth_candlelit_library,
    ),
    "ocean-swell": AtmospherePreset(
        name="ocean-swell",
        title="Ocean Swell",
        tagline="Slowly surging pink-noise surf & coastal undertow",
        description=(
            "Stereo-offset rolling ocean waves with deep undertow, surging surf body, "
            "and trailing foaming crests across a wide coastal horizon."
        ),
        default_key="G1",
        default_darkness=0.50,
        default_width=1.30,
        target_rms_dbfs=-18.0,
        accent_color="#4FD1C5",
        secondary_color="#38A3E0",
        synth=_synth_ocean_swell,
    ),
    "tense-sub": AtmospherePreset(
        name="tense-sub",
        title="Tense Sub",
        tagline="Dark documentary sub-bass tension pulse",
        description=(
            "Mono-locked brooding sub-bass pulse with subtle warm saturation, ominous "
            "tritone/minor-second halo, and dark chamber reflections."
        ),
        default_key="C1",
        default_darkness=0.68,
        default_width=1.05,
        target_rms_dbfs=-17.0,
        accent_color="#F05A78",
        secondary_color="#A855F7",
        synth=_synth_tense_sub,
    ),
    "ancient-ruins": AtmospherePreset(
        name="ancient-ruins",
        title="Ancient Ruins",
        tagline="Eerie resonant air & sparse harmonic overtones",
        description=(
            "Phrygian stone-corridor modal resonances and sparse crystalline overtone "
            "swells drifting inside a 4.8s circular stone-vault reverb."
        ),
        default_key="A1",
        default_darkness=0.45,
        default_width=1.20,
        target_rms_dbfs=-18.5,
        accent_color="#9AE68C",
        secondary_color="#53C7B8",
        synth=_synth_ancient_ruins,
    ),
}


def list_presets() -> list[AtmospherePreset]:
    """Return all atmosphere presets in canonical display order."""
    return list(PRESETS.values())


def get_preset(name: str) -> AtmospherePreset:
    """Look up an atmosphere preset by name (case-insensitive)."""
    key = name.strip().lower()
    if key not in PRESETS:
        valid = ", ".join(PRESETS.keys())
        raise KeyError(f"Unknown preset '{name}'. Available presets: {valid}")
    return PRESETS[key]


def resolve_root_hz(key: str | None, preset: AtmospherePreset) -> float:
    """Resolve root pitch in Hz from user key override or preset default."""
    return note_to_hz(key if key else preset.default_key)
