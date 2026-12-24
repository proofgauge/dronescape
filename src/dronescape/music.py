"""Musical pitch, note parsing, and modal interval utilities."""

from __future__ import annotations

import re

_NOTE_SEMITONES: dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

_NOTE_RE = re.compile(r"^\s*([A-Ga-g])([#b]?)(-?\d)\s*$")

# Just-intonation / acoustic ratios for rich beating-free ambient intervals
MODAL_RATIOS: dict[str, float] = {
    "unison": 1.0,
    "sub_octave": 0.5,
    "minor_second": 16.0 / 15.0,
    "major_second": 9.0 / 8.0,
    "minor_third": 6.0 / 5.0,
    "major_third": 5.0 / 4.0,
    "fourth": 4.0 / 3.0,
    "tritone": 45.0 / 32.0,
    "fifth": 3.0 / 2.0,
    "minor_sixth": 8.0 / 5.0,
    "major_sixth": 5.0 / 3.0,
    "minor_seventh": 16.0 / 9.0,
    "octave": 2.0,
    "ninth": 9.0 / 4.0,
    "twelfth": 3.0,
    "double_octave": 4.0,
}

COMMON_KEYS: tuple[str, ...] = (
    "C1", "D1", "E1", "F1", "G1", "A1", "B1",
    "C2", "C#2", "D2", "Eb2", "E2", "F2", "F#2", "G2", "Ab2", "A2", "Bb2", "B2",
    "C3", "D3", "E3", "F3", "G3", "A3",
)


def note_to_midi(note: str) -> int:
    """Parse a pitch name like 'D2', 'F#1', 'Bb2' into a MIDI note number."""
    match = _NOTE_RE.match(note)
    if not match:
        raise ValueError(
            f"Invalid note '{note}'. Expected format like 'D2', 'F#1', or 'Bb2'."
        )
    letter, accidental, octave_str = match.groups()
    semitone = _NOTE_SEMITONES[letter.upper()]
    if accidental == "#":
        semitone += 1
    elif accidental == "b":
        semitone -= 1
    octave = int(octave_str)
    midi = (octave + 1) * 12 + semitone
    if not (0 <= midi <= 127):
        raise ValueError(f"Note '{note}' maps to out-of-range MIDI number {midi}.")
    return midi


def midi_to_hz(midi: float, a4_hz: float = 440.0) -> float:
    """Convert a MIDI note number to frequency in Hz."""
    return float(a4_hz * (2.0 ** ((midi - 69.0) / 12.0)))


def note_to_hz(note: str, a4_hz: float = 440.0) -> float:
    """Convert a pitch name (e.g. 'D2') directly to Hz."""
    return midi_to_hz(note_to_midi(note), a4_hz=a4_hz)


def quantize_freq_to_loop(freq_hz: float, duration_s: float) -> float:
    """Snap a frequency to the nearest exact integer cycle count over duration_s.

    Guarantees mathematically exact phase continuity across the loop boundary
    while keeping pitch error below 1 / (2 * duration_s) Hz (e.g. <= 0.05 Hz at 10s).
    """
    cycles = max(1, round(freq_hz * duration_s))
    return cycles / duration_s
