"""Unit tests for musical pitch parsing and loop frequency quantization."""

from __future__ import annotations

import pytest

from dronescape.music import (
    COMMON_KEYS,
    midi_to_hz,
    note_to_hz,
    note_to_midi,
    quantize_freq_to_loop,
)


def test_a4_is_440hz() -> None:
    assert note_to_midi("A4") == 69
    assert note_to_hz("A4") == pytest.approx(440.0, rel=1e-6)


@pytest.mark.parametrize(
    ("note", "expected_midi"),
    [
        ("C1", 24),
        ("D2", 38),
        ("F#1", 30),
        ("Bb2", 46),
        ("eb2", 39),
        ("G3", 55),
    ],
)
def test_note_to_midi_variants(note: str, expected_midi: int) -> None:
    assert note_to_midi(note) == expected_midi
    assert note_to_hz(note) == pytest.approx(midi_to_hz(expected_midi), rel=1e-6)


@pytest.mark.parametrize("bad", ["", "H2", "C", "D##2", "C99", "440Hz"])
def test_invalid_note_raises(bad: str) -> None:
    with pytest.raises(ValueError):
        note_to_midi(bad)


def test_common_keys_all_valid() -> None:
    assert len(COMMON_KEYS) >= 12
    for key in COMMON_KEYS:
        hz = note_to_hz(key)
        assert 20.0 < hz < 500.0


def test_quantize_freq_to_loop_is_exact_integer_cycles() -> None:
    duration = 8.0
    q = quantize_freq_to_loop(73.416, duration)
    cycles = q * duration
    assert abs(cycles - round(cycles)) < 1e-9
    assert abs(q - 73.416) <= 0.5 / duration + 1e-9
