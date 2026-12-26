"""Compare disk and memory WAV output against signed little-endian PCM."""

import wave

import numpy as np
import pytest

from dronescape.export import encode_wav_bytes, write_wav


def _save(path, samples, depth, rate=44100):
    return write_wav(path, samples, sample_rate=rate, bit_depth=depth)


@pytest.mark.parametrize("depth", [16, 24])
def test_wave_payload_across_blocks(tmp_path, depth):
    samples = np.tile([[0.0, -2.0], [2.0, -0.75], [0.5, -0.5]], (12001, 1))[:, ::-1]
    path = _save(tmp_path / "long.wav", samples, depth)
    assert path.read_bytes() == encode_wav_bytes(samples, sample_rate=44100, bit_depth=depth)
    with wave.open(str(path), "rb") as wav:
        assert wav.getparams()[:4] == (2, depth // 8, 44100, len(samples))
        scale = (1 << (depth - 1)) - 1
        frame = b"".join(
            round(min(1.0, max(-1.0, float(value))) * scale).to_bytes(
                depth // 8, "little", signed=True
            )
            for value in samples[:3].flat
        )
        assert wav.readframes(len(samples)) == frame * 12001


@pytest.mark.parametrize("rate", [0, -1, 2**32])
def test_invalid_rate_preserves_file(tmp_path, rate):
    path = tmp_path / "original.wav"
    path.write_bytes(b"previous")
    with pytest.raises(ValueError, match="sample_rate"):
        _save(path, np.zeros((2, 2)), 16, rate)
    assert path.read_bytes() == b"previous"


def test_invalid_late_block_keeps_previous_audio(tmp_path):
    path = tmp_path / "original.wav"
    path.write_bytes(b"previous")
    samples = np.zeros((40000, 2))
    samples[-1, 0] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        write_wav(path, samples)
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]
