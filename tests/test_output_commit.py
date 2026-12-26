"""Verify the publication boundary without requiring an encoder binary."""

import pytest

from dronescape._output import staged_output


def test_interrupted_export_preserves_existing_result(tmp_path):
    out = tmp_path / "見本 1.wav"
    out.write_bytes(b"approved")
    with pytest.raises(OSError, match="encoder interrupted"), staged_output(out) as stage:
        assert stage.name == out.name and stage != out
        stage.write_bytes(b"incomplete")
        assert out.read_bytes() == b"approved"
        raise OSError("encoder interrupted")
    assert out.read_bytes() == b"approved"
    assert list(tmp_path.iterdir()) == [out]


def test_empty_export_is_not_a_delivery(tmp_path):
    out = tmp_path / "out.wav"
    with pytest.raises(RuntimeError, match="No data"), staged_output(out) as stage:
        stage.touch()
    assert not list(tmp_path.iterdir())


def test_replace_only_on_success(tmp_path):
    out = tmp_path / "sub" / "result.wav"
    with staged_output(out) as stage:
        stage.write_bytes(b"first")
        assert not out.exists()
    with staged_output(out) as stage:
        stage.write_bytes(b"second")
        assert out.read_bytes() == b"first"
    assert out.read_bytes() == b"second"
    assert list(out.parent.iterdir()) == [out]


def test_pcm_write_failure_preserves_old_audio(tmp_path, monkeypatch):
    from pathlib import Path

    import numpy as np

    from dronescape.export import write_wav

    out = tmp_path / "old.wav"
    out.write_bytes(b"original")
    save = Path.write_bytes
    samples = np.zeros((16, 2))

    def interrupt(path, data):
        assert data[:4] == b"RIFF"
        save(path, data[:8])
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_bytes", interrupt)
    with pytest.raises(OSError, match="disk full"):
        write_wav(out, samples)
    assert out.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [out]
