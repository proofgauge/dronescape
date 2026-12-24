"""Unit tests for WAV/MP3/OGG/FLAC exports, CLI commands, and visual asset generation."""

from __future__ import annotations

import json
import shutil
import wave
from pathlib import Path

import pytest
from PIL import Image

from dronescape.cli import main as cli_main
from dronescape.engine import DroneConfig, generate_drone
from dronescape.export import export_audio, render_to_file
from dronescape.visuals import render_demo_gif, render_proof_sheet, render_single_spectrum_png


def test_wav_16bit_and_24bit_export(tmp_path: Path) -> None:
    cfg = DroneConfig(preset="cathedral-stone", duration=1.5, seed=42, sample_rate=48000)
    res, wav16 = render_to_file(cfg, tmp_path / "out16.wav", bit_depth=16)
    assert wav16.exists()
    with wave.open(str(wav16), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 48000
        assert wf.getnframes() == res.audio.shape[0]

    wav24 = export_audio(res, tmp_path / "out24.wav", bit_depth=24)
    with wave.open(str(wav24), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 3
        assert wf.getframerate() == 48000


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")
@pytest.mark.parametrize("ext", ["mp3", "ogg", "flac"])
def test_ffmpeg_exports(tmp_path: Path, ext: str) -> None:
    res = generate_drone(DroneConfig(preset="desert-wind", duration=1.5, seed=11, sample_rate=48000))
    out = export_audio(res, tmp_path / f"desert.{ext}")
    assert out.exists()
    assert out.stat().st_size > 2048


def test_cli_presets_json(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli_main(["presets", "--json"])
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data) == 6
    assert {item["name"] for item in data} >= {"cathedral-stone", "tense-sub", "ancient-ruins"}


def test_cli_render_and_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_wav = tmp_path / "ruins.wav"
    code = cli_main(
        [
            "render",
            "ancient-ruins",
            "-o",
            str(out_wav),
            "-d",
            "1.5",
            "--sample-rate",
            "24000",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert out_wav.exists()
    assert payload["preset"] == "ancient-ruins"
    assert payload["continuity"]["is_seamless"] is True

    code2 = cli_main(["verify", "candlelit-library", "-d", "1.5", "--json"])
    assert code2 == 0
    ver = json.loads(capsys.readouterr().out)
    assert ver[0]["continuity"]["is_seamless"] is True


def test_visual_single_spectrum_and_proof_sheet_and_gif(tmp_path: Path) -> None:
    res = generate_drone(DroneConfig(preset="tense-sub", duration=1.5, seed=42, sample_rate=24000))
    png_bytes = render_single_spectrum_png(res)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    sheet_path, results = render_proof_sheet(
        tmp_path / "proof.png", duration=1.5, seed=42, sample_rate=24000
    )
    assert len(results) == 6
    with Image.open(sheet_path) as im:
        assert im.size == (2400, 1420)

    gif_path = render_demo_gif(
        tmp_path / "demo.gif", duration=1.5, seed=42, sample_rate=24000, frames_per_preset=2
    )
    assert gif_path.exists()
    with Image.open(gif_path) as im:
        assert getattr(im, "is_animated", False) is True
        assert getattr(im, "n_frames", 0) == 8
