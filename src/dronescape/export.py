"""Audio file export: pure-Python WAV writer + FFmpeg MP3/OGG/FLAC encoding."""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import BinaryIO

import numpy as np

from dronescape._output import staged_output
from dronescape.engine import DroneConfig, DroneResult, generate_drone

SUPPORTED_FORMATS: tuple[str, ...] = ("wav", "mp3", "ogg", "flac")


_BLOCK_FRAMES = 16384


def _write_pcm(stream: BinaryIO, audio: np.ndarray, rate: int, depth: int) -> None:
    """Write bounded blocks, including for views with non-contiguous samples."""
    if audio.ndim != 2 or audio.shape[1] != 2:
        raise ValueError(f"Expected stereo audio with shape (N, 2), got {audio.shape}")
    if depth not in (16, 24):
        raise ValueError(f"bit_depth must be 16 or 24, got {depth}")
    width = depth // 8
    if not isinstance(rate, (int, np.integer)) or not 0 < rate <= 0xFFFFFFFF // (2 * width):
        raise ValueError("sample_rate must be a positive integer within WAV limits")
    if audio.shape[0] * (2 * width) > 0xFFFFFFFF - 36:
        raise ValueError("Audio exceeds the 32-bit RIFF size limit. Split the recording.")

    with wave.open(stream, "wb") as wav:
        wav.setparams((2, width, int(rate), len(audio), "NONE", ""))
        for offset in range(0, len(audio), _BLOCK_FRAMES):
            block = audio[offset : offset + _BLOCK_FRAMES]
            if not np.isfinite(block).all():
                raise ValueError(f"Non-finite sample in block starting at frame {offset}")
            clipped = np.clip(block, -1.0, 1.0)
            if depth == 16:
                pcm = np.round(clipped * 32767.0).astype("<i2")
            else:
                scaled = np.round(clipped * 8388607.0).astype("<i4", order="C")
                pcm = scaled.view(np.uint8).reshape(-1, 4)[:, :3]
            wav.writeframesraw(pcm.tobytes())


def encode_wav_bytes(
    audio: np.ndarray,
    sample_rate: int = 48000,
    bit_depth: int = 16,
) -> bytes:
    """Encode stereo float64 audio in [-1.0, 1.0] to PCM WAV bytes (16-bit or 24-bit)."""
    stream = io.BytesIO()
    _write_pcm(stream, audio, sample_rate, bit_depth)
    return stream.getvalue()


def write_wav(
    path: str | Path,
    audio: np.ndarray,
    sample_rate: int = 48000,
    bit_depth: int = 16,
) -> Path:
    """Write stereo audio directly to a PCM WAV file."""
    final = Path(path)
    with staged_output(final) as out_path:
        with out_path.open("wb") as stream:
            _write_pcm(stream, audio, sample_rate, bit_depth)
        return final


def _infer_format(path: Path, explicit_fmt: str | None) -> str:
    fmt = (explicit_fmt or path.suffix.lstrip(".") or "wav").strip().lower()
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported audio format '{fmt}'. Supported: {', '.join(SUPPORTED_FORMATS)}"
        )
    return fmt


def export_audio(
    result: DroneResult,
    output_path: str | Path,
    fmt: str | None = None,
    bit_depth: int = 16,
    bitrate: str = "256k",
) -> Path:
    """Export a DroneResult to WAV, MP3, OGG, or FLAC."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_fmt = _infer_format(out_path, fmt)

    if target_fmt == "wav":
        return write_wav(out_path, result.audio, sample_rate=result.sample_rate, bit_depth=bit_depth)

    final = out_path
    with staged_output(final) as out_path:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError(
                f"FFmpeg is required to export '{target_fmt}' files, but 'ffmpeg' was not found on PATH."
            )

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_wav = Path(tmp.name)

        try:
            write_wav(tmp_wav, result.audio, sample_rate=result.sample_rate, bit_depth=24)
            cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(tmp_wav),
                "-metadata",
                f"title=dronescape: {result.preset.title} ({result.key})",
                "-metadata",
                f"comment=preset={result.preset.name} key={result.key} seed={result.seed}",
            ]
            if target_fmt == "mp3":
                cmd += ["-c:a", "libmp3lame", "-b:a", bitrate]
            elif target_fmt == "ogg":
                cmd += ["-c:a", "libvorbis", "-q:a", "6"]
            elif target_fmt == "flac":
                cmd += ["-c:a", "flac", "-compression_level", "5"]

            cmd.append(str(out_path))
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg failed exporting {target_fmt}: {proc.stderr.strip()}")
        finally:
            tmp_wav.unlink(missing_ok=True)

        return final


def render_to_file(
    config: DroneConfig,
    output_path: str | Path,
    fmt: str | None = None,
    bit_depth: int = 16,
    bitrate: str = "256k",
) -> tuple[DroneResult, Path]:
    """Generate a drone from config and write it directly to disk."""
    result = generate_drone(config)
    written = export_audio(result, output_path, fmt=fmt, bit_depth=bit_depth, bitrate=bitrate)
    return result, written
