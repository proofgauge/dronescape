"""Audio file export: pure-Python WAV writer + FFmpeg MP3/OGG/FLAC encoding."""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from dronescape._output import staged_output
from dronescape.engine import DroneConfig, DroneResult, generate_drone

SUPPORTED_FORMATS: tuple[str, ...] = ("wav", "mp3", "ogg", "flac")


def encode_wav_bytes(
    audio: np.ndarray,
    sample_rate: int = 48000,
    bit_depth: int = 16,
) -> bytes:
    """Encode stereo float64 audio in [-1.0, 1.0] to PCM WAV bytes (16-bit or 24-bit)."""
    if audio.ndim != 2 or audio.shape[1] != 2:
        raise ValueError(f"Expected stereo audio with shape (N, 2), got {audio.shape}")
    if bit_depth not in (16, 24):
        raise ValueError(f"bit_depth must be 16 or 24, got {bit_depth}")

    clipped = np.clip(audio, -1.0, 1.0)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(bit_depth // 8)
        wf.setframerate(sample_rate)
        if bit_depth == 16:
            pcm = np.round(clipped * 32767.0).astype("<i2")
            wf.writeframes(pcm.tobytes())
        else:
            # 24-bit signed little-endian PCM
            scaled = np.round(clipped * 8388607.0).astype("<i4")
            raw = scaled.view(np.uint8).reshape(-1, 4)[:, :3]
            wf.writeframes(raw.tobytes())
    return buf.getvalue()


def write_wav(
    path: str | Path,
    audio: np.ndarray,
    sample_rate: int = 48000,
    bit_depth: int = 16,
) -> Path:
    """Write stereo audio directly to a PCM WAV file."""
    final = Path(path)
    with staged_output(final) as out_path:
        out_path.write_bytes(encode_wav_bytes(audio, sample_rate=sample_rate, bit_depth=bit_depth))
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
