"""dronescape — Seamless loopable ambient drones & historical atmosphere beds."""

from dronescape.dsp import LoopContinuityReport, measure_loop_continuity
from dronescape.engine import DroneConfig, DroneResult, generate_drone
from dronescape.export import (
    SUPPORTED_FORMATS,
    encode_wav_bytes,
    export_audio,
    render_to_file,
    write_wav,
)
from dronescape.music import COMMON_KEYS, MODAL_RATIOS, note_to_hz, note_to_midi
from dronescape.presets import PRESETS, AtmospherePreset, get_preset, list_presets
from dronescape.visuals import render_demo_gif, render_proof_sheet, render_single_spectrum_png

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AtmospherePreset",
    "COMMON_KEYS",
    "DroneConfig",
    "DroneResult",
    "LoopContinuityReport",
    "MODAL_RATIOS",
    "PRESETS",
    "SUPPORTED_FORMATS",
    "encode_wav_bytes",
    "export_audio",
    "generate_drone",
    "get_preset",
    "list_presets",
    "measure_loop_continuity",
    "note_to_hz",
    "note_to_midi",
    "render_demo_gif",
    "render_proof_sheet",
    "render_single_spectrum_png",
    "render_to_file",
    "write_wav",
]
