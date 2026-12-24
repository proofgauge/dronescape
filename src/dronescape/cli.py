"""Command-line interface for dronescape."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from dronescape import __version__
from dronescape.engine import DroneConfig, generate_drone
from dronescape.export import SUPPORTED_FORMATS, render_to_file
from dronescape.presets import list_presets
from dronescape.studio import run_studio
from dronescape.visuals import render_demo_gif, render_proof_sheet


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dronescape",
        description="Seamless loopable ambient drones, historical atmosphere beds, and documentary room tones.",
    )
    parser.add_argument("--version", action="version", version=f"dronescape {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # render
    p_render = sub.add_parser("render", help="Generate and export a seamless ambient loop.")
    p_render.add_argument("preset", help="Atmosphere preset name (see 'dronescape presets').")
    p_render.add_argument("-o", "--output", required=True, help="Output audio file path (.wav/.mp3/.ogg/.flac).")
    p_render.add_argument("-d", "--duration", type=float, default=12.0, help="Loop duration in seconds (default: 12.0).")
    p_render.add_argument("-k", "--key", default=None, help="Root note/key, e.g. D2, F#1, Bb2 (default: preset key).")
    p_render.add_argument("--darkness", type=float, default=None, help="Warmth/darkness in [0.0, 1.0].")
    p_render.add_argument("--width", type=float, default=None, help="Stereo width in [0.0, 2.0].")
    p_render.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    p_render.add_argument("--sample-rate", type=int, default=48000, help="Sample rate in Hz (default: 48000).")
    p_render.add_argument("--bit-depth", type=int, choices=[16, 24], default=16, help="WAV bit depth (default: 16).")
    p_render.add_argument("--format", dest="fmt", choices=list(SUPPORTED_FORMATS), default=None, help="Explicit output format.")
    p_render.add_argument("--bitrate", default="256k", help="MP3 bitrate for FFmpeg export (default: 256k).")
    p_render.add_argument("--json", action="store_true", help="Print acoustic telemetry as JSON.")

    # presets
    p_presets = sub.add_parser("presets", help="List available atmosphere presets.")
    p_presets.add_argument("--json", action="store_true", help="Output presets catalog as JSON.")

    # verify
    p_verify = sub.add_parser("verify", help="Verify seamless loop continuity and acoustic metrics for a preset.")
    p_verify.add_argument("preset", help="Preset name or 'all' to verify every preset.")
    p_verify.add_argument("-d", "--duration", type=float, default=8.0, help="Loop duration in seconds (default: 8.0).")
    p_verify.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    p_verify.add_argument("--json", action="store_true", help="Output verification report as JSON.")

    # proof-sheet
    p_proof = sub.add_parser("proof-sheet", help="Render the 6-panel acoustic proof sheet PNG.")
    p_proof.add_argument("-o", "--output", default="docs/proof-sheet.png", help="Output PNG path.")
    p_proof.add_argument("-d", "--duration", type=float, default=8.0, help="Loop duration per panel (default: 8.0).")
    p_proof.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")

    # demo-gif
    p_gif = sub.add_parser("demo-gif", help="Render the animated spectral evolution demo GIF.")
    p_gif.add_argument("-o", "--output", default="docs/demo.gif", help="Output GIF path.")
    p_gif.add_argument("-d", "--duration", type=float, default=6.0, help="Loop duration per preset (default: 6.0).")
    p_gif.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")

    # studio
    p_studio = sub.add_parser("studio", help="Launch the local dark-mode dronescape studio Web UI.")
    p_studio.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    p_studio.add_argument("--port", type=int, default=8765, help="Port number (default: 8765).")
    p_studio.add_argument("--no-browser", action="store_true", help="Do not open a web browser automatically.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "presets":
        items = [p.to_metadata() for p in list_presets()]
        if args.json:
            print(json.dumps(items, indent=2))
        else:
            for p in list_presets():
                print(
                    f"{p.name:18s}  key={p.default_key:3s}  dark={p.default_darkness:.2f}  "
                    f"width={p.default_width:.2f}  | {p.tagline}"
                )
        return 0

    if args.command == "render":
        cfg = DroneConfig(
            preset=args.preset,
            duration=args.duration,
            key=args.key,
            darkness=args.darkness,
            width=args.width,
            seed=args.seed,
            sample_rate=args.sample_rate,
        )
        result, out_path = render_to_file(
            cfg,
            args.output,
            fmt=args.fmt,
            bit_depth=args.bit_depth,
            bitrate=args.bitrate,
        )
        payload = result.telemetry_dict()
        payload["output"] = str(out_path)
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Wrote {out_path} ({result.preset.name}, {result.key}, {result.duration:.2f}s, "
                f"{result.sample_rate} Hz) | RMS {result.rms_dbfs:+.1f} dBFS | "
                f"Peak {result.peak_dbfs:+.1f} dBFS | Loop Δ {result.continuity.boundary_jump_db:.1f} dB "
                f"({'SEAMLESS' if result.continuity.is_seamless else 'WARN'})"
            )
        return 0

    if args.command == "verify":
        names = [p.name for p in list_presets()] if args.preset == "all" else [args.preset]
        reports = []
        all_ok = True
        for name in names:
            res = generate_drone(DroneConfig(preset=name, duration=args.duration, seed=args.seed))
            reports.append(res.telemetry_dict())
            if not res.continuity.is_seamless:
                all_ok = False
        if args.json:
            print(json.dumps(reports, indent=2))
        else:
            for r in reports:
                cont = r["continuity"]
                assert isinstance(cont, dict)
                status = "PASS" if cont["is_seamless"] else "FAIL"
                print(
                    f"[{status}] {str(r['preset']):18s} RMS={r['rms_dbfs']:+5.1f} dB  "
                    f"PEAK={r['peak_dbfs']:+5.1f} dB  CORR={r['stereo_correlation']:+5.2f}  "
                    f"LOOP_Δ={cont['boundary_jump_db']:6.1f} dB"
                )
        return 0 if all_ok else 1

    if args.command == "proof-sheet":
        out, results = render_proof_sheet(args.output, duration=args.duration, seed=args.seed)
        ok = sum(1 for r in results if r.continuity.is_seamless)
        print(f"Wrote acoustic proof sheet: {out} ({ok}/{len(results)} seamless loops verified)")
        return 0

    if args.command == "demo-gif":
        out = render_demo_gif(args.output, duration=args.duration, seed=args.seed)
        print(f"Wrote demo GIF: {out}")
        return 0

    if args.command == "studio":
        run_studio(host=args.host, port=args.port, open_browser=not args.no_browser)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
