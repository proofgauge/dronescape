"""Local dark-mode Web UI ('dronescape studio') for interactive ambient drone design."""

from __future__ import annotations

import base64
import json
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from dronescape.engine import DroneConfig, generate_drone
from dronescape.export import encode_wav_bytes
from dronescape.music import COMMON_KEYS
from dronescape.presets import list_presets
from dronescape.visuals import render_single_spectrum_png

_STUDIO_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>dronescape studio</title>
  <style>
    :root {
      --bg: #0a0d14;
      --panel: #121723;
      --panel-2: #0d121c;
      --border: #232d42;
      --text: #eef2fa;
      --muted: #93a1be;
      --accent: #7eb8ff;
      --ok: #73e8a5;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    header {
      padding: 18px 28px;
      background: #0e131f;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }
    header h1 {
      margin: 0;
      font-size: 20px;
      letter-spacing: 0.04em;
    }
    header .sub {
      color: var(--muted);
      font-size: 13px;
    }
    .badge {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      padding: 6px 12px;
      border-radius: 999px;
      border: 1px solid #2b4a3e;
      background: rgba(115, 232, 165, 0.10);
      color: var(--ok);
    }
    main {
      max-width: 1240px;
      margin: 22px auto;
      padding: 0 22px 36px;
      display: grid;
      grid-template-columns: 360px 1fr;
      gap: 22px;
    }
    @media (max-width: 920px) {
      main { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px;
    }
    .card h2 {
      margin: 0 0 12px;
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
    }
    .preset-grid {
      display: grid;
      grid-template-columns: 1fr;
      gap: 8px;
      margin-bottom: 18px;
    }
    .preset-btn {
      text-align: left;
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-left: 4px solid var(--accent);
      border-radius: 10px;
      padding: 10px 12px;
      color: var(--text);
      cursor: pointer;
      transition: transform 0.08s ease, border-color 0.15s ease, background 0.15s ease;
    }
    .preset-btn:hover { background: #161d2d; }
    .preset-btn.active {
      background: #182236;
      border-color: var(--accent);
    }
    .preset-btn .title {
      font-weight: 600;
      font-size: 14px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .preset-btn .tag {
      font-size: 12px;
      color: var(--muted);
      margin-top: 2px;
    }
    .control {
      margin-bottom: 14px;
    }
    .control label {
      display: flex;
      justify-content: space-between;
      font-size: 13px;
      color: var(--muted);
      margin-bottom: 5px;
    }
    .control label span.val {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      color: var(--text);
    }
    input[type="range"] {
      width: 100%;
      accent-color: var(--accent);
    }
    select, input[type="number"] {
      width: 100%;
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
      font-size: 13px;
    }
    .row {
      display: flex;
      gap: 8px;
      align-items: center;
    }
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      padding: 10px 16px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: #1b2438;
      color: var(--text);
      font-weight: 600;
      font-size: 13px;
      cursor: pointer;
      text-decoration: none;
    }
    .btn.primary {
      background: #2358a8;
      border-color: #4f8de8;
    }
    .btn.primary:hover { background: #2c68c2; }
    .btn:hover { background: #232f48; }
    .actions {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-top: 14px;
    }
    .preview-wrap {
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .spectrum-img {
      width: 100%;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: #0b0e14;
      display: block;
    }
    audio {
      width: 100%;
      height: 44px;
      border-radius: 10px;
    }
    .telemetry {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
    }
    @media (max-width: 640px) {
      .telemetry { grid-template-columns: repeat(2, 1fr); }
    }
    .metric {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
    }
    .metric .k {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
    }
    .metric .v {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 15px;
      font-weight: 700;
      margin-top: 3px;
    }
    .status {
      font-size: 12px;
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }

:root { color-scheme: dark; }
input:focus-visible, select:focus-visible, textarea:focus-visible,
button:focus-visible, a:focus-visible {
  outline: 3px solid #88dbff;
  outline-offset: 2px;
}
@media (forced-colors: active) {
  :focus-visible { outline-color: Highlight; }
}
</style>
</head>
<body>
  <header>
    <div>
      <h1>DRONESCAPE STUDIO</h1>
      <div class="sub">Seamless Loopable Ambient Drones &amp; Historical Atmosphere Beds · 48 kHz Stereo NumPy DSP</div>
    </div>
    <div class="badge" id="loopBadge">CIRCULAR LOOP READY</div>
  </header>

  <main>
    <section class="card">
      <h2>Atmosphere Presets</h2>
      <div class="preset-grid" id="presetGrid"></div>

      <h2>Parameters</h2>
      <div class="control">
        <label for="duration">Loop Duration <span class="val" id="durVal">8.0 s</span></label>
        <input type="range" id="duration" min="4" max="30" step="1" value="8" />
      </div>
      <div class="control">
        <label for="keySelect">Root Key</label>
        <select id="keySelect"></select>
      </div>
      <div class="control">
        <label for="darkness">Darkness / Warmth <span class="val" id="darkVal">0.42</span></label>
        <input type="range" id="darkness" min="0" max="1" step="0.02" value="0.42" />
      </div>
      <div class="control">
        <label for="width">Stereo Width <span class="val" id="widthVal">1.15</span></label>
        <input type="range" id="width" min="0" max="2" step="0.05" value="1.15" />
      </div>
      <div class="control">
        <label for="seed">Deterministic Seed</label>
        <div class="row">
          <input type="number" id="seed" value="42" min="0" max="999999" />
          <button class="btn" id="randSeed" type="button" title="Randomize seed">Dice</button>
        </div>
      </div>

      <div class="actions">
        <button class="btn primary" id="renderBtn" type="button">Synthesize Loop</button>
        <a class="btn" id="downloadBtn" href="#" download>Download WAV</a>
      </div>
    </section>

    <section class="card preview-wrap">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <h2 style="margin:0;">Live Spectral Evolution &amp; Seamless Loop Playback</h2>
        <span class="status" id="statusText">Initializing...</span>
      </div>

      <audio id="player" controls loop></audio>
      <img id="spectrumImg" class="spectrum-img" alt="Spectral evolution preview" />

      <div class="telemetry">
        <div class="metric"><div class="k">RMS Level</div><div class="v" id="mRms">--</div></div>
        <div class="metric"><div class="k">True Peak</div><div class="v" id="mPeak">--</div></div>
        <div class="metric"><div class="k">Stereo Corr</div><div class="v" id="mCorr">--</div></div>
        <div class="metric"><div class="k">Loop Boundary Δ</div><div class="v" id="mLoop">--</div></div>
      </div>
    </section>
  </main>

  <script>
    const state = {
      presets: [],
      preset: "cathedral-stone",
    };

    const byId = (id) => document.getElementById(id);

    function queryString(extra) {
      const params = new URLSearchParams(Object.assign({
        preset: state.preset,
        duration: byId("duration").value,
        key: byId("keySelect").value,
        darkness: byId("darkness").value,
        width: byId("width").value,
        seed: byId("seed").value,
      }, extra || {}));
      return params.toString();
    }

    function updateDownloadLink() {
      const qs = queryString({ download: "1", format: "wav" });
      byId("downloadBtn").href = "/api/render?" + qs;
      byId("downloadBtn").download = "dronescape-" + state.preset + "-" + byId("keySelect").value + "-s" + byId("seed").value + ".wav";
    }

    function selectPreset(name, applyDefaults) {
      state.preset = name;
      const p = state.presets.find((x) => x.name === name);
      if (p && applyDefaults) {
        byId("keySelect").value = p.default_key;
        byId("darkness").value = p.default_darkness;
        byId("darkVal").textContent = Number(p.default_darkness).toFixed(2);
        byId("width").value = p.default_width;
        byId("widthVal").textContent = Number(p.default_width).toFixed(2);
      }
      document.querySelectorAll(".preset-btn").forEach((el) => {
        el.classList.toggle("active", el.dataset.name === name);
      });
      updateDownloadLink();
    }

    async function synthesize() {
      byId("statusText").textContent = "Synthesizing 48 kHz stereo loop...";
      byId("renderBtn").disabled = true;
      try {
        const qs = queryString();
        const res = await fetch("/api/analyze?" + qs);
        if (!res.ok) throw new Error("Render failed: " + res.status);
        const data = await res.json();
        byId("spectrumImg").src = "data:image/png;base64," + data.spectrum_png_base64;
        byId("player").src = "/api/render?" + qs + "&_t=" + Date.now();
        const t = data.telemetry;
        byId("mRms").textContent = t.rms_dbfs.toFixed(1) + " dBFS";
        byId("mPeak").textContent = t.peak_dbfs.toFixed(1) + " dBFS";
        byId("mCorr").textContent = (t.stereo_correlation >= 0 ? "+" : "") + t.stereo_correlation.toFixed(2);
        byId("mLoop").textContent = t.continuity.boundary_jump_db.toFixed(1) + " dB";
        byId("mLoop").style.color = t.continuity.is_seamless ? "#73e8a5" : "#f87171";
        byId("loopBadge").textContent = t.continuity.is_seamless
          ? ("SEAMLESS VERIFIED (" + t.continuity.boundary_jump_db.toFixed(1) + " dB)")
          : "LOOP WARNING";
        byId("statusText").textContent = "Ready · " + t.preset + " (" + t.key + ", " + t.duration.toFixed(1) + "s, seed " + t.seed + ")";
        updateDownloadLink();
      } catch (err) {
        byId("statusText").textContent = String(err);
      } finally {
        byId("renderBtn").disabled = false;
      }
    }

    async function init() {
      const res = await fetch("/api/presets");
      const data = await res.json();
      state.presets = data.presets;
      const keySel = byId("keySelect");
      data.keys.forEach((k) => {
        const opt = document.createElement("option");
        opt.value = k;
        opt.textContent = k;
        keySel.appendChild(opt);
      });

      const grid = byId("presetGrid");
      state.presets.forEach((p) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "preset-btn";
        btn.dataset.name = p.name;
        btn.style.borderLeftColor = p.accent_color;
        btn.innerHTML = '<div class="title"><span>' + p.title + '</span><span style="font-family:monospace;font-size:11px;color:' + p.accent_color + '">' + p.default_key + '</span></div><div class="tag">' + p.tagline + '</div>';
        btn.addEventListener("click", () => {
          selectPreset(p.name, true);
          synthesize();
        });
        grid.appendChild(btn);
      });

      byId("duration").addEventListener("input", () => {
        byId("durVal").textContent = Number(byId("duration").value).toFixed(1) + " s";
        updateDownloadLink();
      });
      byId("darkness").addEventListener("input", () => {
        byId("darkVal").textContent = Number(byId("darkness").value).toFixed(2);
        updateDownloadLink();
      });
      byId("width").addEventListener("input", () => {
        byId("widthVal").textContent = Number(byId("width").value).toFixed(2);
        updateDownloadLink();
      });
      byId("keySelect").addEventListener("change", updateDownloadLink);
      byId("seed").addEventListener("change", updateDownloadLink);
      byId("randSeed").addEventListener("click", () => {
        byId("seed").value = String(Math.floor(Math.random() * 99999) + 1);
        synthesize();
      });
      byId("renderBtn").addEventListener("click", synthesize);

      selectPreset(state.presets[0].name, true);
      synthesize();
    }

    init();
  </script>
</body>
</html>
"""


def _parse_config_from_query(qs: dict[str, list[str]]) -> DroneConfig:
    def _first(name: str, default: str | None = None) -> str | None:
        vals = qs.get(name)
        return vals[0] if vals else default

    preset = _first("preset", "cathedral-stone") or "cathedral-stone"
    duration = float(_first("duration", "8.0") or "8.0")
    key = _first("key")
    dark_str = _first("darkness")
    width_str = _first("width")
    seed = int(_first("seed", "42") or "42")
    sr = int(_first("sample_rate", "48000") or "48000")

    return DroneConfig(
        preset=preset,
        duration=min(max(duration, 1.0), 60.0),
        key=key if key else None,
        darkness=float(dark_str) if dark_str is not None and dark_str != "" else None,
        width=float(width_str) if width_str is not None and width_str != "" else None,
        seed=seed,
        sample_rate=sr,
    )


class _StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(
        self,
        data: bytes,
        content_type: str,
        status: int = HTTPStatus.OK,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self._send_bytes(raw, "application/json; charset=utf-8", status=status)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path in ("/", "/index.html"):
            self._send_bytes(_STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return

        if parsed.path == "/api/presets":
            self._send_json(
                {
                    "presets": [p.to_metadata() for p in list_presets()],
                    "keys": list(COMMON_KEYS),
                }
            )
            return

        if parsed.path == "/api/render":
            try:
                cfg = _parse_config_from_query(qs)
                res = generate_drone(cfg)
                wav_bytes = encode_wav_bytes(res.audio, sample_rate=res.sample_rate, bit_depth=16)
                headers: dict[str, str] = {
                    "X-Dronescape-Loop-Jump-DB": f"{res.continuity.boundary_jump_db:.2f}",
                    "X-Dronescape-Seamless": "true" if res.continuity.is_seamless else "false",
                }
                if qs.get("download", ["0"])[0] == "1":
                    fname = f"dronescape-{res.preset.name}-{res.key}-s{res.seed}.wav"
                    headers["Content-Disposition"] = f'attachment; filename="{fname}"'
                self._send_bytes(wav_bytes, "audio/wav", extra_headers=headers)
            except (KeyError, ValueError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/analyze":
            try:
                cfg = _parse_config_from_query(qs)
                res = generate_drone(cfg)
                png_bytes = render_single_spectrum_png(res)
                self._send_json(
                    {
                        "telemetry": res.telemetry_dict(),
                        "spectrum_png_base64": base64.b64encode(png_bytes).decode("ascii"),
                    }
                )
            except (KeyError, ValueError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)


def create_studio_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer for dronescape studio."""
    return ThreadingHTTPServer((host, port), _StudioHandler)


def run_studio(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    """Launch the local dark-mode dronescape studio HTTP server."""
    server = create_studio_server(host=host, port=port)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"dronescape studio running at {url}  (Press Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dronescape studio.")
    finally:
        server.server_close()
