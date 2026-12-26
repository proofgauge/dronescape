"""Integration tests for the local dark-mode dronescape studio HTTP server."""

from __future__ import annotations

import base64
import json
import threading
import urllib.error
import urllib.request

import pytest

from dronescape.studio import create_studio_server


@pytest.fixture()
def studio_url() -> str:
    server = create_studio_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_studio_root_and_presets(studio_url: str) -> None:
    with urllib.request.urlopen(f"{studio_url}/") as resp:
        assert resp.status == 200
        html = resp.read().decode("utf-8")
        assert "DRONESCAPE STUDIO" in html
        assert "<audio" in html

    with urllib.request.urlopen(f"{studio_url}/api/presets") as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert len(data["presets"]) == 6
        assert "D2" in data["keys"]


def test_studio_render_and_analyze(studio_url: str) -> None:
    qs = "preset=ocean-swell&duration=1.5&key=G1&darkness=0.5&width=1.2&seed=42&sample_rate=24000"
    with urllib.request.urlopen(f"{studio_url}/api/render?{qs}&download=1") as resp:
        assert resp.status == 200
        assert resp.headers.get("Content-Type") == "audio/wav"
        assert resp.headers.get("X-Dronescape-Seamless") == "true"
        assert "attachment;" in (resp.headers.get("Content-Disposition") or "")
        wav_data = resp.read()
        assert wav_data[:4] == b"RIFF"

    with urllib.request.urlopen(f"{studio_url}/api/analyze?{qs}") as resp:
        assert resp.status == 200
        payload = json.loads(resp.read().decode("utf-8"))
        assert payload["telemetry"]["continuity"]["is_seamless"] is True
        png = base64.b64decode(payload["spectrum_png_base64"])
        assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_studio_error_handling(studio_url: str) -> None:
    with pytest.raises(urllib.error.HTTPError) as exc_bad:
        urllib.request.urlopen(f"{studio_url}/api/render?preset=invalid-name")
    with exc_bad.value as response:
        assert response.code == 400

    with pytest.raises(urllib.error.HTTPError) as exc_404:
        urllib.request.urlopen(f"{studio_url}/api/does-not-exist")
    with exc_404.value as response:
        assert response.code == 404
