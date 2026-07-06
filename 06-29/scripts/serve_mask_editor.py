"""Serve mask_editor_live.html on your local network and receive edits live: every
stroke the iPad sends gets upscaled to native resolution and written straight into
06-29/masks_v1_corrected/ the moment it arrives, with the manifest updated to match.
There is no download/export step in this workflow -- the Mac running this script is
the durable copy, not the browser.

Usage:
    1. Build the editor once (or after changing the mask set):
         python3 06-29/scripts/build_mask_editor.py --out-html 06-29/qc/mask_editor_live.html
    2. Run this server on the same Mac:
         python3 06-29/scripts/serve_mask_editor.py
    3. On your iPad, on the SAME Wi-Fi network, open the URL this prints in Safari.
    4. Watch this terminal -- every save prints a confirmation line. Keep the Mac
       awake and this terminal running for the whole editing session.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import socket
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = REPO_ROOT / "06-25/dataset_review/img"
MASK_DIR = REPO_ROOT / "06-29/masks_v1_corrected"

save_lock = threading.Lock()


def local_ip() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def save_edit(sample_id: str, data_url: str) -> tuple[int, int]:
    image_path = IMAGE_DIR / f"{sample_id}__fulloct.jpg"
    if not image_path.exists():
        raise FileNotFoundError(f"no OCT image for sample_id {sample_id!r}")

    png_bytes = base64.b64decode(data_url.split(",", 1)[-1])
    mask = Image.open(io.BytesIO(png_bytes)).convert("L")
    target_size = Image.open(image_path).size
    if mask.size != target_size:
        mask = mask.resize(target_size, Image.Resampling.NEAREST)

    with save_lock:
        MASK_DIR.mkdir(parents=True, exist_ok=True)
        out_path = MASK_DIR / f"{sample_id}__corrected_mask.png"
        mask.save(out_path)

        manifest_path = MASK_DIR / "manifest.json"
        manifest_by_id = {}
        if manifest_path.exists():
            manifest_by_id = {m["sample_id"]: m for m in json.loads(manifest_path.read_text())}
        previous_source = manifest_by_id.get(sample_id, {}).get("source", "unknown")
        manifest_by_id[sample_id] = {
            "sample_id": sample_id,
            "source": "manual_edit",
            "provenance": f"hand-edited live via serve_mask_editor.py (was: {previous_source})",
            "note": "",
            "positive_fraction": float((np.asarray(mask) > 127).mean()),
        }
        manifest_path.write_text(json.dumps(sorted(manifest_by_id.values(), key=lambda m: m["sample_id"]), indent=2))

    return target_size


class Handler(BaseHTTPRequestHandler):
    editor_path: Path

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - stdlib signature
        pass  # we print our own, more useful log lines below

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", ""):
            self.path = "/" + self.editor_path.name
        if self.path == "/ping":
            self._send_json(200, {"ok": True})
            return
        if self.path == "/" + self.editor_path.name:
            body = self.editor_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/save":
            self._send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length))
            sample_id = payload["sample_id"]
            size = save_edit(sample_id, payload["png"])
        except Exception as exc:  # noqa: BLE001 - report any failure back to the client
            print(f"[{_now()}] SAVE FAILED: {exc}", flush=True)
            self._send_json(400, {"ok": False, "error": str(exc)})
            return

        print(f"[{_now()}] saved {sample_id} ({size[0]}x{size[1]}) -> {MASK_DIR}", flush=True)
        self._send_json(200, {"ok": True})


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the mask editor and save edits live to disk.")
    parser.add_argument("--editor-html", type=Path, default=REPO_ROOT / "06-29/qc/mask_editor_live.html")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.editor_html.exists():
        raise SystemExit(
            f"{args.editor_html} not found. Build it first:\n"
            f"  python3 06-29/scripts/build_mask_editor.py --out-html {args.editor_html}"
        )

    Handler.editor_path = args.editor_html
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    ip = local_ip()
    print(f"Serving {args.editor_html.name} for editing.")
    print(f"Saves land in: {MASK_DIR}/")
    print()
    print(f"On your iPad, on the SAME Wi-Fi network, open this in Safari:")
    print(f"    http://{ip}:{args.port}/")
    print()
    print("Keep this terminal open and the Mac awake for the whole session.")
    print("Every save prints a line below as it happens -- Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
