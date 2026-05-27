from __future__ import annotations

import base64
import json
import os
import time
import traceback
import urllib.request
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "api_after"
UPLOAD_URL = os.environ.get("UPLOAD_IMAGE_URL", "https://hahaha123456.zeabur.app/upload-image")
sys.path.insert(0, str(ROOT))

from automation.tile_compositor import composite_floor


def upload_png(path: Path, product_id: str, task_id: str) -> str:
    payload = {
        "materialId": product_id or "L001",
        "imageId": f"{task_id or 'after'}_opencv_after",
        "imageBase64": base64.b64encode(path.read_bytes()).decode("ascii"),
        "mimeType": "image/png",
        "filename": path.name,
        "ossPrefix": f"ai-floor-renovation/opencv-after/{product_id or 'L001'}",
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        UPLOAD_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body.get("imageOssUrl") or body.get("url") or body.get("ossUrl") or ""


class Handler(BaseHTTPRequestHandler):
    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _json(self, status: int, body: dict) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self._cors()
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self) -> None:
        if self.path.startswith("/health"):
            self._json(200, {"ok": True, "service": "tile_compositor", "uploadUrlConfigured": bool(UPLOAD_URL)})
            return
        self._json(404, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:
        if not (self.path.startswith("/tile-compositor") or self.path.startswith("/compose-floor")):
            self._json(404, {"ok": False, "error": "not_found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            product_id = str(payload.get("productId") or payload.get("product_id") or payload.get("planId") or "L001")
            task_id = str(payload.get("taskId") or payload.get("task_id") or payload.get("assetId") or f"{product_id}_{int(time.time())}")
            floor_points = payload.get("floor_points_json") or payload.get("floorQuad") or payload.get("floor_quad") or ""
            if not isinstance(floor_points, str):
                floor_points = json.dumps(floor_points, ensure_ascii=False)
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            after_path = OUT_DIR / f"{task_id}_after.png"
            mask_path = OUT_DIR / f"{task_id}_mask.png"
            composite_floor(
                before_image_url=payload.get("before_image_url") or payload.get("baseImageUrl") or payload.get("sceneAnchorUrl") or "",
                pattern_image_url=payload.get("pattern_image_url") or payload.get("tileMaterialUrl") or "",
                floor_points_json=floor_points,
                output_path=after_path,
                mask_output_path=mask_path,
                floor_mask_url=payload.get("floor_mask_url", ""),
                occlusion_mask_url=payload.get("occlusion_mask_url", ""),
                tile_scale=payload.get("tile_scale", 1.0),
                tile_rotation=payload.get("tile_rotation", 0),
                opacity=payload.get("opacity", 0.85),
                blend_mode=payload.get("blend_mode", "multiply_luminance"),
                shadow_strength=payload.get("shadow_strength", 0.25),
                brightness_match=payload.get("brightness_match", True),
                blur_amount=payload.get("blur_amount", 0.4),
                grain_amount=payload.get("grain_amount", 0.02),
            )
            url = upload_png(after_path, product_id, task_id)
            if not url:
                raise RuntimeError("Upload succeeded but no image URL was returned.")
            self._json(200, {
                "ok": True,
                "after_image_url": url,
                "imageOssUrl": url,
                "imageUrl": url,
                "url": url,
                "mask_path": str(mask_path),
            })
        except Exception as exc:  # noqa: BLE001
            self._json(500, {
                "ok": False,
                "error": str(exc) or repr(exc),
                "error_type": type(exc).__name__,
                "traceback": traceback.format_exc(limit=6),
            })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8787"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"tile_compositor listening on http://0.0.0.0:{port}", flush=True)
    server.serve_forever()
