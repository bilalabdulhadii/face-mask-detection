#!/usr/bin/env python3
"""Minimal local web uploader for face mask detection (pure Python stdlib).

Run:
  python run_facemask_web.py
Then open http://127.0.0.1:5000 in your browser.
"""

from __future__ import annotations

import argparse
import cgi
import html
import mimetypes
import os
import sys
import tempfile
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlparse

# Resolve repo paths
REPO_ROOT = Path(__file__).resolve().parent
YOLOV5_DIR = REPO_ROOT / "yolov5"
WEIGHTS_PATH = YOLOV5_DIR / "runs" / "train" / "facemask_train" / "weights" / "best.pt"
DATA_YAML = REPO_ROOT / "data" / "dataset" / "dataset.yaml"

# Make YOLOv5 modules importable
if str(YOLOV5_DIR) not in sys.path:
    sys.path.insert(0, str(YOLOV5_DIR))

# YOLOv5 imports (from local repo)
from detect import run as yolo_run  # noqa: E402
from utils.dataloaders import IMG_FORMATS  # noqa: E402


def _clean_input_path(raw: str) -> Path:
    cleaned = raw.strip().strip("\"").strip("'")
    return Path(cleaned).expanduser()


def _safe_filename(name: str) -> str:
    # Keep only the basename to prevent path traversal
    return Path(name).name


def _default_host() -> str:
    return "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"


def _default_port() -> int:
    return int(os.environ.get("PORT", "5000"))


def _cleanup_dir(path: Path, max_age_seconds: int) -> None:
    if max_age_seconds <= 0 or not path.exists():
        return
    now = time.time()
    for item in path.rglob("*"):
        if not item.is_file():
            continue
        try:
            if now - item.stat().st_mtime > max_age_seconds:
                item.unlink()
        except OSError:
            continue


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a local upload page for face mask detection.")
    parser.add_argument(
        "--host",
        default=_default_host(),
        help="Host to bind (default: 127.0.0.1, or 0.0.0.0 when PORT is set)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=_default_port(),
        help="Port to bind (default: 5000, or value of PORT if set)",
    )
    parser.add_argument(
        "--upload-dir",
        default=str(Path(tempfile.gettempdir()) / "facemask_web_uploads"),
        help="Where uploaded files are stored (default: temp folder)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(Path(tempfile.gettempdir()) / "facemask_web_results"),
        help="Where annotated results are saved (default: temp folder)",
    )
    parser.add_argument(
        "--weights",
        default=str(WEIGHTS_PATH),
        help="Path to YOLOv5 model weights (default: trained facemask model)",
    )
    parser.add_argument(
        "--data",
        default=str(DATA_YAML),
        help="Path to dataset.yaml with class names",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IOU threshold for NMS")
    parser.add_argument("--device", default="", help="CUDA device (e.g., '0') or 'cpu'")
    parser.add_argument(
        "--cleanup-minutes",
        type=int,
        default=30,
        help="Delete uploaded/result files older than this many minutes (0 to disable)",
    )
    return parser


class FaceMaskHandler(BaseHTTPRequestHandler):
    server_version = "FaceMaskWeb/1.0"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._serve_form()
            return
        if parsed.path.startswith("/result/"):
            rel_name = parsed.path.replace("/result/", "", 1)
            self._serve_result_file(rel_name)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/upload":
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return

        ctype = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in ctype:
            self.send_error(HTTPStatus.BAD_REQUEST, "Expected multipart/form-data")
            return

        form = cgi.FieldStorage(
            fp=self.rfile,
            headers=self.headers,
            environ={
                "REQUEST_METHOD": "POST",
                "CONTENT_TYPE": ctype,
            },
        )

        if "image" not in form:
            self.send_error(HTTPStatus.BAD_REQUEST, "Missing file field named 'image'")
            return

        file_item = form["image"]
        if not file_item.filename:
            self.send_error(HTTPStatus.BAD_REQUEST, "No file selected")
            return

        filename = _safe_filename(file_item.filename)
        ext = Path(filename).suffix.lower().lstrip(".")
        if ext not in IMG_FORMATS:
            allowed = ", ".join(sorted(IMG_FORMATS))
            self.send_error(HTTPStatus.BAD_REQUEST, f"Unsupported image format. Allowed: {allowed}")
            return

        upload_dir = self.server.upload_dir  # type: ignore[attr-defined]
        output_dir = self.server.output_dir  # type: ignore[attr-defined]
        run_name = self.server.run_name  # type: ignore[attr-defined]
        cleanup_seconds = self.server.cleanup_seconds  # type: ignore[attr-defined]

        _cleanup_dir(upload_dir, cleanup_seconds)
        _cleanup_dir(output_dir, cleanup_seconds)

        upload_path = upload_dir / filename
        with open(upload_path, "wb") as f:
            f.write(file_item.file.read())

        print("Face Mask Detection")
        print(f"Model weights: {self.server.weights_path}")  # type: ignore[attr-defined]
        print(f"Input image : {upload_path}")
        print(f"Output dir  : {output_dir / run_name}")

        yolo_run(
            weights=str(self.server.weights_path),  # type: ignore[attr-defined]
            source=str(upload_path),
            data=str(self.server.data_path),  # type: ignore[attr-defined]
            imgsz=(self.server.imgsz, self.server.imgsz),  # type: ignore[attr-defined]
            conf_thres=self.server.conf,  # type: ignore[attr-defined]
            iou_thres=self.server.iou,  # type: ignore[attr-defined]
            device=self.server.device,  # type: ignore[attr-defined]
            project=str(output_dir),
            name=run_name,
            exist_ok=True,
            save_txt=False,
            save_conf=False,
            save_crop=False,
            view_img=False,
            nosave=False,
        )

        result_path = output_dir / run_name / filename
        print(f"Result saved to: {result_path}")

        self._serve_result_page(filename, result_path)
        try:
            upload_path.unlink()
        except OSError:
            pass

    def _serve_form(self) -> None:
        content = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Face Mask Detection</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 720px; margin: 40px auto; }
    .card { border: 1px solid #ddd; padding: 20px; border-radius: 8px; }
    .note { color: #666; font-size: 0.9rem; }
  </style>
</head>
<body>
  <h1>Face Mask Detection</h1>
  <div class="card">
    <form action="/upload" method="post" enctype="multipart/form-data">
      <input type="file" name="image" accept="image/*" required>
      <button type="submit">Detect</button>
    </form>
    <p class="note">Supported formats: JPG, PNG, BMP, TIFF, WebP</p>
  </div>
</body>
</html>"""
        self._send_html(content)

    def _serve_result_page(self, filename: str, result_path: Path) -> None:
        safe_name = html.escape(filename)
        ts = int(time.time())
        content = f"""<!doctype html>
<html>
<head>
  <meta charset=\"utf-8\">
  <title>Detection Result</title>
  <style>
    body {{ font-family: Arial, sans-serif; max-width: 900px; margin: 40px auto; }}
    img {{ max-width: 100%; height: auto; border: 1px solid #ddd; }}
    .path {{ color: #666; font-size: 0.9rem; }}
  </style>
</head>
<body>
  <h1>Result: {safe_name}</h1>
  <p class=\"path\">Saved at: {html.escape(str(result_path))}</p>
  <img src=\"/result/{safe_name}?t={ts}\" alt=\"result\">
  <p><a href=\"/\">Upload another image</a></p>
</body>
</html>"""
        self._send_html(content)

    def _serve_result_file(self, name: str) -> None:
        output_dir = self.server.output_dir  # type: ignore[attr-defined]
        run_name = self.server.run_name  # type: ignore[attr-defined]
        file_path = output_dir / run_name / _safe_filename(name)
        if not file_path.exists():
            self.send_error(HTTPStatus.NOT_FOUND, "Result not found")
            return

        mime, _ = mimetypes.guess_type(str(file_path))
        mime = mime or "application/octet-stream"
        try:
            with open(file_path, "rb") as f:
                data = f.read()
        except OSError:
            self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Failed to read file")
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_html(self, content: str) -> None:
        data = content.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        # Reduce noisy default logging
        return


def main() -> int:
    args = build_parser().parse_args()

    weights_path = _clean_input_path(args.weights).resolve()
    data_path = _clean_input_path(args.data).resolve()
    if not weights_path.exists():
        raise SystemExit(f"Model weights not found: {weights_path}")
    if not data_path.exists():
        raise SystemExit(f"Dataset YAML not found: {data_path}")

    upload_dir = _clean_input_path(args.upload_dir).resolve()
    output_dir = _clean_input_path(args.output_dir).resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    server = HTTPServer((args.host, args.port), FaceMaskHandler)
    server.upload_dir = upload_dir
    server.output_dir = output_dir
    server.run_name = "facemask"
    server.weights_path = weights_path
    server.data_path = data_path
    server.imgsz = args.imgsz
    server.conf = args.conf
    server.iou = args.iou
    server.device = args.device
    server.cleanup_seconds = max(args.cleanup_minutes, 0) * 60

    display_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    url = f"http://{display_host}:{args.port}"
    print("Face Mask Detection Web")
    print(f"Listening on: {url}")
    print(f"Uploads dir : {upload_dir}")
    print(f"Results dir : {output_dir / server.run_name}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
