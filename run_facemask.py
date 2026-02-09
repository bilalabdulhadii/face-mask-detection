#!/usr/bin/env python3
"""Simple face mask detection runner using the local YOLOv5 model.

Usage examples:
  python run_facemask.py --image test_images/maksssksksss9.png
  python run_facemask.py --image /path/to/photo.jpg --output-dir ~/Downloads
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
    # Support quoted paths (e.g., drag-and-drop into terminal)
    cleaned = raw.strip().strip("\"").strip("'")
    return Path(cleaned).expanduser()


def _resolve_image_path(arg: str | None) -> Path:
    if arg:
        path = _clean_input_path(arg)
    else:
        sample_hint = REPO_ROOT / "test_images"
        print("Enter the path to an image file (or drag & drop it here).")
        if sample_hint.exists():
            print(f"Sample images live in: {sample_hint}")
        raw = input("> ").strip()
        if not raw:
            raise SystemExit("No image path provided. Exiting.")
        path = _clean_input_path(raw)

    if not path.exists():
        raise SystemExit(f"Image not found: {path}")
    if not path.is_file():
        raise SystemExit(f"Not a file: {path}")
    if path.suffix.lower().lstrip(".") not in IMG_FORMATS:
        allowed = ", ".join(sorted(IMG_FORMATS))
        raise SystemExit(f"Unsupported image format '{path.suffix}'. Allowed: {allowed}")

    return path.resolve()


def _resolve_output_dir(arg: str | None, image_path: Path) -> Path:
    if arg:
        out_dir = _clean_input_path(arg)
        return out_dir.resolve()
    return (image_path.parent / "facemask_results").resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run face mask detection on a single image.")
    parser.add_argument("--image", "-i", help="Path to input image")
    parser.add_argument(
        "--output-dir",
        "-o",
        help="Directory to save results (default: <image_dir>/facemask_results)",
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
    return parser


def main() -> int:
    args = build_parser().parse_args()

    image_path = _resolve_image_path(args.image)
    weights_path = _clean_input_path(args.weights).resolve()
    data_path = _clean_input_path(args.data).resolve()
    if not weights_path.exists():
        raise SystemExit(f"Model weights not found: {weights_path}")
    if not data_path.exists():
        raise SystemExit(f"Dataset YAML not found: {data_path}")

    output_dir = _resolve_output_dir(args.output_dir, image_path)
    run_name = "facemask"
    save_dir = output_dir / run_name
    result_path = save_dir / image_path.name

    print("Face Mask Detection")
    print(f"Model weights: {weights_path}")
    print(f"Input image : {image_path}")
    print(f"Output dir  : {save_dir}")

    # Run YOLOv5 detection
    yolo_run(
        weights=str(weights_path),
        source=str(image_path),
        data=str(data_path),
        imgsz=(args.imgsz, args.imgsz),
        conf_thres=args.conf,
        iou_thres=args.iou,
        device=args.device,
        project=str(output_dir),
        name=run_name,
        exist_ok=True,
        save_txt=False,
        save_conf=False,
        save_crop=False,
        view_img=False,
        nosave=False,
    )

    print(f"Result saved to: {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
