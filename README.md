# Face Mask Detection (YOLOv5)

This project detects face masks in images using a locally trained YOLOv5 model. It includes:

- A simple CLI runner for single images
- A minimal local web uploader (pure Python stdlib, no external web framework)

## Project Structure

- `run_facemask.py`
    - CLI runner for single-image inference
- `run_facemask_web.py`
    - Local web upload page for image inference
- `yolov5/`
    - YOLOv5 source code (local copy)
- `yolov5/runs/train/facemask_train/weights/best.pt`
    - Trained model weights
- `data/dataset/dataset.yaml`
    - Dataset config and class names
- `test_images/`
    - Sample images for testing

## Requirements

This project relies on PyTorch and the YOLOv5 code in this repo.

Typical requirements:

- Python 3.9+
- `torch`
- `torchvision`
- `opencv-python`
- `numpy`, `pandas`, `matplotlib`, `pillow`, `PyYAML`, `tqdm`, `scipy`, `seaborn`, `ultralytics`

Install:

```bash
pip install -r requirements.txt
```

## Quick Start (CLI)

Run inference on a single image:

```bash
python run_facemask.py --image test_images/maksssksksss9.png
```

If you omit `--image`, the script will prompt you for a path:

```bash
python run_facemask.py
```

By default, results are saved to:

```
<image_dir>/facemask_results/facemask/<same_filename>
```

Optional flags:

```bash
python run_facemask.py --image /path/to/photo.jpg --output-dir ~/Downloads
python run_facemask.py --image /path/to/photo.jpg --conf 0.4 --iou 0.5 --imgsz 640
```

## Local Web Upload (No Frameworks)

Start a minimal local uploader:

```bash
python run_facemask_web.py
```

Then open in your browser:

```
http://127.0.0.1:5000
```

Default behavior:

- Uploads stored in a temp folder
- Results stored in a temp folder
- Uploaded files are deleted after inference
- Old results are cleaned up automatically

Custom paths and cleanup:

```bash
python run_facemask_web.py --upload-dir /tmp/facemask_uploads --output-dir /tmp/facemask_results
python run_facemask_web.py --cleanup-minutes 10
```

## Sample Results

Input image:

![Input example](test_images/maksssksksss6.png)

Detected output:

![Detected example](test_images/facemask_results/facemask/maksssksksss6.png)

Input image:

![Input example](test_images/maksssksksss69.png)

Detected output:

![Detected example](test_images/facemask_results/facemask/maksssksksss69.png)

## Class Names

The dataset config is stored at:

```
data/dataset/dataset.yaml
```

Default class list (from `dataset.yaml`):

- `id1`
- `id2`
- `mask`

## Troubleshooting

**1) `ModuleNotFoundError: No module named 'torch'`**

- Install requirements and ensure you are in the correct Python environment.

**2) No detections**

- Try a lower confidence threshold:
    ```bash
    python run_facemask.py --image test_images/maksssksksss9.png --conf 0.15
    ```

**3) Web page loads but no result image**

- Check console output for saved paths.
- Ensure the server has permission to write to the output directory.

## Notes

- The web uploader is intentionally minimal and uses Python standard library only.
