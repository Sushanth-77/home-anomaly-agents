# models/

This directory is **git-ignored**. It holds model checkpoints and weights that must never be committed.

## Expected structure

```
models/
├── yolo/            # YOLO nano/small weights (download via ultralytics)
│   └── yolov8n.pt
├── encoder/         # Frozen vision encoder checkpoint (trained on Kaggle/Colab)
│   └── encoder_v1.ckpt
└── normality/       # Per-camera normality model checkpoints
    └── cam_<id>/
        └── checkpoint.ckpt
```

## Downloading YOLO weights

```bash
# After task 2 (perception pipeline):
uv run python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
# This auto-downloads yolov8n.pt to the current directory; move it here.
```

## Training normality models

Training runs on Kaggle/Colab (GPU). See `notebooks/` for training code.
Export checkpoints and place them here.
