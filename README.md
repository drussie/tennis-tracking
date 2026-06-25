# Modern Tennis Tracker

This repository is being modernized from the legacy TrackNet / TensorFlow tennis tracker into a local YOLO26-based tennis analysis tool.

The legacy files are still present for reference, but the new entry point is:

```bash
python analyze.py \
  --input VideoInput/video_input3.mp4 \
  --output-dir analysis_output \
  --models-dir /Users/marcosondruska/Desktop/Coding/tom-v3/model_assets/tom_v1
```

## Modern Pipeline

- Player detection and tracking with `yolo26x.pt`
- Ball detection with `best_ball_v2_1280.pt`
- Pose detection with `yolo26x-pose.pt`
- Court keypoint detection with `keypoints_model.pth`
- Ball interpolation, outlier cleanup, trajectory segmentation, and velocity estimates
- Annotated video plus CSV/JSON exports

## Model Assets

Model weights are intentionally not committed. Put them in `model_assets/tom_v1`, set `TENNIS_MODEL_DIR`, or pass `--models-dir`.

Expected model files:

```text
best_ball_v2_1280.pt
keypoints_model.pth
yolo26x-pose.pt
yolo26x.pt
```

The local TOM v3 model asset folder also works:

```bash
export TENNIS_MODEL_DIR=/Users/marcosondruska/Desktop/Coding/tom-v3/model_assets/tom_v1
```

## Outputs

The analyzer writes these files into `analysis_output` by default:

- `*_modern_tracker.mp4`
- `player_detections.csv`
- `ball_track.csv`
- `pose.json`
- `summary.json`

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The original dependency pins are preserved in `requirements-legacy.txt`.

## Useful Options

```bash
python analyze.py --help
python analyze.py --input VideoInput/video_input3.mp4 --max-frames 100
python analyze.py --input VideoInput/video_input3.mp4 --live-preview
python analyze.py --input VideoInput/video_input3.mp4 --no-pose
python analyze.py --input VideoInput/video_input3.mp4 --no-court
python analyze.py --input VideoInput/video_input3.mp4 --no-video
```
