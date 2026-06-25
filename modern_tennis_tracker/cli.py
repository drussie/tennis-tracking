from __future__ import annotations

import argparse
import os
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze a tennis video with YOLO26, pose, ball tracking, and court keypoints."
    )
    parser.add_argument("--input", "--input-video", dest="input_video", required=True)
    parser.add_argument("--output-dir", default="analysis_output")
    parser.add_argument("--output-video", default=None)
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--player-model", default="yolo26x.pt")
    parser.add_argument("--ball-model", default="best_ball_v2_1280.pt")
    parser.add_argument("--pose-model", default="yolo26x-pose.pt")
    parser.add_argument("--court-model", default="keypoints_model.pth")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--player-conf", type=float, default=0.30)
    parser.add_argument("--ball-conf", type=float, default=0.15)
    parser.add_argument("--pose-conf", type=float, default=0.25)
    parser.add_argument("--player-imgsz", type=int, default=1280)
    parser.add_argument("--ball-imgsz", type=int, default=1280)
    parser.add_argument("--pose-imgsz", type=int, default=1280)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--no-pose", action="store_true")
    parser.add_argument("--no-court", action="store_true")
    parser.add_argument("--live-preview", action="store_true")
    args = parser.parse_args(argv)

    from modern_tennis_tracker.pipeline import AnalyzerConfig, analyze_video

    models_dir = _resolve_models_dir(args.models_dir)
    config = AnalyzerConfig(
        input_video=Path(args.input_video),
        output_dir=Path(args.output_dir),
        output_video=Path(args.output_video) if args.output_video else None,
        models_dir=models_dir,
        player_model=args.player_model,
        ball_model=args.ball_model,
        pose_model=args.pose_model,
        court_model=args.court_model,
        device=None if args.device == "auto" else args.device,
        player_conf=args.player_conf,
        ball_conf=args.ball_conf,
        pose_conf=args.pose_conf,
        player_imgsz=args.player_imgsz,
        ball_imgsz=args.ball_imgsz,
        pose_imgsz=args.pose_imgsz,
        max_frames=args.max_frames,
        write_video=not args.no_video,
        enable_pose=not args.no_pose,
        enable_court=not args.no_court,
        live_preview=args.live_preview,
    )
    result = analyze_video(config)
    print(f"ok: analyzed {result['frames_processed']} frames")
    print(f"output_dir: {result['output_dir']}")
    if result.get("output_video"):
        print(f"output_video: {result['output_video']}")
    if result.get("live_preview"):
        print(f"live_preview: {result['live_preview']}")
    return 0


def _resolve_models_dir(value: str | None) -> Path:
    candidates: list[Path] = []
    if value:
        candidates.append(Path(value).expanduser())
    env_value = os.environ.get("TENNIS_MODEL_DIR")
    if env_value:
        candidates.append(Path(env_value).expanduser())
    candidates.extend(
        [
            Path("model_assets/tom_v1"),
            Path.home() / "Desktop/Coding/tom-v3/model_assets/tom_v1",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0] if candidates else Path("model_assets/tom_v1")
