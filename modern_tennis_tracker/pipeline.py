from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from modern_tennis_tracker.ball_tracking import (
    BallTrackConfig,
    BallTrackPoint,
    ball_track_summary,
    build_ball_track,
    segment_ball_track,
    select_best_ball_detection,
)
from modern_tennis_tracker.court import CourtKeypointDetector, CourtKeypoints
from modern_tennis_tracker.drawing import (
    draw_ball_track,
    draw_court_keypoints,
    draw_detections,
    draw_pose,
    draw_status_panel,
)
from modern_tennis_tracker.export import (
    write_ball_track_csv,
    write_detections_csv,
    write_json,
    write_pose_json,
)
from modern_tennis_tracker.live_preview import LivePreview
from modern_tennis_tracker.models import (
    Detection,
    PoseObservation,
    UltralyticsDetector,
    UltralyticsPoseEstimator,
)
from modern_tennis_tracker.video import VideoMetadata, iter_video_frames, read_video_metadata


@dataclass(frozen=True)
class AnalyzerConfig:
    input_video: Path
    output_dir: Path
    output_video: Path | None
    models_dir: Path
    player_model: str
    ball_model: str
    pose_model: str
    court_model: str
    device: str | None
    player_conf: float
    ball_conf: float
    pose_conf: float
    player_imgsz: int
    ball_imgsz: int
    pose_imgsz: int
    max_frames: int | None
    write_video: bool
    enable_pose: bool
    enable_court: bool
    live_preview: bool


def analyze_video(config: AnalyzerConfig) -> dict[str, Any]:
    input_video = config.input_video.expanduser().resolve()
    if not input_video.is_file():
        raise FileNotFoundError(f"input video not found: {input_video}")

    output_dir = config.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = read_video_metadata(input_video)
    frame_limit = _frame_limit(metadata, config.max_frames)
    live_preview = LivePreview(output_dir / "live_preview") if config.live_preview else None
    if live_preview is not None:
        live_preview.initialize(f"Modern Tennis Tracker - {input_video.name}")

    player_detector = UltralyticsDetector(
        weights_path=config.models_dir / config.player_model,
        label="player",
        class_names={"person", "player", "near_player", "far_player"},
        confidence=config.player_conf,
        image_size=config.player_imgsz,
        device=config.device,
        use_tracking=True,
        max_det=8,
    )
    ball_detector = UltralyticsDetector(
        weights_path=config.models_dir / config.ball_model,
        label="ball",
        class_names={"sports ball", "tennis ball", "ball"},
        confidence=config.ball_conf,
        image_size=config.ball_imgsz,
        device=config.device,
        use_tracking=False,
        max_det=12,
    )
    pose_estimator = (
        UltralyticsPoseEstimator(
            weights_path=config.models_dir / config.pose_model,
            confidence=config.pose_conf,
            image_size=config.pose_imgsz,
            device=config.device,
            max_det=4,
        )
        if config.enable_pose
        else None
    )
    court_detector = (
        CourtKeypointDetector(config.models_dir / config.court_model, device=config.device)
        if config.enable_court
        else None
    )

    player_detections_by_frame: list[list[Detection]] = []
    raw_ball_detections: list[Detection | None] = []
    poses_by_frame: list[list[PoseObservation]] = []
    court_keypoints: CourtKeypoints | None = None

    for frame_number, frame in iter_video_frames(input_video, max_frames=frame_limit):
        if frame_number == 0 and court_detector is not None:
            court_keypoints = court_detector.predict(frame)
        players = player_detector.predict(frame, frame_number)
        ball_candidates = ball_detector.predict(frame, frame_number)
        ball = select_best_ball_detection(ball_candidates)
        poses = pose_estimator.predict(frame, frame_number) if pose_estimator is not None else []

        player_detections_by_frame.append(players)
        raw_ball_detections.append(ball)
        poses_by_frame.append(poses)
        if live_preview is not None:
            preview_frame = frame.copy()
            preview_frame = draw_court_keypoints(preview_frame, court_keypoints)
            preview_frame = draw_detections(preview_frame, players + ([ball] if ball else []))
            preview_frame = draw_pose(preview_frame, poses)
            live_preview.update_frame(
                preview_frame,
                {
                    "phase": "detecting",
                    "frame_number": frame_number + 1,
                    "frame_count": frame_limit,
                    "message": f"players={len(players)} poses={len(poses)} ball={ball is not None}",
                },
            )
        if (frame_number + 1) % 25 == 0:
            print(f"processed {frame_number + 1}/{frame_limit} frames")

    ball_config = BallTrackConfig()
    ball_track = build_ball_track(raw_ball_detections, metadata.fps, ball_config)
    ball_segments = segment_ball_track(ball_track, ball_config)

    output_video = None
    if config.write_video:
        output_video = _output_video_path(config, output_dir, input_video)
        _write_annotated_video(
            input_video=input_video,
            output_video=output_video,
            metadata=metadata,
            frame_limit=frame_limit,
            players_by_frame=player_detections_by_frame,
            poses_by_frame=poses_by_frame,
            ball_track=ball_track,
            court_keypoints=court_keypoints,
            live_preview=live_preview,
        )

    write_detections_csv(output_dir / "player_detections.csv", player_detections_by_frame)
    write_ball_track_csv(output_dir / "ball_track.csv", ball_track)
    write_pose_json(output_dir / "pose.json", poses_by_frame)
    write_json(
        output_dir / "summary.json",
        {
            "input_video": str(input_video),
            "metadata": metadata.as_dict(),
            "frames_processed": len(player_detections_by_frame),
            "models": {
                "models_dir": str(config.models_dir.expanduser().resolve()),
                "player": config.player_model,
                "ball": config.ball_model,
                "pose": config.pose_model if config.enable_pose else None,
                "court": config.court_model if config.enable_court else None,
            },
            "ball_track": ball_track_summary(ball_track, ball_segments),
            "court_keypoints": court_keypoints.as_dict() if court_keypoints else None,
        },
    )

    return {
        "output_dir": str(output_dir),
        "output_video": str(output_video) if output_video else None,
        "live_preview": str(live_preview.index_file) if live_preview else None,
        "frames_processed": len(player_detections_by_frame),
    }


def _write_annotated_video(
    input_video: Path,
    output_video: Path,
    metadata: VideoMetadata,
    frame_limit: int,
    players_by_frame: list[list[Detection]],
    poses_by_frame: list[list[PoseObservation]],
    ball_track: list[BallTrackPoint],
    court_keypoints: CourtKeypoints | None,
    live_preview: LivePreview | None = None,
) -> None:
    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        metadata.fps,
        (metadata.width, metadata.height),
    )
    try:
        for frame_number, frame in iter_video_frames(input_video, max_frames=frame_limit):
            players = players_by_frame[frame_number]
            poses = poses_by_frame[frame_number] if frame_number < len(poses_by_frame) else []
            ball_point = ball_track[frame_number] if frame_number < len(ball_track) else None
            frame = draw_court_keypoints(frame, court_keypoints)
            frame = draw_detections(frame, players)
            frame = draw_pose(frame, poses)
            frame = draw_ball_track(frame, ball_track, frame_number)
            frame = draw_status_panel(
                frame,
                frame_number=frame_number,
                fps=metadata.fps,
                player_count=len(players),
                pose_count=len(poses),
                ball_point=ball_point,
            )
            if live_preview is not None:
                live_preview.update_frame(
                    frame,
                    {
                        "phase": "rendering",
                        "frame_number": frame_number + 1,
                        "frame_count": frame_limit,
                        "message": "writing annotated video",
                    },
                )
            writer.write(frame)
    finally:
        writer.release()
        if live_preview is not None:
            live_preview.update_status(
                {
                    "phase": "complete",
                    "frame_number": frame_limit,
                    "frame_count": frame_limit,
                    "message": f"saved {output_video.name}",
                }
            )


def _frame_limit(metadata: VideoMetadata, max_frames: int | None) -> int:
    if max_frames is None:
        return metadata.frame_count
    return min(metadata.frame_count, max(1, max_frames))


def _output_video_path(config: AnalyzerConfig, output_dir: Path, input_video: Path) -> Path:
    if config.output_video is not None:
        return config.output_video.expanduser().resolve()
    return output_dir / f"{input_video.stem}_modern_tracker.mp4"
