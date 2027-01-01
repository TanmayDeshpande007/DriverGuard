"""Prototype sustained-eye-closure alert for recorded video."""

import argparse
import csv
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp

from eye_closure_demo import (
    LEFT_EYE_LANDMARKS,
    RIGHT_EYE_LANDMARKS,
    eye_aspect_ratio,
)


def landmarks_for_eye(landmarks, indices, width, height):
    return [
        (landmarks[index].x * width, landmarks[index].y * height)
        for index in indices
    ]


def should_alert(
    closed_seconds: float,
    perclos: float,
    alert_seconds: float,
    perclos_threshold: float,
    perclos_ready: bool = True,
) -> bool:
    return closed_seconds >= alert_seconds or (
        perclos_ready and perclos >= perclos_threshold
    )


def process_video(
    video_path: Path,
    output_path: Path,
    report_path: Path,
    ear_threshold: float,
    alert_seconds: float,
    perclos_window: float,
    perclos_threshold: float,
    alert_cooldown: float,
) -> dict:
    camera = cv2.VideoCapture(str(video_path))
    if not camera.isOpened():
        raise OSError(f"Could not open video: {video_path}")

    fps = camera.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(camera.get(cv2.CAP_PROP_FRAME_COUNT))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        camera.release()
        raise OSError(f"Could not create output video: {output_path}")

    closed_seconds = 0.0
    alert_active = False
    alert_count = 0
    alert_cooldown_remaining = 0.0
    frame_number = 0
    face_detected_count = 0
    closed_count = 0
    alert_events = []
    closure_history = deque()
    started_at = time.monotonic()

    try:
        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as face_mesh, report_path.open(
            "w", newline="", encoding="utf-8"
        ) as report_file:
            report_writer = csv.DictWriter(
                report_file,
                fieldnames=(
                    "frame",
                    "timestamp",
                    "face_detected",
                    "average_ear",
                    "closed",
                    "closed_seconds",
                    "perclos",
                    "alert",
                ),
            )
            report_writer.writeheader()

            while True:
                success, frame = camera.read()
                if not success:
                    break

                frame_number += 1
                timestamp = frame_number / fps
                face_detected = 0
                average_ear = None
                closed = False

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = face_mesh.process(rgb)
                if result.multi_face_landmarks:
                    face_detected = 1
                    face_detected_count += 1
                    landmarks = result.multi_face_landmarks[0].landmark
                    left_points = landmarks_for_eye(
                        landmarks, LEFT_EYE_LANDMARKS, width, height
                    )
                    right_points = landmarks_for_eye(
                        landmarks, RIGHT_EYE_LANDMARKS, width, height
                    )
                    average_ear = (
                        eye_aspect_ratio(left_points) + eye_aspect_ratio(right_points)
                    ) / 2
                    closed = average_ear < ear_threshold

                if closed:
                    closed_count += 1
                    closed_seconds += 1.0 / fps
                else:
                    closed_seconds = 0.0

                closure_history.append((timestamp, closed))
                while closure_history and timestamp - closure_history[0][0] > perclos_window:
                    closure_history.popleft()
                perclos = sum(value for _, value in closure_history) / len(closure_history)
                perclos_ready = timestamp >= perclos_window

                alert_cooldown_remaining = max(
                    0.0, alert_cooldown_remaining - 1.0 / fps
                )
                should_trigger = should_alert(
                    closed_seconds,
                    perclos,
                    alert_seconds,
                    perclos_threshold,
                    perclos_ready,
                )
                was_alert_active = alert_active
                alert_active = should_trigger
                if (
                    should_trigger
                    and not was_alert_active
                    and alert_cooldown_remaining == 0
                ):
                    alert_count += 1
                    alert_events.append(
                        {"frame": frame_number, "timestamp": round(timestamp, 3)}
                    )
                    alert_cooldown_remaining = alert_cooldown

                status = "FACE NOT FOUND"
                status_color = (0, 165, 255)
                if face_detected:
                    status = "EYES OPEN"
                    status_color = (0, 200, 0)
                    if closed:
                        status = f"EYES CLOSED {closed_seconds:.1f}s"
                        status_color = (0, 165, 255)
                if alert_active:
                    status = "PROTOTYPE ALERT: SUSTAINED CLOSURE"
                    status_color = (0, 0, 255)

                cv2.putText(
                    frame,
                    status,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    status_color,
                    2,
                )
                ear_text = "EAR: --" if average_ear is None else f"EAR: {average_ear:.3f}"
                cv2.putText(
                    frame,
                    ear_text,
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    "NOT A SAFETY DEVICE",
                    (20, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )
                writer.write(frame)
                report_writer.writerow(
                    {
                        "frame": frame_number,
                        "timestamp": round(timestamp, 3),
                        "face_detected": face_detected,
                        "average_ear": "" if average_ear is None else round(average_ear, 5),
                        "closed": int(closed),
                        "closed_seconds": round(closed_seconds, 3),
                        "perclos": round(perclos, 5),
                        "alert": int(alert_active),
                    }
                )
    finally:
        camera.release()
        writer.release()

    return {
        "frames": frame_number,
        "frame_count": frame_count,
        "fps": fps,
        "face_detected_frames": face_detected_count,
        "closed_frames": closed_count,
        "alert_count": alert_count,
        "alert_events": alert_events,
        "elapsed_seconds": round(time.monotonic() - started_at, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a prototype sustained-eye-closure alert on a recorded video."
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("--ear-threshold", type=float, default=0.21)
    parser.add_argument("--alert-seconds", type=float, default=2.0)
    parser.add_argument("--perclos-window", type=float, default=60.0)
    parser.add_argument("--perclos-threshold", type=float, default=0.40)
    parser.add_argument("--alert-cooldown", type=float, default=5.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("test_videos/drowsiness_alert_output.mp4"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("test_videos/drowsiness_alert_report.csv"),
    )
    args = parser.parse_args()

    if not args.video.exists():
        parser.exit(1, f"Video not found: {args.video}")
    if (
        args.ear_threshold <= 0
        or args.alert_seconds <= 0
        or args.perclos_window <= 0
        or args.perclos_threshold <= 0
        or args.perclos_threshold > 1
        or args.alert_cooldown < 0
    ):
        parser.error("Alert thresholds must be valid positive values.")

    try:
        summary = process_video(
            args.video,
            args.output,
            args.report,
            args.ear_threshold,
            args.alert_seconds,
            args.perclos_window,
            args.perclos_threshold,
            args.alert_cooldown,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}")

    print("Prototype test summary")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"Annotated video: {args.output}")
    print(f"Frame report: {args.report}")
    print("This alert is an experimental test, not a drowsiness or safety device.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
