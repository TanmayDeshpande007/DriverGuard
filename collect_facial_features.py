"""Collect consented facial-feature samples without saving raw images or video."""

import argparse
import csv
import math
import time
from pathlib import Path

import cv2
import mediapipe as mp

from eye_closure_demo import LEFT_EYE_LANDMARKS, RIGHT_EYE_LANDMARKS, eye_aspect_ratio


CSV_FIELDS = (
    "timestamp",
    "participant_id",
    "label",
    "face_detected",
    "left_ear",
    "right_ear",
    "average_ear",
    "mouth_aspect_ratio",
)


def point_from_landmark(landmark, width: int, height: int) -> tuple[float, float]:
    return (landmark.x * width, landmark.y * height)


def mouth_aspect_ratio(landmarks, width: int, height: int) -> float:
    left = point_from_landmark(landmarks[61], width, height)
    right = point_from_landmark(landmarks[291], width, height)
    top = point_from_landmark(landmarks[13], width, height)
    bottom = point_from_landmark(landmarks[14], width, height)
    horizontal = math.hypot(right[0] - left[0], right[1] - left[1])
    if horizontal == 0:
        raise ValueError("Mouth corner points must not be in the same place.")
    vertical = math.hypot(bottom[0] - top[0], bottom[1] - top[1])
    return vertical / horizontal


def collect_session(
    participant_id: str,
    label: str,
    duration: float,
    camera_index: int,
    output_path: Path,
    ear_threshold: float,
) -> None:
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise OSError(
            f"Could not open camera {camera_index}. Check camera permissions."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output_path.exists()
    started = time.monotonic()

    try:
        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as face_mesh, output_path.open("a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            if write_header:
                writer.writeheader()

            while time.monotonic() - started < duration:
                success, frame = camera.read()
                if not success:
                    raise OSError("Could not read a frame from the webcam.")

                height, width = frame.shape[:2]
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = face_mesh.process(rgb_frame)
                elapsed = round(time.monotonic() - started, 3)

                row = {
                    "timestamp": elapsed,
                    "participant_id": participant_id,
                    "label": label,
                    "face_detected": 0,
                    "left_ear": "",
                    "right_ear": "",
                    "average_ear": "",
                    "mouth_aspect_ratio": "",
                }

                if result.multi_face_landmarks:
                    landmarks = result.multi_face_landmarks[0].landmark
                    left_points = [
                        point_from_landmark(landmarks[index], width, height)
                        for index in LEFT_EYE_LANDMARKS
                    ]
                    right_points = [
                        point_from_landmark(landmarks[index], width, height)
                        for index in RIGHT_EYE_LANDMARKS
                    ]
                    left_ear = eye_aspect_ratio(left_points)
                    right_ear = eye_aspect_ratio(right_points)
                    mar = mouth_aspect_ratio(landmarks, width, height)
                    row.update(
                        {
                            "face_detected": 1,
                            "left_ear": round(left_ear, 5),
                            "right_ear": round(right_ear, 5),
                            "average_ear": round((left_ear + right_ear) / 2, 5),
                            "mouth_aspect_ratio": round(mar, 5),
                        }
                    )

                    closed = left_ear < ear_threshold and right_ear < ear_threshold
                    cv2.putText(
                        frame,
                        f"{label}  EAR {(left_ear + right_ear) / 2:.2f}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255) if closed else (0, 200, 0),
                        2,
                    )
                else:
                    cv2.putText(
                        frame,
                        "No face detected",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 165, 255),
                        2,
                    )

                cv2.putText(
                    frame,
                    f"Recording {max(0, duration - elapsed):.1f}s",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )
                writer.writerow(row)
                csv_file.flush()

                cv2.imshow("Collect facial features - press Esc to stop", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Saved feature rows to: {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Record consented facial landmark features for model training."
    )
    parser.add_argument("--participant", required=True, help="Anonymous participant ID")
    parser.add_argument(
        "--label",
        choices=("alert", "eye_closed", "yawning", "distraction"),
        required=True,
    )
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.21)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("training_data/facial_features.csv"),
    )
    args = parser.parse_args()

    if args.duration <= 0 or args.duration > 300:
        parser.error("--duration must be greater than 0 and at most 300.")
    if args.camera < 0:
        parser.error("--camera must be zero or positive.")
    if not math.isfinite(args.threshold) or args.threshold <= 0:
        parser.error("--threshold must be a finite number greater than zero.")

    try:
        collect_session(
            args.participant,
            args.label,
            args.duration,
            args.camera,
            args.output,
            args.threshold,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
