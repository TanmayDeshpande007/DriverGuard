"""Extract MediaPipe facial features from a small public closed/open-eye dataset."""

import argparse
import csv
import math
from pathlib import Path
from io import BytesIO
from urllib.request import urlopen

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from PIL import Image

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


def pil_to_bgr(image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def point(landmark, width: int, height: int) -> tuple[float, float]:
    return landmark.x * width, landmark.y * height


def mouth_ratio(landmarks, width: int, height: int) -> float:
    left = point(landmarks[61], width, height)
    right = point(landmarks[291], width, height)
    top = point(landmarks[13], width, height)
    bottom = point(landmarks[14], width, height)
    horizontal = math.hypot(right[0] - left[0], right[1] - left[1])
    if horizontal == 0:
        return 0.0
    return math.hypot(bottom[0] - top[0], bottom[1] - top[1]) / horizontal


def normalize_label(raw_label: str) -> str:
    label = str(raw_label).strip().lower()
    if "close" in label:
        return "eye_closed"
    if "open" in label:
        return "alert"
    raise ValueError(f"Unsupported label: {raw_label}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stream MediaPipe features from a public closed/open-eye dataset."
    )
    parser.add_argument("--max-rows", type=int, default=5000)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("training_data/external_features.csv"),
    )
    parser.add_argument(
        "--shard-ranges",
        default="1-50,1000-1049",
        help="Comma-separated shard ranges; data is partitioned by eye state.",
    )
    args = parser.parse_args()

    if args.max_rows < 1 or args.max_rows > 10000:
        parser.error("--max-rows must be between 1 and 10000.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    download_dir = Path("external_data/closed-open-eyes")
    download_dir.mkdir(parents=True, exist_ok=True)
    parquet_frames = []

    shard_numbers = []
    for range_text in args.shard_ranges.split(","):
        start_text, end_text = range_text.strip().split("-", 1)
        start = int(start_text)
        end = int(end_text)
        if start < 1 or end < start:
            parser.error("--shard-ranges contains an invalid range.")
        shard_numbers.extend(range(start, end + 1))

    for shard_number in shard_numbers:
        shard_name = f"dataset_{shard_number:03d}.parquet"
        shard_path = download_dir / shard_name
        if not shard_path.exists():
            url = (
                "https://huggingface.co/datasets/MichalMlodawski/closed-open-eyes/"
                f"resolve/main/data/{shard_name}"
            )
            with urlopen(url, timeout=60) as response, shard_path.open("wb") as output:
                output.write(response.read())
        parquet_frames.append(pd.read_parquet(shard_path))
        print(f"Loaded shard {shard_number}")

    processed = 0
    skipped = 0
    label_counts = {"alert": 0, "eye_closed": 0}
    target_per_label = args.max_rows // 2
    dataset = pd.concat(parquet_frames, ignore_index=True)

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh, args.output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for row in dataset.to_dict("records"):
            if processed >= args.max_rows:
                break

            try:
                label = normalize_label(row["Label"])
                if label_counts[label] >= target_per_label:
                    continue
                image_data = row["Image_data"]
                if isinstance(image_data, dict):
                    image = image_data.get("path")
                    if isinstance(image, str) and Path(image).exists():
                        image = Image.open(image)
                    elif image_data.get("file") is not None:
                        image = Image.open(BytesIO(image_data["file"]))
                    else:
                        continue
                else:
                    image = image_data

                frame = pil_to_bgr(image)
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = face_mesh.process(rgb)

                output_row = {
                    "timestamp": processed,
                    "participant_id": "external_closed_open_dataset",
                    "label": label,
                    "face_detected": 0,
                    "left_ear": "",
                    "right_ear": "",
                    "average_ear": "",
                    "mouth_aspect_ratio": "",
                }

                if result.multi_face_landmarks:
                    landmarks = result.multi_face_landmarks[0].landmark
                    left = [
                        point(landmarks[index], width, height)
                        for index in LEFT_EYE_LANDMARKS
                    ]
                    right = [
                        point(landmarks[index], width, height)
                        for index in RIGHT_EYE_LANDMARKS
                    ]
                    left_ear = eye_aspect_ratio(left)
                    right_ear = eye_aspect_ratio(right)
                    mar = mouth_ratio(landmarks, width, height)
                    output_row.update(
                        {
                            "face_detected": 1,
                            "left_ear": round(left_ear, 5),
                            "right_ear": round(right_ear, 5),
                            "average_ear": round((left_ear + right_ear) / 2, 5),
                            "mouth_aspect_ratio": round(mar, 5),
                        }
                    )
                else:
                    skipped += 1

                writer.writerow(output_row)
                label_counts[label] += 1
                processed += 1
                if processed % 500 == 0:
                    print(f"Processed {processed} rows")
            except (KeyError, ValueError, OSError):
                skipped += 1

    print(f"Saved {processed} feature rows to: {args.output}")
    print(f"Skipped rows or images: {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
