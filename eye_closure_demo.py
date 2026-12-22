"""Measure eye openness in one image and save an annotated copy."""

import argparse
import math
from pathlib import Path


LEFT_EYE_LANDMARKS = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_LANDMARKS = (362, 385, 387, 263, 373, 380)


def eye_aspect_ratio(points: list[tuple[float, float]]) -> float:
    """Return a simple eye-openness measurement from six ordered points."""
    if len(points) != 6:
        raise ValueError("An eye needs exactly six landmark points.")

    def distance(first: tuple[float, float], second: tuple[float, float]) -> float:
        return math.hypot(first[0] - second[0], first[1] - second[1])

    horizontal = distance(points[0], points[3])
    if horizontal == 0:
        raise ValueError("The eye's corner points must not be in the same place.")

    vertical_one = distance(points[1], points[5])
    vertical_two = distance(points[2], points[4])
    return (vertical_one + vertical_two) / (2 * horizontal)


def get_eye_points(
    landmarks: list, indices: tuple[int, ...], width: int, height: int
) -> list[tuple[float, float]]:
    """Convert normalized face landmarks to pixel coordinates."""
    return [
        (landmarks[index].x * width, landmarks[index].y * height)
        for index in indices
    ]


def annotate_eye_status(image, landmarks: list, threshold: float) -> str:
    """Draw eye landmarks, scores, and the current eye status on an image."""
    import cv2

    height, width = image.shape[:2]
    eye_data = (
        ("Left", get_eye_points(landmarks, LEFT_EYE_LANDMARKS, width, height)),
        ("Right", get_eye_points(landmarks, RIGHT_EYE_LANDMARKS, width, height)),
    )
    ratios = {}
    for name, points in eye_data:
        ratios[name] = eye_aspect_ratio(points)
        color = (0, 0, 255) if ratios[name] < threshold else (0, 200, 0)
        for x, y in points:
            cv2.circle(image, (int(x), int(y)), 2, color, -1)

    left_closed = ratios["Left"] < threshold
    right_closed = ratios["Right"] < threshold
    if left_closed and right_closed:
        overall_status = "BOTH EYES CLOSED"
        status_color = (0, 0, 255)
    elif left_closed or right_closed:
        overall_status = "ONE EYE CLOSED"
        status_color = (0, 165, 255)
    else:
        overall_status = "EYES OPEN"
        status_color = (0, 200, 0)

    cv2.putText(
        image,
        f"Left eye ratio: {ratios['Left']:.2f}  Right eye ratio: {ratios['Right']:.2f}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        image,
        f"Status: {overall_status} (threshold {threshold:.2f})",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2,
    )
    return overall_status


def analyze_image(image_path: Path, output_path: Path, threshold: float) -> None:
    import cv2
    import mediapipe as mp

    image = cv2.imread(str(image_path))
    if image is None:
        raise OSError(f"Could not open image: {image_path}")

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh:
        result = face_mesh.process(rgb_image)

    if not result.multi_face_landmarks:
        raise ValueError(
            "No face was detected. Try a clear, front-facing photo with good lighting."
        )

    overall_status = annotate_eye_status(
        image, result.multi_face_landmarks[0].landmark, threshold
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise OSError(f"Could not save annotated image: {output_path}")

    print(f"Result: {overall_status}")
    print(f"Annotated image saved to: {output_path}")


def run_webcam(camera_index: int, threshold: float) -> None:
    import cv2
    import mediapipe as mp

    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise OSError(
            f"Could not open camera {camera_index}. Check camera permissions and "
            "whether another app is using it."
        )

    try:
        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as face_mesh:
            print("Webcam running. Press Q or Esc in the video window to quit.")
            while True:
                success, frame = camera.read()
                if not success:
                    raise OSError("Could not read a frame from the webcam.")

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = face_mesh.process(rgb_frame)
                if result.multi_face_landmarks:
                    annotate_eye_status(
                        frame,
                        result.multi_face_landmarks[0].landmark,
                        threshold,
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

                cv2.imshow("Eye-closure demo - press Q to quit", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Estimate eye openness in a photo or with a webcam."
    )
    parser.add_argument(
        "image",
        type=Path,
        nargs="?",
        help="Path to a face photo (omit when using --webcam)",
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Analyze live video from the webcam instead of a photo",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam number to use (default: 0, usually the built-in camera)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("annotated_image.jpg"),
        help="Where to save the marked-up photo (default: annotated_image.jpg)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.21,
        help="Eye ratios below this value are marked closed (default: 0.21)",
    )
    args = parser.parse_args()

    if not math.isfinite(args.threshold) or args.threshold <= 0:
        parser.error("--threshold must be a finite number greater than zero.")
    if args.webcam and args.image is not None:
        parser.error("Do not provide an image path when using --webcam.")
    if not args.webcam and args.image is None:
        parser.error("Provide an image path or select --webcam.")
    if args.camera < 0:
        parser.error("--camera must be zero or a positive number.")

    try:
        if args.webcam:
            run_webcam(args.camera, args.threshold)
        else:
            analyze_image(args.image, args.output, args.threshold)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
