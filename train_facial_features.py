"""Train a window-based Random Forest from recorded facial features."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import LeaveOneGroupOut


FEATURE_COLUMNS = (
    "ear_mean",
    "ear_std",
    "ear_min",
    "ear_max",
    "mar_mean",
    "mar_std",
    "mar_max",
    "face_fraction",
    "closed_fraction",
    "closed_run_max",
)


def longest_true_run(values: np.ndarray) -> int:
    longest = 0
    current = 0
    for value in values:
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def create_windows(
    frame_data: pd.DataFrame,
    window_size: int,
    ear_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = []
    labels = []
    participants = []

    frame_data = frame_data.copy()
    for column in ("left_ear", "right_ear", "mouth_aspect_ratio", "face_detected"):
        if column in frame_data.columns:
            frame_data[column] = pd.to_numeric(frame_data[column], errors="coerce")

    for (participant_id, label), session in frame_data.groupby(
        ["participant_id", "label"], sort=False
    ):
        session = session.sort_values("timestamp")
        if len(session) < window_size:
            continue

        session = session.reset_index(drop=True)
        ear = (
            (session["left_ear"].fillna(0) + session["right_ear"].fillna(0)) / 2
        ).replace(0, np.nan).to_numpy()
        mar = session["mouth_aspect_ratio"].to_numpy()
        face_detected = session["face_detected"].fillna(0).to_numpy()
        closed = ear < ear_threshold

        for start in range(0, len(session) - window_size + 1, window_size // 2):
            window = ear[start : start + window_size]
            mar_window = mar[start : start + window_size]
            closed_window = closed[start : start + window_size]
            usable_ear = window[np.isfinite(window)]
            if len(usable_ear) == 0:
                continue
            usable_mar = mar_window[np.isfinite(mar_window)]
            features.append(
                [
                    usable_ear.mean(),
                    usable_ear.std(),
                    usable_ear.min(),
                    usable_ear.max(),
                    usable_mar.mean() if len(usable_mar) else 0.0,
                    usable_mar.std() if len(usable_mar) else 0.0,
                    usable_mar.max() if len(usable_mar) else 0.0,
                    face_detected[start : start + window_size].mean(),
                    np.nanmean(closed_window),
                    longest_true_run(closed_window[np.isfinite(closed_window)]),
                ]
            )
            labels.append(label)
            participants.append(participant_id)

    return np.asarray(features), np.asarray(labels), np.asarray(participants)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train a facial-feature state classifier."
    )
    parser.add_argument(
        "csv",
        nargs="?",
        type=Path,
        default=Path("training_data/facial_features.csv"),
    )
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=0.21)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("training_data/facial_state_model.joblib"),
    )
    args = parser.parse_args()

    if not args.csv.exists():
        parser.exit(1, f"Feature file not found: {args.csv}")
    if args.window_size < 5:
        parser.error("--window-size must be at least 5.")

    frame_data = pd.read_csv(args.csv)
    required = {
        "timestamp",
        "participant_id",
        "label",
        "left_ear",
        "right_ear",
        "mouth_aspect_ratio",
    }
    missing = required.difference(frame_data.columns)
    if missing:
        parser.exit(1, f"Missing CSV columns: {', '.join(sorted(missing))}")

    frame_data["participant_id"] = frame_data["participant_id"].astype(str)
    X, y, groups = create_windows(frame_data, args.window_size, args.threshold)
    if len(X) == 0:
        parser.exit(
            1,
            "Not enough usable rows. Record at least one window of facial features.",
        )

    unique_labels = np.unique(y)
    if len(unique_labels) < 2:
        parser.exit(1, "Record at least two labels before training.")

    if len(np.unique(groups)) >= 2:
        logo = LeaveOneGroupOut()
        predictions = np.empty(len(y), dtype=object)
        covered = np.zeros(len(y), dtype=bool)
        for train_indices, test_indices in logo.split(X, y, groups):
            model = RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X[train_indices], y[train_indices])
            predictions[test_indices] = model.predict(X[test_indices])
            covered[test_indices] = True
        print(
            classification_report(
                y[covered],
                predictions[covered],
                zero_division=0,
            )
        )
    else:
        print("Only one participant found. Training a final model with no group holdout.")

    final_model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    final_model.fit(X, y)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_model,
            "feature_columns": FEATURE_COLUMNS,
            "ear_threshold": args.threshold,
        },
        args.model,
    )
    print(f"Saved model to: {args.model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
