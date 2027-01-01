"""DriverGuard-AI desktop prototype integrating EAR/MAR, ML model, and vehicle simulation."""

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import filedialog, ttk

import cv2
import joblib
import mediapipe as mp
import numpy as np
from PIL import Image, ImageTk

from collect_facial_features import mouth_aspect_ratio
from drowsiness_alert import landmarks_for_eye, should_alert
from eye_closure_demo import LEFT_EYE_LANDMARKS, RIGHT_EYE_LANDMARKS, eye_aspect_ratio
from train_facial_features import FEATURE_COLUMNS, longest_true_run

try:
    import winsound
except ImportError:  # pragma: no cover - non-Windows fallback
    winsound = None


DEFAULT_MODEL_CANDIDATES = (
    Path("training_data/external_eye_state_model.joblib"),
    Path("training_data/facial_state_model.joblib"),
    Path("training_data/external_holdout_check.joblib"),
)
DEFAULT_VIDEO_PATH = Path("test_videos/driver_microsleep2_annotated.mp4")


@dataclass
class FrameEvaluation:
    """Computed metrics and alert state for a single processed frame."""

    face_detected: bool
    left_ear: float | None
    right_ear: float | None
    average_ear: float | None
    mar: float | None
    closed: bool
    closed_seconds: float
    perclos: float
    ml_label: str
    ml_confidence: float
    alert_active: bool
    alert_triggered: bool
    vehicle_standby: bool
    status_text: str


def discover_models(training_dir: Path = Path("training_data")) -> list[Path]:
    """Return available .joblib model files, prioritizing standard model names."""
    found: list[Path] = []
    for candidate in DEFAULT_MODEL_CANDIDATES:
        if candidate.exists():
            found.append(candidate)
    if training_dir.exists():
        for path in sorted(training_dir.glob("*.joblib")):
            if path not in found:
                found.append(path)
    return found


def load_model_bundle(model_path: Path) -> dict | None:
    """Load a trained joblib model bundle if it exists."""
    if not model_path.exists():
        return None
    bundle = joblib.load(model_path)
    if "model" not in bundle:
        raise ValueError(f"Invalid model bundle (missing 'model' key): {model_path}")
    return bundle


def compute_window_features(
    ear_history: list[float | None],
    mar_history: list[float | None],
    face_history: list[bool],
    ear_threshold: float,
) -> np.ndarray | None:
    """Compute the 10 temporal window features matching train_facial_features.py."""
    ear_arr = np.array(
        [np.nan if v is None else float(v) for v in ear_history], dtype=float
    )
    usable_ear = ear_arr[np.isfinite(ear_arr)]
    if len(usable_ear) == 0:
        return None

    mar_arr = np.array(
        [np.nan if v is None else float(v) for v in mar_history], dtype=float
    )
    usable_mar = mar_arr[np.isfinite(mar_arr)]

    closed_mask = ear_arr < ear_threshold
    valid_mask = np.isfinite(ear_arr)
    closed_fraction = float(np.nanmean(closed_mask[valid_mask]))
    closed_run_max = float(longest_true_run(closed_mask[valid_mask]))
    face_fraction = float(np.mean(np.array(face_history, dtype=float)))

    features = [
        float(usable_ear.mean()),
        float(usable_ear.std()),
        float(usable_ear.min()),
        float(usable_ear.max()),
        float(usable_mar.mean()) if len(usable_mar) else 0.0,
        float(usable_mar.std()) if len(usable_mar) else 0.0,
        float(usable_mar.max()) if len(usable_mar) else 0.0,
        face_fraction,
        closed_fraction,
        closed_run_max,
    ]
    return np.asarray([features], dtype=float)


class DriverMonitorState:
    """Tracks temporal eye/mouth windows, ML predictions, and vehicle speed gating."""

    def __init__(
        self,
        window_size: int = 30,
        ear_threshold: float = 0.21,
        alert_seconds: float = 2.0,
        perclos_window: float = 60.0,
        perclos_threshold: float = 0.40,
        alert_cooldown: float = 4.0,
        min_vehicle_speed: float = 20.0,
    ) -> None:
        self.window_size = window_size
        self.ear_threshold = ear_threshold
        self.alert_seconds = alert_seconds
        self.perclos_window = perclos_window
        self.perclos_threshold = perclos_threshold
        self.alert_cooldown = alert_cooldown
        self.min_vehicle_speed = min_vehicle_speed

        self.ear_buffer: deque[float | None] = deque(maxlen=window_size)
        self.mar_buffer: deque[float | None] = deque(maxlen=window_size)
        self.face_buffer: deque[bool] = deque(maxlen=window_size)
        self.closure_history: deque[tuple[float, bool]] = deque()

        self.closed_seconds = 0.0
        self.alert_active = False
        self.last_alert_time = -999.0
        self.started_at: float | None = None

    def reset(self) -> None:
        self.ear_buffer.clear()
        self.mar_buffer.clear()
        self.face_buffer.clear()
        self.closure_history.clear()
        self.closed_seconds = 0.0
        self.alert_active = False
        self.last_alert_time = -999.0
        self.started_at = None

    def update(
        self,
        timestamp: float,
        dt: float,
        face_detected: bool,
        left_ear: float | None,
        right_ear: float | None,
        mar: float | None,
        vehicle_speed: float,
        model_bundle: dict | None = None,
    ) -> FrameEvaluation:
        if self.started_at is None:
            self.started_at = timestamp

        average_ear = (
            (left_ear + right_ear) / 2.0
            if (face_detected and left_ear is not None and right_ear is not None)
            else None
        )
        closed = bool(average_ear is not None and average_ear < self.ear_threshold)

        if closed:
            self.closed_seconds += max(0.0, dt)
        else:
            self.closed_seconds = 0.0

        self.ear_buffer.append(average_ear)
        self.mar_buffer.append(mar if face_detected else None)
        self.face_buffer.append(face_detected)

        self.closure_history.append((timestamp, closed))
        while (
            self.closure_history
            and timestamp - self.closure_history[0][0] > self.perclos_window
        ):
            self.closure_history.popleft()

        perclos = sum(v for _, v in self.closure_history) / len(self.closure_history)
        perclos_ready = (timestamp - self.started_at) >= min(self.perclos_window, 10.0)

        ml_label = "warming_up"
        ml_confidence = 0.0
        if model_bundle is not None and len(self.ear_buffer) >= 5:
            features = compute_window_features(
                list(self.ear_buffer),
                list(self.mar_buffer),
                list(self.face_buffer),
                self.ear_threshold,
            )
            if features is not None:
                model = model_bundle["model"]
                ml_label = str(model.predict(features)[0])
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(features)[0]
                    ml_confidence = float(np.max(probs))

        raw_should_alert = should_alert(
            self.closed_seconds,
            perclos,
            self.alert_seconds,
            self.perclos_threshold,
            perclos_ready=perclos_ready,
        ) or (ml_label == "eye_closed" and ml_confidence >= 0.80 and closed)

        speed_active = vehicle_speed >= self.min_vehicle_speed
        vehicle_standby = raw_should_alert and not speed_active
        alert_now = raw_should_alert and speed_active

        alert_triggered = False
        if alert_now and not self.alert_active:
            if timestamp - self.last_alert_time >= self.alert_cooldown:
                alert_triggered = True
                self.last_alert_time = timestamp
        self.alert_active = alert_now

        if not face_detected:
            status_text = "NO FACE DETECTED"
        elif alert_now:
            status_text = "DROWSINESS ALERT: WAKE UP!"
        elif vehicle_standby:
            status_text = "EYES CLOSED (VEHICLE PARKED)"
        elif closed:
            status_text = f"EYES CLOSED ({self.closed_seconds:.1f}s)"
        elif ml_label == "yawning":
            status_text = "YAWNING DETECTED"
        else:
            status_text = "DRIVER ALERT"

        return FrameEvaluation(
            face_detected=face_detected,
            left_ear=left_ear,
            right_ear=right_ear,
            average_ear=average_ear,
            mar=mar,
            closed=closed,
            closed_seconds=self.closed_seconds,
            perclos=perclos,
            ml_label=ml_label,
            ml_confidence=ml_confidence,
            alert_active=alert_now,
            alert_triggered=alert_triggered,
            vehicle_standby=vehicle_standby,
            status_text=status_text,
        )


def play_alarm_beep() -> None:
    """Play a non-blocking warning beep on Windows."""
    if winsound is None:
        return

    def _beep() -> None:
        try:
            winsound.Beep(1200, 350)
        except RuntimeError:
            pass

    threading.Thread(target=_beep, daemon=True).start()


class DriverGuardApp:
    """Tkinter desktop prototype for DriverGuard-AI."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("DriverGuard-AI | Driver Alertness Prototype")
        self.root.geometry("1180x720")
        self.root.minsize(1020, 640)
        self.root.configure(bg="#111827")

        self.models = discover_models()
        self.model_bundle: dict | None = None
        self.monitor = DriverMonitorState()

        self.capture: cv2.VideoCapture | None = None
        self.face_mesh = None
        self.running = False
        self.last_frame_time = time.monotonic()
        self.photo_image: ImageTk.PhotoImage | None = None

        self._build_variables()
        self._build_ui()
        self._load_selected_model()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_variables(self) -> None:
        model_names = [str(p) for p in self.models] or ["(No .joblib model found)"]
        self.model_var = tk.StringVar(value=model_names[0])
        self.source_var = tk.StringVar(value="Webcam")
        self.camera_index_var = tk.IntVar(value=0)
        self.video_path_var = tk.StringVar(
            value=str(DEFAULT_VIDEO_PATH) if DEFAULT_VIDEO_PATH.exists() else ""
        )

        self.ear_threshold_var = tk.DoubleVar(value=0.21)
        self.alert_seconds_var = tk.DoubleVar(value=2.0)
        self.speed_var = tk.DoubleVar(value=60.0)
        self.sound_enabled_var = tk.BooleanVar(value=True)

        self.status_banner_var = tk.StringVar(value="READY - Press Start Monitoring")
        self.ear_value_var = tk.StringVar(value="EAR: --")
        self.mar_value_var = tk.StringVar(value="MAR: --")
        self.closed_value_var = tk.StringVar(value="Closed: 0.0 s")
        self.perclos_value_var = tk.StringVar(value="PERCLOS: 0.0%")
        self.ml_value_var = tk.StringVar(value="ML Model: --")
        self.vehicle_value_var = tk.StringVar(value="Vehicle: 60 km/h (Armed)")

    def _build_ui(self) -> None:
        container = tk.Frame(self.root, bg="#111827", padx=14, pady=14)
        container.pack(fill=tk.BOTH, expand=True)

        # Left panel: video feed
        left = tk.Frame(container, bg="#0b1220", bd=1, relief=tk.SOLID)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        self.status_label = tk.Label(
            left,
            textvariable=self.status_banner_var,
            font=("Segoe UI", 14, "bold"),
            bg="#1f2937",
            fg="#f9fafb",
            pady=10,
        )
        self.status_label.pack(fill=tk.X)

        self.video_label = tk.Label(
            left,
            text="Select Webcam or Video File and click Start Monitoring",
            font=("Segoe UI", 12),
            bg="#0b1220",
            fg="#9ca3af",
        )
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        footer = tk.Label(
            left,
            text="Experimental Diploma Prototype — Not a certified medical or vehicle safety device.",
            font=("Segoe UI", 9),
            bg="#111827",
            fg="#fca5a5",
            pady=4,
        )
        footer.pack(fill=tk.X)

        # Right panel: controls & telemetry
        right = tk.Frame(container, bg="#1f2937", width=370, padx=14, pady=14)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        tk.Label(
            right,
            text="DriverGuard-AI Control Panel",
            font=("Segoe UI", 13, "bold"),
            bg="#1f2937",
            fg="#ffffff",
        ).pack(anchor="w", pady=(0, 10))

        # Model selection
        tk.Label(
            right, text="Trained Model (.joblib)", bg="#1f2937", fg="#d1d5db"
        ).pack(anchor="w")
        model_values = [str(p) for p in self.models] or ["(No .joblib model found)"]
        model_combo = ttk.Combobox(
            right, textvariable=self.model_var, values=model_values, state="readonly"
        )
        model_combo.pack(fill=tk.X, pady=(2, 8))
        model_combo.bind("<<ComboboxSelected>>", lambda _e: self._load_selected_model())

        # Source selection
        tk.Label(right, text="Input Source", bg="#1f2937", fg="#d1d5db").pack(
            anchor="w"
        )
        source_frame = tk.Frame(right, bg="#1f2937")
        source_frame.pack(fill=tk.X, pady=(2, 6))
        ttk.Radiobutton(
            source_frame, text="Webcam", variable=self.source_var, value="Webcam"
        ).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Radiobutton(
            source_frame,
            text="Video File",
            variable=self.source_var,
            value="Video File",
        ).pack(side=tk.LEFT)

        file_row = tk.Frame(right, bg="#1f2937")
        file_row.pack(fill=tk.X, pady=(0, 10))
        tk.Entry(file_row, textvariable=self.video_path_var).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6)
        )
        tk.Button(file_row, text="Browse", command=self._browse_video).pack(
            side=tk.RIGHT
        )

        # Start / Stop buttons
        btn_row = tk.Frame(right, bg="#1f2937")
        btn_row.pack(fill=tk.X, pady=(0, 12))
        self.start_btn = tk.Button(
            btn_row,
            text="Start Monitoring",
            bg="#10b981",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            command=self.start_monitoring,
            pady=6,
        )
        self.start_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.stop_btn = tk.Button(
            btn_row,
            text="Stop",
            bg="#ef4444",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            command=self.stop_monitoring,
            state=tk.DISABLED,
            pady=6,
        )
        self.stop_btn.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        # Telemetry metrics
        metrics = tk.LabelFrame(
            right,
            text="Live Telemetry",
            bg="#1f2937",
            fg="#93c5fd",
            padx=10,
            pady=8,
        )
        metrics.pack(fill=tk.X, pady=(0, 10))
        for var in (
            self.ear_value_var,
            self.mar_value_var,
            self.closed_value_var,
            self.perclos_value_var,
            self.ml_value_var,
            self.vehicle_value_var,
        ):
            tk.Label(
                metrics,
                textvariable=var,
                bg="#1f2937",
                fg="#f3f4f6",
                font=("Consolas", 10),
                anchor="w",
            ).pack(fill=tk.X, pady=1)

        # Vehicle simulator & thresholds
        sim = tk.LabelFrame(
            right,
            text="Vehicle & Alert Settings",
            bg="#1f2937",
            fg="#93c5fd",
            padx=10,
            pady=8,
        )
        sim.pack(fill=tk.X, pady=(0, 10))

        tk.Label(
            sim, text="Simulated Vehicle Speed (km/h)", bg="#1f2937", fg="#d1d5db"
        ).pack(anchor="w")
        tk.Scale(
            sim,
            from_=0,
            to=120,
            orient=tk.HORIZONTAL,
            variable=self.speed_var,
            bg="#1f2937",
            fg="#f9fafb",
            highlightthickness=0,
        ).pack(fill=tk.X)

        tk.Label(sim, text="EAR Threshold", bg="#1f2937", fg="#d1d5db").pack(
            anchor="w"
        )
        tk.Scale(
            sim,
            from_=0.15,
            to=0.30,
            resolution=0.01,
            orient=tk.HORIZONTAL,
            variable=self.ear_threshold_var,
            bg="#1f2937",
            fg="#f9fafb",
            highlightthickness=0,
        ).pack(fill=tk.X)

        tk.Label(
            sim, text="Sustained Closure Alert (seconds)", bg="#1f2937", fg="#d1d5db"
        ).pack(anchor="w")
        tk.Scale(
            sim,
            from_=1.0,
            to=5.0,
            resolution=0.5,
            orient=tk.HORIZONTAL,
            variable=self.alert_seconds_var,
            bg="#1f2937",
            fg="#f9fafb",
            highlightthickness=0,
        ).pack(fill=tk.X)

        ttk.Checkbutton(
            sim, text="Enable Audio Alarm", variable=self.sound_enabled_var
        ).pack(anchor="w", pady=(4, 0))

        # Event log
        tk.Label(right, text="Alert Event Log", bg="#1f2937", fg="#d1d5db").pack(
            anchor="w"
        )
        self.log_box = tk.Text(
            right,
            height=6,
            bg="#111827",
            fg="#e5e7eb",
            font=("Consolas", 9),
            state=tk.DISABLED,
        )
        self.log_box.pack(fill=tk.BOTH, expand=True, pady=(2, 0))

    def _log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.insert(tk.END, f"[{stamp}] {message}\n")
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def _browse_video(self) -> None:
        selected = filedialog.askopenfilename(
            title="Select Driver Video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
        )
        if selected:
            self.video_path_var.set(selected)
            self.source_var.set("Video File")

    def _load_selected_model(self) -> None:
        selected = Path(self.model_var.get())
        if not selected.exists():
            self.model_bundle = None
            self._log("No .joblib model loaded; using EAR/PERCLOS rules.")
            return
        try:
            self.model_bundle = load_model_bundle(selected)
            classes = getattr(self.model_bundle["model"], "classes_", [])
            self._log(f"Loaded model: {selected.name} ({', '.join(map(str, classes))})")
        except (OSError, ValueError) as err:
            self.model_bundle = None
            self._log(f"Model load error: {err}")

    def start_monitoring(self) -> None:
        if self.running:
            return

        if self.source_var.get() == "Webcam":
            cap = cv2.VideoCapture(self.camera_index_var.get())
            source_desc = f"Webcam {self.camera_index_var.get()}"
        else:
            video_path = Path(self.video_path_var.get())
            if not video_path.exists():
                self._log(f"Video not found: {video_path}")
                self.status_banner_var.set("Video file not found")
                return
            cap = cv2.VideoCapture(str(video_path))
            source_desc = video_path.name

        if not cap.isOpened():
            cap.release()
            self._log(f"Could not open {source_desc}")
            self.status_banner_var.set(f"Could not open {source_desc}")
            return

        self.capture = cap
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.monitor.reset()
        self.last_frame_time = time.monotonic()
        self.running = True
        self.start_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)
        self._log(f"Started monitoring: {source_desc}")
        self._process_next_frame()

    def stop_monitoring(self) -> None:
        self.running = False
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        if self.face_mesh is not None:
            self.face_mesh.close()
            self.face_mesh = None
        self.start_btn.configure(state=tk.NORMAL)
        self.stop_btn.configure(state=tk.DISABLED)
        self.status_banner_var.set("STOPPED")
        self.status_label.configure(bg="#1f2937", fg="#f9fafb")

    def _process_next_frame(self) -> None:
        if not self.running or self.capture is None or self.face_mesh is None:
            return

        success, frame = self.capture.read()
        if not success:
            if self.source_var.get() == "Video File":
                self._log("Reached end of video file.")
                self.stop_monitoring()
            else:
                self.root.after(30, self._process_next_frame)
            return

        now = time.monotonic()
        dt = now - self.last_frame_time
        self.last_frame_time = now

        self.monitor.ear_threshold = float(self.ear_threshold_var.get())
        self.monitor.alert_seconds = float(self.alert_seconds_var.get())
        speed = float(self.speed_var.get())

        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)

        face_detected = False
        left_ear = None
        right_ear = None
        mar = None

        if result.multi_face_landmarks:
            face_detected = True
            landmarks = result.multi_face_landmarks[0].landmark
            left_pts = landmarks_for_eye(landmarks, LEFT_EYE_LANDMARKS, width, height)
            right_pts = landmarks_for_eye(landmarks, RIGHT_EYE_LANDMARKS, width, height)
            left_ear = eye_aspect_ratio(left_pts)
            right_ear = eye_aspect_ratio(right_pts)
            mar = mouth_aspect_ratio(landmarks, width, height)

            eye_color = (
                (0, 0, 255)
                if ((left_ear + right_ear) / 2.0) < self.monitor.ear_threshold
                else (0, 220, 0)
            )
            for x, y in left_pts + right_pts:
                cv2.circle(frame, (int(x), int(y)), 2, eye_color, -1)

        evaluation = self.monitor.update(
            timestamp=now,
            dt=dt,
            face_detected=face_detected,
            left_ear=left_ear,
            right_ear=right_ear,
            mar=mar,
            vehicle_speed=speed,
            model_bundle=self.model_bundle,
        )

        self._update_ui_from_evaluation(frame, evaluation, speed)
        self.root.after(15, self._process_next_frame)

    def _update_ui_from_evaluation(
        self, frame: np.ndarray, ev: FrameEvaluation, speed: float
    ) -> None:
        self.status_banner_var.set(ev.status_text)
        if ev.alert_active:
            self.status_label.configure(bg="#b91c1c", fg="#ffffff")
        elif ev.vehicle_standby or ev.closed:
            self.status_label.configure(bg="#b45309", fg="#ffffff")
        elif ev.face_detected:
            self.status_label.configure(bg="#047857", fg="#ffffff")
        else:
            self.status_label.configure(bg="#374151", fg="#f9fafb")

        if ev.average_ear is None:
            self.ear_value_var.set("EAR: --")
            self.mar_value_var.set("MAR: --")
        else:
            self.ear_value_var.set(
                f"EAR: {ev.average_ear:.3f} (L {ev.left_ear:.2f} / R {ev.right_ear:.2f})"
            )
            self.mar_value_var.set(f"MAR: {ev.mar:.3f}")

        self.closed_value_var.set(f"Closed: {ev.closed_seconds:.1f} s")
        self.perclos_value_var.set(f"PERCLOS: {ev.perclos * 100:.1f}%")
        self.ml_value_var.set(
            f"ML Model: {ev.ml_label} ({ev.ml_confidence * 100:.0f}%)"
        )
        armed_text = "Armed" if speed >= self.monitor.min_vehicle_speed else "Parked"
        self.vehicle_value_var.set(f"Vehicle: {speed:.0f} km/h ({armed_text})")

        if ev.alert_triggered:
            self._log(
                f"ALERT @ {speed:.0f} km/h | Closed={ev.closed_seconds:.1f}s | ML={ev.ml_label}"
            )
            if self.sound_enabled_var.get():
                play_alarm_beep()

        # Fit video frame into display area
        rgb_display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_display)
        label_w = max(self.video_label.winfo_width(), 640)
        label_h = max(self.video_label.winfo_height(), 480)
        pil_img.thumbnail((label_w - 10, label_h - 10))
        self.photo_image = ImageTk.PhotoImage(image=pil_img)
        self.video_label.configure(image=self.photo_image, text="")

    def on_close(self) -> None:
        self.stop_monitoring()
        self.root.destroy()


def main() -> int:
    root = tk.Tk()
    DriverGuardApp(root)
    root.lift()
    root.attributes("-topmost", True)
    root.after(500, lambda: root.attributes("-topmost", False))
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
