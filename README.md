# Eye-closure demo (stage 1)

This beginner project can check **one still photo** or show live eye landmarks
from a webcam. It calculates an eye-openness score, but does not track how long
the eyes stay closed or determine whether someone is drowsy.

> This is a learning demo, not a medical or driver-safety device.

## 1. Install Python

Use Python **3.12** for this project. MediaPipe does not currently have a
reliable Windows package for every Python version, and this avoids using the
Python 3.13 installation that may already be on your computer.

After installing Python 3.12, open PowerShell in this project folder and check:

```powershell
py -3.12 --version
```

## 2. Create a private project environment

Run these commands from the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The virtual environment (`.venv`) keeps this project's packages separate from
other Python projects. If PowerShell blocks activation, run this once in the
same PowerShell window, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 3. Try the webcam

With the virtual environment activated, run:

```powershell
python eye_closure_demo.py --webcam
```

Allow camera access if Windows asks. A window should show your camera feed,
eye landmarks, eye scores, and status. Press **Q** or **Esc** while that window
is selected to close it. The video is processed locally and is not saved.

The default camera number is `0`, which is usually the built-in laptop camera.
If you have more than one camera and the wrong one opens, try another number:

```powershell
python eye_closure_demo.py --webcam --camera 1
```

If the camera cannot open, check Windows camera privacy permissions and close
other apps that may be using it. To use the laptop camera, place the computer
on a desk and look toward the camera; do not test while driving.

## 4. Try a photo instead

Put a clear photo in the project folder, for example `face.jpg`. Use a
front-facing, well-lit photo where the face is not too small.

```powershell
python eye_closure_demo.py face.jpg
```

The script prints scores and saves `annotated_image.jpg`. To choose another
output name or threshold:

```powershell
python eye_closure_demo.py face.jpg --output results\face_checked.jpg --threshold 0.21
```

The photo version saves `annotated_image.jpg`. Green points mean the eye score
is at or above the threshold; red points mean it is below. If no face is found,
try a clearer, front-facing image with better lighting.

## What the code is doing

1. **Find a face:** MediaPipe estimates facial landmarks in the photo.
2. **Select eye points:** The script picks six known points around each eye.
3. **Calculate eye aspect ratio (EAR):** It compares the eye's vertical opening
   with its horizontal width. A more closed-looking eye generally has a smaller
   score.
4. **Compare with a threshold:** A score below `0.21` is marked as closed.
   This is a starting point, not a universal value; camera angle, lighting, and
   individual faces can change the score.
5. **Show the result:** OpenCV draws the points and status on the photo or
   displays them on the live webcam feed.

## Run the small math tests

These tests do not need MediaPipe or OpenCV:

```powershell
python -m unittest
```

They check that a more open eye gets a higher score and that invalid landmark
input is rejected.

## Stage 2: collect facial features

The collection tool records only derived feature values and consented participant
labels; it does not save webcam images or video.

```powershell
python collect_facial_features.py --participant person01 --label alert --duration 20
python collect_facial_features.py --participant person01 --label eye_closed --duration 20
python collect_facial_features.py --participant person01 --label yawning --duration 20
python collect_facial_features.py --participant person01 --label distraction --duration 20
```

Repeat the sessions with different participants. Record `eye_closed` safely with
eyes closed while stationary and not while driving.

Train and evaluate a small window-based classifier:

```powershell
python train_facial_features.py
```

The trainer performs leave-one-participant-out evaluation when at least two
participants are available, preventing frames from the same person from leaking
between training and testing.

## Optional external eye-state data

The following command streams a bounded sample from the public closed/open-eye
dataset under the ODC Attribution License. It does not save raw source images:

```powershell
python extract_external_eye_data.py --max-rows 5000
python train_facial_features.py training_data\external_features.csv
```

External images are not the same as in-cabin driver footage. They should be used
only as supplementary eye-state data and evaluated separately from real local
recordings.

## Prototype sustained-eye-closure alert

Run the alert prototype on a recorded video:

```powershell
python drowsiness_alert.py test_videos\driver_microsleep2_annotated.mp4 --alert-seconds 1
```

The script writes an annotated video and frame-level CSV report. The alert fires
after either the estimated eye aspect ratio stays below the configured threshold
for the selected duration or PERCLOS exceeds the configured percentage in the
selected time window. Alerts have a configurable cooldown to prevent repeated
notifications. The default is a 2-second sustained closure or 40% PERCLOS over
60 seconds, with a 5-second cooldown.

This is an experimental indicator only, not a drowsiness classifier or
vehicle-safety device.

The included public test video is from the
[Simuletic Driver Drowsiness Monitoring Dataset](https://huggingface.co/datasets/Simuletic/Driver_Drowsiness_Monitoring_Detection_Dataset)
and is licensed under CC BY-NC-SA 4.0. Attribute Simuletic, identify changes,
and keep derivative test content under the applicable ShareAlike terms.

## Desktop prototype application

Launch the interactive desktop application (combines live webcam or test video,
your trained `.joblib` model, sustained-closure/PERCLOS alerts, audio alarm, and
a simulated vehicle-speed gate):

```powershell
python driverguard_app.py
```

## Limitations

This exercise cannot tell whether a person is drowsy. A single closed-eye
moment is not evidence of drowsiness, and the score is not calibrated for every
person or camera. Later stages can measure eye closure over time, but the
result must remain a prototype and not be relied on for safe driving.
