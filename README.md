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

## Limitations

This exercise cannot tell whether a person is drowsy. A single closed-eye
moment is not evidence of drowsiness, and the score is not calibrated for every
person or camera. Later stages can measure eye closure over time, but the
result must remain a prototype and not be relied on for safe driving.
