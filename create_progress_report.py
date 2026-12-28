"""Create a Word document summarizing the DriverGuard-AI project progress."""

from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


OUTPUT_PATH = Path("DriverGuard-AI_Project_Progress.docx")


def add_bullet(document: Document, text: str) -> None:
    document.add_paragraph(text, style="List Bullet")


def add_number(document: Document, text: str) -> None:
    document.add_paragraph(text, style="List Number")


def main() -> int:
    document = Document()

    styles = document.styles
    styles["Normal"].font.name = "Aptos"
    styles["Normal"].font.size = Pt(10.5)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("DriverGuard-AI")
    run.bold = True
    run.font.size = Pt(24)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle_run = subtitle.add_run("Project Progress Report")
    subtitle_run.font.size = Pt(16)

    date = document.add_paragraph()
    date.alignment = WD_ALIGN_PARAGRAPH.CENTER
    date.add_run("Prepared 28 December 2026")

    document.add_heading("1. Project Objective", level=1)
    document.add_paragraph(
        "DriverGuard-AI is a beginner-oriented computer-vision prototype for "
        "detecting facial states associated with driver alertness. The project "
        "began with per-frame eye landmark analysis and has progressed toward "
        "a small temporal machine-learning classifier."
    )

    document.add_heading("2. Initial EAR Prototype", level=1)
    document.add_paragraph(
        "The existing prototype uses MediaPipe FaceMesh to locate facial landmarks "
        "and calculates an Eye Aspect Ratio (EAR) from six points around each eye."
    )
    add_bullet(document, "Supports single-image analysis.")
    add_bullet(document, "Supports live webcam processing.")
    add_bullet(document, "Displays left and right EAR values.")
    add_bullet(document, "Marks both eyes closed, one eye closed, or eyes open.")
    add_bullet(document, "Uses an adjustable default threshold of 0.21.")
    add_bullet(document, "Saves annotated image output for photo analysis.")

    document.add_heading("3. Data Collection Tool", level=1)
    document.add_paragraph(
        "Added collect_facial_features.py to record consented, derived facial "
        "features rather than raw images or video."
    )
    add_bullet(document, "Left-eye EAR.")
    add_bullet(document, "Right-eye EAR.")
    add_bullet(document, "Average EAR.")
    add_bullet(document, "Mouth Aspect Ratio.")
    add_bullet(document, "Face-detected status.")
    add_bullet(document, "Participant ID and session label.")
    add_bullet(document, "Timestamp and frame sequence.")

    document.add_paragraph("Supported local session labels:")
    add_bullet(document, "alert")
    add_bullet(document, "eye_closed")
    add_bullet(document, "yawning")
    add_bullet(document, "distraction")

    document.add_heading("4. Temporal Feature Training Pipeline", level=1)
    document.add_paragraph(
        "Added train_facial_features.py to convert frame-level values into "
        "30-frame temporal windows."
    )
    add_bullet(document, "EAR mean, standard deviation, minimum, and maximum.")
    add_bullet(document, "Mouth ratio mean, standard deviation, and maximum.")
    add_bullet(document, "Face-detection fraction.")
    add_bullet(document, "Closed-eye fraction, similar to PERCLOS.")
    add_bullet(document, "Longest continuous closed-eye run.")
    add_bullet(document, "Balanced Random Forest classification.")
    add_bullet(document, "Leave-one-participant-out validation where multiple participants exist.")
    add_bullet(document, "Final model serialization with joblib.")

    document.add_heading("5. Public Dataset Investigation", level=1)
    document.add_paragraph(
        "We investigated Kaggle, Hugging Face, IEEE DataPort, Zenodo, NTHU Drowsy "
        "Driver Detection, YawDD, UTA-RLDD, DMD, and eye-state datasets."
    )
    add_bullet(document, "The Nyvantran drowsy-driver dataset was not selected because it is approximately 303 GB.")
    add_bullet(document, "The MichalMlodawski closed/open-eye dataset was selected as a bounded 5 GB experiment.")
    add_bullet(document, "This source is licensed under ODC Attribution.")
    add_bullet(document, "It contains 126,560 training examples stored in Parquet shards.")

    document.add_heading("6. External Dataset Extraction", level=1)
    document.add_paragraph(
        "Added extract_external_eye_data.py to download selected source shards, "
        "process images with MediaPipe, and save only derived features."
    )
    add_bullet(document, "Streaming and local shard loading were evaluated.")
    add_bullet(document, "The Parquet Image_data schema was inspected and corrected.")
    add_bullet(document, "The extractor was made to balance open-eye and closed-eye samples.")
    add_bullet(document, "Download ranges were used to separate the dataset's partitioned closed-eye and open-eye shards.")
    add_bullet(document, "Raw source images were not saved as project training images.")

    document.add_heading("7. Dataset and Training Results", level=1)
    add_bullet(document, "A 500-row extraction succeeded in the smoke test.")
    add_bullet(document, "A 5,000-row balanced extraction succeeded.")
    add_bullet(document, "Final sample contained 2,500 open-eye rows.")
    add_bullet(document, "Final sample contained 2,500 closed-eye rows.")
    add_bullet(document, "All 5,000 extracted rows had valid face detection.")
    add_bullet(document, "No source images were skipped in the final extraction.")
    add_bullet(document, "The final model was saved as training_data/facial_state_model.joblib.")

    document.add_heading("8. Dependency and Documentation Updates", level=1)
    add_bullet(document, "Updated requirements.txt with OpenCV, NumPy, scikit-learn, pandas, joblib, datasets, PyArrow, and Word-report support.")
    add_bullet(document, "Updated README.md with collection, external dataset, training, and safety instructions.")
    add_bullet(document, "Updated .gitignore to exclude training_data and external_data.")
    add_bullet(document, "Added a Word-report generation script.")

    document.add_heading("9. Tests", level=1)
    document.add_paragraph(
        "Updated test_eye_closure_demo.py and ran the complete unittest suite."
    )
    add_bullet(document, "Higher EAR for an open eye.")
    add_bullet(document, "Lower EAR for a closed eye.")
    add_bullet(document, "Wrong landmark count is rejected.")
    add_bullet(document, "Zero-width eye landmarks are rejected.")
    add_bullet(document, "Longest closed-eye run is measured correctly.")
    add_bullet(document, "One-window temporal feature extraction works.")
    document.add_paragraph("Final test result: 5 tests passed.")

    document.add_heading("10. Commands Used", level=1)
    document.add_heading("Collect local features", level=2)
    document.add_paragraph(
        ".\\.venv\\Scripts\\python.exe collect_facial_features.py "
        "--participant person01 --label alert --duration 20",
        style="Normal",
    )

    document.add_heading("Extract external features", level=2)
    document.add_paragraph(
        ".\\.venv\\Scripts\\python.exe extract_external_eye_data.py "
        "--max-rows 5000 --shard-ranges \"1-50,1000-1049\"",
        style="Normal",
    )

    document.add_heading("Train the model", level=2)
    document.add_paragraph(
        ".\\.venv\\Scripts\\python.exe train_facial_features.py "
        "training_data\\external_features.csv",
        style="Normal",
    )

    document.add_heading("Run tests", level=2)
    document.add_paragraph(
        ".\\.venv\\Scripts\\python.exe -m unittest",
        style="Normal",
    )

    document.add_heading("11. Current Limitations", level=1)
    add_bullet(document, "The external dataset is made of static eye images, not real driving sequences.")
    add_bullet(document, "It does not establish medical or real-world drowsiness.")
    add_bullet(document, "External rows lacked real participant identities.")
    add_bullet(document, "Leave-one-participant-out validation was therefore not possible for the external set.")
    add_bullet(document, "EAR varies with camera angle, lighting, glasses, and facial anatomy.")
    add_bullet(document, "The absolute 0.21 threshold is a starting value, not a universal threshold.")
    add_bullet(document, "The prototype must not be used as a safety-critical driving system.")

    document.add_heading("12. Recommended Next Steps", level=1)
    add_number(document, "Collect consented local webcam sessions from several participants.")
    add_number(document, "Record separate sessions for alert, blinking, closed eyes, yawning, and distraction.")
    add_number(document, "Collect glasses, no-glasses, low-light, and varied-angle sessions.")
    add_number(document, "Combine local and external features only after source and label quality checks.")
    add_number(document, "Evaluate by participant rather than by frame.")
    add_number(document, "Add yawning and distraction datasets.")
    add_number(document, "Use calibration for each person before production-like testing.")
    add_number(document, "Measure false-alarm and missed-alert rates, not only accuracy.")
    add_number(document, "Keep the system clearly labeled as an experimental prototype.")

    document.add_heading("Overall Summary", level=1)
    document.add_paragraph(
        "Today, DriverGuard-AI progressed from a single-frame EAR demo into a "
        "dataset-aware prototype pipeline. The project now has feature collection, "
        "temporal window generation, public-dataset extraction, Random Forest "
        "training, model serialization, documentation, and tests. The next major "
        "milestone is validating the system using diverse, real, consented "
        "participant recordings."
    )

    document.save(OUTPUT_PATH)
    print(f"Created: {OUTPUT_PATH.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
