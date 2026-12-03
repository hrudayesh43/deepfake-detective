
import cv2
import csv
from pathlib import Path

# ==========================================
# DEEPFAKE DETECTIVE - FACE PREPROCESSING
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = PROJECT_ROOT / "dataset" / "raw" / "faceforensics"
OUTPUT_ROOT = PROJECT_ROOT / "dataset" / "processed"

IMAGE_SIZE = (224, 224)
FRAME_INTERVAL_SECONDS = 1
MAX_FRAMES_PER_VIDEO = 20
PADDING_RATIO = 0.20

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

# ==========================================
# LOAD FACE DETECTOR
# ==========================================

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if FACE_CASCADE.empty():
    raise RuntimeError("Failed to load Haar Cascade face detector.")

# ==========================================
# FACE DETECTION AND CROPPING
# ==========================================

def detect_largest_face(frame):

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(50, 50)
    )

    if len(faces) == 0:
        return None

    # Select largest detected face
    x, y, w, h = max(
        faces,
        key=lambda box: box[2] * box[3]
    )

    height, width = frame.shape[:2]

    # Add padding around the face
    pad_x = int(w * PADDING_RATIO)
    pad_y = int(h * PADDING_RATIO)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)

    x2 = min(width, x + w + pad_x)
    y2 = min(height, y + h + pad_y)

    face_crop = frame[y1:y2, x1:x2]

    if face_crop.size == 0:
        return None

    resized_face = cv2.resize(
        face_crop,
        IMAGE_SIZE,
        interpolation=cv2.INTER_AREA
    )

    return resized_face


# ==========================================
# PROCESS INDIVIDUAL VIDEO
# ==========================================

def process_video(video_path, label, writer):

    video = cv2.VideoCapture(str(video_path))

    if not video.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return 0, 0

    fps = video.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        print(f"[ERROR] Invalid FPS: {video_path.name}")
        video.release()
        return 0, 0

    frame_interval = max(
        1,
        round(fps * FRAME_INTERVAL_SECONDS)
    )

    video_id = video_path.stem

    output_dir = OUTPUT_ROOT / label / video_id
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_number = 0
    saved_count = 0
    failed_count = 0

    while saved_count < MAX_FRAMES_PER_VIDEO:

        success, frame = video.read()

        if not success:
            break

        if frame_number % frame_interval == 0:

            face = detect_largest_face(frame)

            if face is not None:

                filename = (
                    f"{video_id}_frame_{frame_number:06d}.jpg"
                )

                output_path = output_dir / filename

                saved = cv2.imwrite(
                    str(output_path),
                    face,
                    [cv2.IMWRITE_JPEG_QUALITY, 95]
                )

                if saved:

                    saved_count += 1

                    writer.writerow([
                        label,
                        video_id,
                        frame_number,
                        str(output_path.relative_to(PROJECT_ROOT))
                    ])

                else:
                    failed_count += 1

            else:
                failed_count += 1

        frame_number += 1

    video.release()

    print(
        f"[DONE] {video_path.name} | "
        f"Faces saved: {saved_count} | "
        f"Failed detections/saves: {failed_count}"
    )

    return saved_count, failed_count


# ==========================================
# MAIN DATASET PROCESSING
# ==========================================

def main():

    print("\n====================================")
    print(" DEEPFAKE DETECTIVE PREPROCESSING")
    print("====================================\n")

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_ROOT}"
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    total_videos = 0
    total_saved = 0
    total_failed = 0

    report_path = OUTPUT_ROOT / "preprocessing_report.csv"

    with open(
        report_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "label",
            "video_id",
            "frame_number",
            "image_path"
        ])

        dataset_categories = {

            "real": (
                DATASET_ROOT /
                "original_sequences" /
                "youtube" /
                "c40" /
                "videos"
            ),

            "fake": (
                DATASET_ROOT /
                "manipulated_sequences" /
                "Deepfakes" /
                "c40" /
                "videos"
            )
        }

        for label, search_root in dataset_categories.items():

            print(f"\nProcessing category: {label.upper()}")

            if not search_root.exists():

                print(f"[WARNING] Directory missing: {search_root}")
                continue

            video_files = sorted(
                path for path in search_root.rglob("*")
                if path.is_file()
                and path.suffix.lower() in VIDEO_EXTENSIONS
            )

            print(f"Videos found: {len(video_files)}")

            for video_path in video_files:

                total_videos += 1

                saved, failed = process_video(
                    video_path,
                    label,
                    writer
                )

                total_saved += saved
                total_failed += failed

    print("\n====================================")
    print(" PREPROCESSING SUMMARY")
    print("====================================")

    print(f"Videos processed: {total_videos}")
    print(f"Faces saved: {total_saved}")
    print(f"Failed detections/saves: {total_failed}")

    print(f"\nOutput directory: {OUTPUT_ROOT}")
    print(f"Report generated: {report_path}")

    print("====================================\n")


if __name__ == "__main__":
    main()
