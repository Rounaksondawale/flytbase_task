"""For each frame: add one row per tracked object to the database and
save the frame with bounding boxes and track IDs.

python live_table.py        (run from the code folder)
"""
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import torch
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "data" / "clip_01.mp4"
WEIGHTS = ROOT / "code" / "yolo11s.pt"
DB = ROOT / "output" / "tracking.db"
FRAMES_DIR = ROOT / "output" / "frames"
WANTED = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}
# camera looking straight down: a model trained on aerial images. It knows vehicles
# only (no people), in two sizes, which are stored as car and truck.
TOPDOWN = False
TOPDOWN_WEIGHTS = ROOT / "code" / "yolo11s-obb.pt"
TOPDOWN_NAMES = {"small vehicle": "car", "large vehicle": "truck"}

SCHEMA = """
CREATE TABLE detections (
    id       INTEGER PRIMARY KEY,
    frame    INTEGER NOT NULL,
    time_s   REAL    NOT NULL,
    track_id INTEGER NOT NULL,
    object   TEXT    NOT NULL,
    conf     REAL    NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL
);
CREATE INDEX ix_frame ON detections(frame);
CREATE INDEX ix_object ON detections(object);
"""


def detect(frame, model, tracker):
    """Tracked objects in one frame. Frames must be given in video order."""
    result = get_sliced_prediction(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), model,
        slice_height=640, slice_width=640,
        overlap_height_ratio=0.2, overlap_width_ratio=0.2, verbose=0)
    preds = [p for p in result.object_prediction_list if p.category.name in WANTED]
    if not preds:
        return tracker.update_with_detections(sv.Detections.empty())
    return tracker.update_with_detections(sv.Detections(
        xyxy=np.array([p.bbox.to_xyxy() for p in preds], dtype=float),
        confidence=np.array([p.score.value for p in preds]),
        class_id=np.array([p.category.id for p in preds])))


def detect_topdown(frame, model, tracker):
    """Like detect(), for a straight-down view."""
    result = model.predict(frame, imgsz=1280, conf=0.25, verbose=False)[0]
    classes = result.obb.cls.cpu().numpy().astype(int)
    keep = np.array([result.names[c] in TOPDOWN_NAMES for c in classes], dtype=bool)
    if not keep.any():
        return tracker.update_with_detections(sv.Detections.empty())
    return tracker.update_with_detections(sv.Detections(
        xyxy=result.obb.xyxy.cpu().numpy()[keep].astype(float),
        confidence=result.obb.conf.cpu().numpy()[keep],
        class_id=classes[keep]))


def load_detector():
    """The detect function, its model and the class names for the chosen view."""
    if TOPDOWN:
        model = YOLO(str(TOPDOWN_WEIGHTS))
        return detect_topdown, model, {i: TOPDOWN_NAMES.get(n, n) for i, n in model.names.items()}
    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=str(WEIGHTS), confidence_threshold=0.25,
        device="cuda:0" if torch.cuda.is_available() else "cpu")
    return detect, model, model.model.names


def main(max_frames=None):
    cap = cv2.VideoCapture(str(VIDEO))
    assert cap.isOpened(), f"Cannot open {VIDEO}"
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    find, model, names = load_detector()
    tracker = sv.ByteTrack(frame_rate=round(fps))

    DB.parent.mkdir(exist_ok=True)
    FRAMES_DIR.mkdir(exist_ok=True)
    for old in FRAMES_DIR.glob("frame_*.jpg"):
        old.unlink()
    box_draw, label_draw = sv.BoxAnnotator(), sv.LabelAnnotator(text_scale=0.4)
    con = sqlite3.connect(DB)
    con.executescript("DROP TABLE IF EXISTS detections;" + SCHEMA)  # each run starts fresh

    frame_no = 0
    while max_frames is None or frame_no < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        found = find(frame, model, tracker)
        rows = [(frame_no, frame_no / fps, int(tid), names[int(cls)], float(conf), *box.tolist())
                for box, tid, cls, conf in zip(found.xyxy, found.tracker_id, found.class_id, found.confidence)]
        con.executemany(
            "INSERT INTO detections (frame, time_s, track_id, object, conf, x1, y1, x2, y2) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        con.commit()    # rows are readable as soon as the frame is done

        labels = [f"#{row[2]} {row[3]}" for row in rows]
        image = box_draw.annotate(frame, found)
        image = label_draw.annotate(image, found, labels=labels)
        cv2.imwrite(str(FRAMES_DIR / f"frame_{frame_no:05d}.jpg"), image)
        print(f"frame {frame_no}: added {len(rows)} rows")
        frame_no += 1

    cap.release()
    con.close()


if __name__ == "__main__":
    main()
