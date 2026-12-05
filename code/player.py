"""Build a browser-playable video (play.webm) from the annotated frames.

python player.py          for the original clip
run.py does this by itself for other videos.
"""
import sqlite3
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent


def relabel(video, folder):
    """Redraw the saved frames so each box carries the same name as in the log.
    Needs enrich.py to have run, because that is what gives the names."""
    con = sqlite3.connect(folder / "tracking.db")
    boxes = {}
    for frame, name, obj, *box in con.execute(
            "SELECT frame, entity_id, object, x1, y1, x2, y2 FROM detections"):
        boxes.setdefault(frame, []).append((f"{name} {obj}", [int(v) for v in box]))
    con.close()
    cap = cv2.VideoCapture(str(video))
    assert cap.isOpened(), f"Cannot open {video}"
    number = 0
    while True:
        ok, frame = cap.read()
        path = folder / "frames" / f"frame_{number:05d}.jpg"
        if not ok or not path.exists():
            break
        for text, (x1, y1, x2, y2) in boxes.get(number, []):
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 80, 160), 2)
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            top = max(y1 - h - 6, 0)
            cv2.rectangle(frame, (x1, top), (x1 + w + 4, top + h + 6), (255, 80, 160), -1)
            cv2.putText(frame, text, (x1 + 2, top + h + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(path), frame)
        number += 1
    cap.release()
    return number


def make(folder, fps):
    frames = sorted((folder / "frames").glob("frame_*.jpg"))
    assert frames, f"No frames in {folder}"
    height, width = cv2.imread(str(frames[0])).shape[:2]
    # at most 640 wide: this encoder is slow on large frames
    scale = min(1, 640 / width)
    width, height = int(width * scale) // 2 * 2, int(height * scale) // 2 * 2
    target = folder / "play.webm"
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"VP80"), fps, (width, height))
    assert writer.isOpened(), "This OpenCV cannot write WebM"
    for path in frames:
        writer.write(cv2.resize(cv2.imread(str(path)), (width, height)))
    writer.release()
    return target


if __name__ == "__main__":
    cap = cv2.VideoCapture(str(ROOT / "data" / "clip_01.mp4"))
    rate = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    relabel(ROOT / "data" / "clip_01.mp4", ROOT / "output")
    print(make(ROOT / "output", rate))
