"""Copy the finished results the online demo needs from output/ into demo/ and public/.

python code/export_demo.py       then commit demo/ and public/

This publishes the footage: the videos can be watched by anyone with the site's link.
"""
import json
import shutil
import sqlite3
from pathlib import Path

import cv2

import areas
import colour
import enrich
import motion
import server

ROOT = Path(__file__).resolve().parent.parent


def online_data(folder, target):
    """What adding an area needs online instead of the video: see areas.py."""
    video, number = areas.source(folder)
    if video is None:
        print("  no video found: areas cannot be added online for", folder.name)
        return
    con = sqlite3.connect(folder / "tracking.db")
    boxed = con.execute("SELECT frame, entity_id, object, zone, x1, y1, x2, y2 FROM detections").fetchall()
    con.close()
    wanted = {row[0] for row in boxed}

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_FRAMES, number)
    ok, reference = cap.read()
    assert ok, f"Cannot read frame {number} of {video}"
    cv2.imwrite(str(target / "reference.jpg"), reference, [cv2.IMWRITE_JPEG_QUALITY, 90])
    features = enrich.features(reference)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    matrices = {}
    for frame_no in range(max(wanted) + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if frame_no in wanted:
            matrix = enrich.to_reference(frame, features)
            matrices[frame_no] = None if matrix is None else matrix.ravel().tolist()
    cap.release()
    colours = colour.vehicle_colours(folder / "frames", boxed, motion.VEHICLES)
    (target / "online.json").write_text(
        json.dumps({"fps": fps, "matrices": matrices, "colours": colours}), encoding="utf-8")


def main():
    demo, videos = ROOT / "demo", ROOT / "public" / "videos"
    shutil.rmtree(demo, ignore_errors=True)
    shutil.rmtree(videos, ignore_errors=True)
    videos.mkdir(parents=True)
    for name, folder in server.videos().items():
        target = demo if name == "original" else demo / name
        (target / "frames").mkdir(parents=True, exist_ok=True)
        for item in ("tracking.db", "zones.json", "frames/frame_00000.jpg"):
            if (folder / item).exists():
                shutil.copy(folder / item, target / item)
        if (folder / "play.webm").exists():
            shutil.copy(folder / "play.webm", videos / f"{name}.webm")
            (target / "video_url.txt").write_text(f"/videos/{name}.webm", encoding="utf-8")
        online_data(folder, target)
        print("exported", name)


if __name__ == "__main__":
    main()
