"""Find a place the owner names by looking at the video, and add it as a new area.

The vision model only proposes an outline. The owner confirms it before it is used.
"""
import json
import re
import sqlite3
from pathlib import Path

import cv2
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import JsonOutputParser
from PIL import Image

import events
import vision

ROOT = Path(__file__).resolve().parent.parent

ASK = ('This is one frame of a property seen from a drone. Outline the place the owner calls "{name}". '
       "The picture has a grid with its coordinate values printed along the top (x) and left (y): use it. "
       "A street, road or lane means the paved surface only, over its full width from edge to edge. "
       'Return only JSON: {{"found": true or false, "polygon": [[x, y], ...]}} with 4 to 10 points in '
       "order around its edge. x and y are integers from 0 to 1000, x=0 left, y=0 top. "
       "found is false if you cannot see such a place.")


def source(out):
    """The video of an output folder, and the frame its areas are drawn on."""
    out = Path(out)
    if out == ROOT / "output":
        return ROOT / "data" / "clip_01.mp4", 466
    videos = [out / "input.mp4", *(ROOT / "data" / "uploads").glob(out.name + ".*"),
              *(ROOT / "data").glob(out.name + ".*")]
    video = next((p for p in videos if p.is_file()), None)
    saved = out / "reference_frame.txt"
    return video, int(saved.read_text()) if saved.exists() else 0


def frame_of(out):
    video, number = source(out)
    if video is None:
        return None
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, number)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def picture(frame):
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def grid(frame):
    """The frame with coordinate lines, which makes the model's positions far more accurate."""
    view = frame.copy()
    height, width = view.shape[:2]
    for v in range(100, 1000, 100):
        x, y = v * width // 1000, v * height // 1000
        cv2.line(view, (x, 0), (x, height), (0, 255, 255), 1)
        cv2.line(view, (0, y), (width, y), (0, 255, 255), 1)
        cv2.putText(view, str(v), (x + 2, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(view, str(v), (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return view


def pixels(points, width, height):
    """Check a polygon given on a 0-1000 scale and convert it to pixels, or None."""
    try:
        points = [(float(x), float(y)) for x, y in points]
    except (TypeError, ValueError):
        return None
    if not 3 <= len(points) <= 12 or not all(0 <= x <= 1000 and 0 <= y <= 1000 for x, y in points):
        return None
    return [[round(x * width / 1000), round(y * height / 1000)] for x, y in points]


def preview(frame, polygon, name):
    import numpy as np
    shape = np.array(polygon, np.int32)
    fill = frame.copy()
    cv2.fillPoly(fill, [shape], (255, 0, 255))
    view = cv2.addWeighted(fill, 0.3, frame, 0.7, 0)
    cv2.polylines(view, [shape], True, (255, 0, 255), 3)
    x, y = shape.min(axis=0).tolist()
    cv2.putText(view, name, (x, max(y - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    return vision.jpeg_url(picture(view))


def locate(llm, out, name):
    """{"name", "polygon" on a 0-1000 scale, "image"} for the owner to check, or None."""
    frame = frame_of(out)
    if frame is None:
        return None
    reply = (llm | JsonOutputParser()).invoke([HumanMessage(content=[
        {"type": "text", "text": ASK.format(name=name)},
        {"type": "image_url", "image_url": {"url": vision.jpeg_url(picture(grid(frame)))}}])])
    height, width = frame.shape[:2]
    polygon = pixels(reply.get("polygon"), width, height) if reply.get("found") else None
    if polygon is None:
        return None
    return {"name": name, "polygon": reply["polygon"], "image": preview(frame, polygon, name)}


def clean_name(name):
    return "_".join(re.findall(r"[a-z0-9]+", str(name).lower()))[:40]


def add(out, name, points):
    """Save a confirmed area, work out which objects were in it, and rewrite the log.
    Object names stay the same; detection is not repeated."""
    import enrich               # heavy: only needed here

    out = Path(out)
    video, reference = source(out)
    frame = frame_of(out)
    name = clean_name(name)
    polygon = pixels(points, frame.shape[1], frame.shape[0]) if frame is not None else None
    if not name or polygon is None:
        raise ValueError("That outline cannot be used.")
    zone_file = out / "zones.json"
    scene = json.loads(zone_file.read_text(encoding="utf-8")) if zone_file.exists() else {"zones": []}
    scene["zones"] = [z for z in scene["zones"] if z["name"] != name]
    scene["zones"].append({"name": name, "type": "other", "polygon": polygon,
                           "sensitivity": "low", "source": "agent, confirmed by owner"})

    db = out / "tracking.db"
    con = sqlite3.connect(db)
    import numpy as np
    import pandas as pd
    detections = pd.read_sql("SELECT * FROM detections ORDER BY frame, id", con)
    detections["foot_x"] = (detections.x1 + detections.x2) / 2
    enrich.VIDEO, enrich.REF_FRAME = video, reference
    shapes = [(z["name"], np.array(z["polygon"], np.float32)) for z in scene["zones"]]
    found = enrich.assign_zones(detections, shapes)
    con.executemany("UPDATE detections SET zone = ? WHERE id = ?",
                    [(zone, int(i)) for zone, i in zip(found, detections.id)])
    con.commit()
    start, altitude, place = con.execute(
        "SELECT clock, altitude_m, location FROM telemetry WHERE source = 'video' ORDER BY rowid LIMIT 1").fetchone()
    con.close()
    zone_file.write_text(json.dumps(scene, indent=2), encoding="utf-8")

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    saved = events.ZONES, events.VIDEO_START, events.VIDEO_LOCATION, events.VIDEO_ALTITUDE_M
    events.ZONES, events.VIDEO_START, events.VIDEO_LOCATION, events.VIDEO_ALTITUDE_M = zone_file, start, place, altitude
    try:
        events.build(db, fps)
    finally:
        events.ZONES, events.VIDEO_START, events.VIDEO_LOCATION, events.VIDEO_ALTITUDE_M = saved
