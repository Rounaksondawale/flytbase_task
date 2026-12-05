"""Find a place the owner names by looking at the video, and add it as a new area.

The vision model only proposes an outline. The owner confirms it before it is used.

The online demo has no video and no OpenCV. There an output folder holds reference.jpg (the frame
areas are drawn on) and online.json (the drift correction of every frame, from export_demo.py).
"""
import json
import re
import sqlite3
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import JsonOutputParser
from PIL import Image, ImageDraw, ImageFont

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
    """The frame the areas are drawn on, as a picture, or None."""
    saved = Path(out) / "reference.jpg"
    if saved.exists():
        return Image.open(saved).convert("RGB")
    video, number = source(out)
    if video is None:
        return None
    import cv2
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, number)
    ok, frame = cap.read()
    cap.release()
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) if ok else None


def grid(frame):
    """The frame with coordinate lines, which makes the model's positions far more accurate."""
    view = frame.copy()
    draw, font = ImageDraw.Draw(view), ImageFont.load_default(size=18)
    width, height = view.size
    for v in range(100, 1000, 100):
        x, y = v * width // 1000, v * height // 1000
        draw.line([(x, 0), (x, height)], fill="yellow")
        draw.line([(0, y), (width, y)], fill="yellow")
        for at in ((x + 2, 2), (2, y - 21)):
            draw.text(at, str(v), fill="red", font=font, stroke_width=1, stroke_fill="white")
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
    shape = [tuple(p) for p in polygon]
    fill = frame.copy()
    ImageDraw.Draw(fill).polygon(shape, fill="magenta")
    view = Image.blend(frame, fill, 0.3)
    draw = ImageDraw.Draw(view)
    draw.line(shape + shape[:1], fill="magenta", width=3)
    x, y = min(p[0] for p in shape), min(p[1] for p in shape)
    draw.text((x, max(y - 26, 2)), name, fill="magenta", font=ImageFont.load_default(size=22),
              stroke_width=2, stroke_fill="white")
    return vision.jpeg_url(view)


def locate(llm, out, name):
    """{"name", "polygon" on a 0-1000 scale, "image"} for the owner to check, or None."""
    frame = frame_of(out)
    if frame is None:
        return None
    reply = (llm | JsonOutputParser()).invoke([HumanMessage(content=[
        {"type": "text", "text": ASK.format(name=name)},
        {"type": "image_url", "image_url": {"url": vision.jpeg_url(grid(frame))}}])])
    width, height = frame.size
    polygon = pixels(reply.get("polygon"), width, height) if reply.get("found") else None
    if polygon is None:
        return None
    return {"name": name, "polygon": reply["polygon"], "image": preview(frame, polygon, name)}


def clean_name(name):
    return "_".join(re.findall(r"[a-z0-9]+", str(name).lower()))[:40]


def inside(x, y, polygon):
    hit = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


def size(polygon):
    return abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]))) / 2


def saved_zones(rows, shapes, matrices):
    """Zone of each (id, frame, foot x, foot y) row using the saved drift corrections.
    The same rule as enrich.assign_zones: the smallest area holding the object's feet."""
    result = []
    for number, frame, x, y in rows:
        m = matrices.get(str(frame))
        if m is None:
            result.append(("unaligned", number))
            continue
        w = m[6] * x + m[7] * y + m[8]
        at = ((m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w)
        hits = [(size(p), zone) for zone, p in shapes if inside(*at, p)]
        result.append((min(hits)[1] if hits else "unzoned", number))
    return result


def video_zones(out, con, shapes):
    """The same from the video itself. Returns the (zone, id) pairs and the frame rate."""
    import cv2                   # heavy: only needed here
    import numpy as np
    import pandas as pd

    import enrich

    video, reference = source(out)
    detections = pd.read_sql("SELECT * FROM detections ORDER BY frame, id", con)
    detections["foot_x"] = (detections.x1 + detections.x2) / 2
    enrich.VIDEO, enrich.REF_FRAME = video, reference
    found = enrich.assign_zones(detections, [(n, np.array(p, np.float32)) for n, p in shapes])
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    return [(zone, int(i)) for zone, i in zip(found, detections.id)], fps


def add(out, name, points):
    """Save a confirmed area, work out which objects were in it, and rewrite the log.
    Object names stay the same; detection is not repeated."""
    out = Path(out)
    frame = frame_of(out)
    name = clean_name(name)
    polygon = pixels(points, *frame.size) if frame is not None else None
    if not name or polygon is None:
        raise ValueError("That outline cannot be used.")
    zone_file = out / "zones.json"
    scene = json.loads(zone_file.read_text(encoding="utf-8")) if zone_file.exists() else {"zones": []}
    scene["zones"] = [z for z in scene["zones"] if z["name"] != name]
    scene["zones"].append({"name": name, "type": "other", "polygon": polygon,
                           "sensitivity": "low", "source": "agent, confirmed by owner"})
    shapes = [(z["name"], z["polygon"]) for z in scene["zones"]]

    db = out / "tracking.db"
    con = sqlite3.connect(db)
    online = out / "online.json"
    if online.exists():
        saved = json.loads(online.read_text(encoding="utf-8"))
        rows = con.execute("SELECT id, frame, (x1 + x2) / 2.0, y2 FROM detections").fetchall()
        found, fps = saved_zones(rows, shapes, saved["matrices"]), saved["fps"]
    else:
        found, fps = video_zones(out, con, shapes)
    con.executemany("UPDATE detections SET zone = ? WHERE id = ?", found)
    con.commit()
    start, altitude, place = con.execute(
        "SELECT clock, altitude_m, location FROM telemetry WHERE source = 'video' ORDER BY rowid LIMIT 1").fetchone()
    con.close()
    zone_file.write_text(json.dumps(scene, indent=2), encoding="utf-8")

    saved = events.ZONES, events.VIDEO_START, events.VIDEO_LOCATION, events.VIDEO_ALTITUDE_M
    events.ZONES, events.VIDEO_START, events.VIDEO_LOCATION, events.VIDEO_ALTITUDE_M = zone_file, start, place, altitude
    try:
        events.build(db, fps)
    finally:
        events.ZONES, events.VIDEO_START, events.VIDEO_LOCATION, events.VIDEO_ALTITUDE_M = saved
