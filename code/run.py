"""Process any video from a hovering or fixed viewpoint.

python run.py ../data/yard.mp4 --start 23:30 --altitude 25
python run.py ../data/yard.mp4 --no-zones      no Gemini call, no location rules

Results go to output/<video name>/. Free-flying footage is not supported.
"""
import argparse
import json
import sqlite3
from pathlib import Path

import cv2

import enrich
import events
import live_table
import player
import zones

OUT_ROOT = Path(__file__).resolve().parent.parent / "output"
MAX_WIDTH = 1280


def shrink(video, target):
    """The video itself, or a copy at most MAX_WIDTH wide (4K is too slow to process)."""
    cap = cv2.VideoCapture(str(video))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= MAX_WIDTH:
        cap.release()
        return video
    size = (MAX_WIDTH, int(height * MAX_WIDTH / width) // 2 * 2)
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"),
                             cap.get(cv2.CAP_PROP_FPS) or 30, size)
    assert writer.isOpened(), f"Cannot write {target}"
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    cap.release()
    writer.release()
    return target


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--start", default="14:00", help="simulated clock of the first frame")
    ap.add_argument("--altitude", type=float, default=20)
    ap.add_argument("--no-zones", action="store_true")
    ap.add_argument("--topdown", action="store_true",
                    help="camera looks straight down (finds vehicles only)")
    args = ap.parse_args(argv)

    video = args.video.resolve()
    assert video.is_file(), f"No such video: {video}"
    out = OUT_ROOT / video.stem
    out.mkdir(parents=True, exist_ok=True)
    db, zone_file = out / "tracking.db", out / "zones.json"
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    video = shrink(video, out / "input.mp4")     # every later step reads this one

    print("1/4 detect and track")
    live_table.TOPDOWN = args.topdown
    live_table.VIDEO, live_table.DB, live_table.FRAMES_DIR = video, db, out / "frames"
    live_table.main()

    print("2/4 zones")
    con = sqlite3.connect(db)
    # zones are drawn on the frame with the fewest objects in it
    quiet = con.execute("SELECT frame FROM detections GROUP BY frame "
                        "ORDER BY COUNT(*), frame DESC LIMIT 1").fetchone()
    con.close()
    assert quiet, "Nothing was detected in this video"
    # remembered, so that a rerun aligns against the same view the zones were drawn on
    saved = out / "reference_frame.txt"
    if zone_file.exists() and saved.exists():
        reference = int(saved.read_text())
    else:
        reference = quiet[0]
        saved.write_text(str(reference))
    zones.VIDEO, zones.OUT, zones.ZONES, zones.FRAME_NO = video, out, zone_file, reference
    if args.no_zones:
        zone_file.write_text(json.dumps({"description": "", "zones": []}))
    elif not zone_file.exists():
        zones.main([])
    else:
        print(f"reusing {zone_file}")

    print("3/4 zones per object and re-identification")
    enrich.VIDEO, enrich.OUT, enrich.DB, enrich.REF_FRAME = video, out, db, reference
    enrich.main()

    print("4/4 events and alerts")
    events.ZONES = zone_file
    events.VIDEO_START = events.clock(events.seconds(args.start))
    # the AI names the place; it is not typed in by the user
    events.VIDEO_LOCATION = json.loads(zone_file.read_text(encoding="utf-8")).get("site_name") or "property"
    events.VIDEO_ALTITUDE_M = args.altitude
    found = events.build(db, fps)
    player.relabel(video, out)
    player.make(out, fps)
    print(f"{len(found)} events, {sum(e['severity'] != 'info' for e in found)} alerts -> {out}")


if __name__ == "__main__":
    main()
