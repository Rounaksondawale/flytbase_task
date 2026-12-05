"""Ask Gemini for the areas of an already processed video, without detecting again.

python code/rezone.py <folder name in output/>

Asks for the Gemini key if GEMINI_API_KEY is not set (typing stays hidden).
"""
import sqlite3
import sys
from pathlib import Path

import cv2

import enrich
import events
import player
import zones

ROOT = Path(__file__).resolve().parent.parent


def main(name):
    out = ROOT / "output" / name
    db = out / "tracking.db"
    assert db.exists() and (out / "reference_frame.txt").exists(), f"No processed video in {out}"
    videos = [p for p in [out / "input.mp4", *(ROOT / "data" / "uploads").glob(name + ".*"),
                          *(ROOT / "data").glob(name + ".*")] if p.is_file()]
    assert videos, f"Cannot find the video of {name}"
    video, reference = videos[0], int((out / "reference_frame.txt").read_text())
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    con = sqlite3.connect(db)
    start, altitude = con.execute("SELECT clock, altitude_m FROM telemetry WHERE source = 'video' "
                                  "ORDER BY rowid LIMIT 1").fetchone()
    con.close()

    zones.VIDEO, zones.OUT, zones.ZONES, zones.FRAME_NO = video, out, out / "zones.json", reference
    zones.main(["--new"])       # if Gemini fails, nothing below changes

    enrich.VIDEO, enrich.OUT, enrich.DB, enrich.REF_FRAME = video, out, db, reference
    enrich.main()

    scene = zones.json.loads(zones.ZONES.read_text(encoding="utf-8"))
    events.ZONES, events.VIDEO_START, events.VIDEO_ALTITUDE_M = zones.ZONES, start, altitude
    events.VIDEO_LOCATION = scene.get("site_name") or "property"
    count = len(events.build(db, fps))
    print("redrawing the video with the new names, this takes a few minutes")
    player.relabel(video, out)
    player.make(out, fps)
    print(f"{count} events. Reload the dashboard.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
