"""Ask Gemini once which fixed areas the camera sees (walkway, stairs, entrance...).

python zones.py          call Gemini, save output/zones.json and zones_check.jpg
python zones.py --draw   redraw after you edit zones.json (no Gemini call)
python zones.py --new    call Gemini again and overwrite zones.json
"""
import json
import os
import sys
from getpass import getpass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel

import env                      # noqa: F401  reads .env

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "data" / "clip_01.mp4"
OUT = ROOT / "output"
ZONES = OUT / "zones.json"
FRAME_NO = 466                      # late frame with a mostly clear foreground
MODEL = "gemini-flash-latest"

# a security decision, so it is set here and not by the model
SENSITIVITY = {"gate": "high", "entrance": "high", "stairs": "medium", "green_area": "medium"}


class Point(BaseModel):
    y: int
    x: int


class Zone(BaseModel):
    name: str
    type: Literal["walkway", "path", "stairs", "entrance", "gate", "green_area",
                  "road", "junction", "crossing", "parking", "building", "other"]
    polygon: list[Point]


class Scene(BaseModel):
    site_name: str
    description: str
    zones: list[Zone]


PROMPT = """This is one frame from a fixed security camera.
Describe the scene in two sentences, then list the fixed ground areas and access points
you can clearly see, such as walkways, paths, stairs, doorways, gates and planted areas.
Ignore people and vehicles. Do not invent anything that is not visible.
Be detailed, so that someone reading "a car in <zone name>" knows where to look:
- Never outline a whole street as one zone. Split each street into sections named by their
  position in the picture, such as "left street", "middle street", "right street" or
  "lower street". Sections of a street must not overlap.
- Give every road junction and every marked road crossing its own zone.
- Give the parking space or driveway of each separate property its own zone, named by its
  position or by what it belongs to, such as "top right house parking" or "shop car park".
Also give site_name: two to four plain words for the whole place, such as "campus courtyard".
Give each zone a type and a unique short name in plain lower-case words that a property
owner would use, such as "main gate", "side entrance" or "driveway". Call something a gate
only if a gate is actually visible. Outline it with 4 to 12 points in order
around its edge, following the visible boundary closely. For a doorway, outline the
ground just in front of it, where a person's feet would be.
Coordinates are integers from 0 to 1000: y=0 is the top, x=0 is the left."""


def read_frame():
    cap = cv2.VideoCapture(str(VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_NO)
    ok, frame = cap.read()
    cap.release()
    assert ok, f"Cannot read frame {FRAME_NO} of {VIDEO}"
    return frame


def ask_gemini(frame):
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") \
        or getpass("Gemini API key (hidden): ")
    client = genai.Client(api_key=key)
    jpg = cv2.imencode(".jpg", frame)[1].tobytes()
    response = client.models.generate_content(
        model=MODEL,
        contents=[types.Part.from_bytes(data=jpg, mime_type="image/jpeg"), PROMPT],
        config=types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=Scene, temperature=0))
    return json.loads(response.text)


def to_pixels(scene, width, height):
    for z in scene["zones"]:
        z["polygon"] = [[round(p["x"] * width / 1000), round(p["y"] * height / 1000)]
                        for p in z["polygon"]]
        z["sensitivity"] = SENSITIVITY.get(z["type"], "low")
    return scene


def draw(frame, scene):
    colors = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255), (255, 0, 255),
              (255, 200, 0), (0, 128, 255), (128, 0, 128)]
    fill, view = frame.copy(), frame.copy()
    shapes = [(z, np.array(z["polygon"], np.int32), colors[i % len(colors)])
              for i, z in enumerate(scene["zones"])]
    for _, points, color in shapes:
        cv2.fillPoly(fill, [points], color)
    view = cv2.addWeighted(fill, 0.25, view, 0.75, 0)
    for z, points, color in shapes:
        cv2.polylines(view, [points], True, color, 2)
        x, y = points.mean(axis=0).astype(int).tolist()
        text = f'{z["name"]} ({z["sensitivity"]})'
        cv2.putText(view, text, (x - 40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(view, text, (x - 40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(str(OUT / "zones_check.jpg"), view)


def main(args):
    OUT.mkdir(exist_ok=True)
    frame = read_frame()
    if "--draw" not in args:
        if ZONES.exists() and "--new" not in args:
            sys.exit("zones.json already exists. Use --draw to redraw, or --new to replace it.")
        height, width = frame.shape[:2]
        text = json.dumps(to_pixels(ask_gemini(frame), width, height), indent=2)
        ZONES.write_text(text, encoding="utf-8")
        # untouched copy, to compare with your corrections later
        (OUT / "zones_gemini_original.json").write_text(text, encoding="utf-8")

    scene = json.loads(ZONES.read_text(encoding="utf-8"))
    draw(frame, scene)
    print(scene["description"])
    for z in scene["zones"]:
        print(f'  {z["name"]:30s} {z["type"]:11s} {z["sensitivity"]}')
    print(f"Check {OUT / 'zones_check.jpg'}")


if __name__ == "__main__":
    main(sys.argv[1:])
