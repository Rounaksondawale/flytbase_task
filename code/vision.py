"""Prepare video images for the vision model."""
import base64
import io
import sqlite3
from pathlib import Path

from PIL import Image

MAX_IMAGES = 3

LOOK = ("You are looking at images from a security camera. Answer the question from what is "
        "visible, using the notes about each image. Say 'unclear' when the image is too small or "
        "blurry to tell. Never identify a person or guess intent. Reply in plain text, briefly.")


def jpeg_url(image):
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def close_ups(con, frames_dir, entity_ids):
    """One enlarged crop per object, from the frame where it appears largest."""
    result = []
    for entity in entity_ids[:MAX_IMAGES]:
        row = con.execute(
            "SELECT frame, x1, y1, x2, y2 FROM detections WHERE entity_id = ? "
            "ORDER BY conf * (x2 - x1) * (y2 - y1) DESC LIMIT 1", (str(entity),)).fetchone()
        if not row:
            continue
        frame, x1, y1, x2, y2 = row
        path = frames_dir / f"frame_{frame:05d}.jpg"
        if not path.exists():
            continue
        pad = 0.15 * (x2 - x1)
        crop = Image.open(path).crop((int(max(x1 - pad, 0)), int(max(y1 - pad, 0)),
                                      int(x2 + pad), int(y2 + pad)))
        scale = 448 / crop.height
        crop = crop.resize((max(int(crop.width * scale), 1), 448))
        result.append((f"close-up of {entity} (frame {frame})", crop))
    return result


def whole_frames(con, frames_dir):
    """Frames spread across the video. Boxes in them are labelled with the object IDs."""
    last = con.execute("SELECT MAX(frame) FROM detections").fetchone()[0]
    result = []
    for frame in sorted({0, last // 2, last}):
        path = frames_dir / f"frame_{frame:05d}.jpg"
        if not path.exists():
            continue
        image = Image.open(path)
        image.thumbnail((1280, 720))
        result.append((f"whole frame {frame}; each box is labelled with its ID", image))
    return result
