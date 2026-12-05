"""A rough colour name for each vehicle, from the middle of its largest boxes."""
from collections import Counter

import cv2
import numpy as np


def name_pixels(crop):
    """A colour only when it is clear-cut, otherwise None: a wrong colour is worse than none."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    # strongly coloured only: dark paint reflects the sky and looks faintly blue
    colourful = (s > 150) & (v > 120)
    if colourful.mean() > 0.3:
        hue = np.median(h[colourful])
        return ("red" if hue < 10 or hue > 165 else "orange" if hue < 22 else "yellow" if hue < 35
                else "green" if hue < 85 else "blue" if hue < 135 else None)
    middle = np.median(v)
    if np.median(s) < 60 and middle > 185:
        return "white"
    return "black" if middle < 65 else None


def vehicle_colours(frames_dir, rows, vehicles, samples=5):
    """{entity: colour} from (frame, entity, object, zone, x1, y1, x2, y2) rows."""
    best = {}
    for frame, entity, obj, _, x1, y1, x2, y2 in rows:
        if obj in vehicles:
            best.setdefault(entity, []).append(((x2 - x1) * (y2 - y1), frame, (x1, y1, x2, y2)))
    wanted = {}
    for entity, seen in best.items():
        for _, frame, box in sorted(seen, reverse=True)[:samples]:
            wanted.setdefault(frame, []).append((entity, box))
    votes = {}
    for frame, items in wanted.items():
        image = cv2.imread(str(frames_dir / f"frame_{frame:05d}.jpg"))
        if image is None:
            continue
        for entity, (x1, y1, x2, y2) in items:
            dx, dy = (x2 - x1) * 0.25, (y2 - y1) * 0.25
            crop = image[int(y1 + dy):int(y2 - dy), int(x1 + dx):int(x2 - dx)]
            if crop.size:
                votes.setdefault(entity, []).append(name_pixels(crop))
    result = {}
    for entity, names in votes.items():
        colour, count = Counter(names).most_common(1)[0]
        if colour and count > len(names) / 2:        # only when the samples agree
            result[entity] = colour
    return result
