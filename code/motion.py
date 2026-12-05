"""What each object did, worked out from its boxes: parked, started moving, stopped,
and possible collisions. Positions are measured in the object's own lengths, so the same
thresholds work for near and far objects. Assumes a steady, hovering viewpoint.
"""
from math import hypot

VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle"}
MOVING = 0.35          # lengths per second: above this it is moving
STILL = 0.12           # below this it is standing still (between the two, no change)
FAST = 1.0             # about 16 km/h for a car: needed before a contact counts
STILL_S = 5            # standing this long is worth logging
RESTART_S = 3          # moving again after standing this long is "started moving"
HOLD_S = 1             # a change must last this long, so box jitter is ignored
OVERLAP = 0.05         # intersection over union that counts as contact


def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def speeds(boxes, fps):
    """{frame: lengths per second}, measured over one second around each frame."""
    half = max(int(fps / 2), 1)
    lengths = sorted(max(b[2] - b[0], b[3] - b[1]) for b in boxes.values())
    length = max(lengths[len(lengths) // 2], 1)
    out = {}
    for frame in boxes:
        near = [f for f in range(frame - half, frame + half + 1) if f in boxes]
        first, last = near[0], near[-1]
        if last - first < half:
            continue
        a, b = boxes[first], boxes[last]
        moved = hypot((b[0] + b[2] - a[0] - a[2]) / 2, (b[1] + b[3] - a[1] - a[3]) / 2)
        out[frame] = moved / length / ((last - first) / fps)
    return out


def states(speed, fps):
    """Stretches of [state, first frame, last frame], where state is 'moving' or 'still'."""
    out, candidate, since = [], None, 0
    for frame in sorted(speed):
        v = speed[frame]
        now = "moving" if v > MOVING else "still" if v < STILL else None
        if out:
            out[-1][2] = frame
        if now is None or (out and now == out[-1][0]):
            candidate = None
            continue
        if now != candidate:
            candidate, since = now, frame
        if frame - since >= HOLD_S * fps:
            if out:
                out[-1][2] = since
            out.append([now, since, frame])
            candidate = None
    return out


def analyse(rows, fps):
    """(frame, kind, entity ids, zone) from (frame, entity, object, zone, x1, y1, x2, y2) rows."""
    tracks = {}
    for frame, entity, obj, zone, *box in rows:
        t = tracks.setdefault(entity, {"boxes": {}, "zones": {}, "objects": []})
        t["boxes"][frame] = box
        t["zones"][frame] = zone
        t["objects"].append(obj)
    for t in tracks.values():
        t["object"] = max(set(t["objects"]), key=t["objects"].count)
        t["speed"] = speeds(t["boxes"], fps)

    found = []
    for entity, t in tracks.items():
        if t["object"] not in VEHICLES:
            continue
        stretches = states(t["speed"], fps)
        for i, (state, first, last) in enumerate(stretches):
            if state == "still" and last - first >= STILL_S * fps:
                kind = "stopped" if i else "parked"
                at = first + int(STILL_S * fps) if i else first
                found.append((at, kind, [entity], t["zones"].get(at, t["zones"][first])))
            if (state == "moving" and i and stretches[i - 1][0] == "still"
                    and stretches[i - 1][2] - stretches[i - 1][1] >= RESTART_S * fps):
                found.append((first, "started_moving", [entity], t["zones"][first]))
    return found + collisions(tracks, fps)


def collisions(tracks, fps):
    """Two objects that came together at speed and both stayed stopped. At least one
    must be a vehicle. This is a reason to look at the video, not proof of an accident."""
    out, names = [], list(tracks)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            first, second = tracks[a], tracks[b]
            if not {first["object"], second["object"]} & VEHICLES:
                continue
            for frame in sorted(first["boxes"].keys() & second["boxes"].keys()):
                if overlap(first["boxes"][frame], second["boxes"][frame]) < OVERLAP:
                    continue
                # they must have been apart shortly before, or it is one object boxed twice
                earlier = frame - int(fps)
                if earlier not in first["boxes"] or earlier not in second["boxes"] \
                        or overlap(first["boxes"][earlier], second["boxes"][earlier]) > 0:
                    break
                before = range(frame - int(2 * fps), frame)
                fast = max((t["speed"].get(f, 0) for t in (first, second) for f in before), default=0)
                after = range(frame + int(1.5 * fps), frame + int(4.5 * fps))
                stopped = all(
                    len([f for f in after if f in t["speed"]]) >= fps and
                    all(t["speed"][f] < STILL for f in after if f in t["speed"])
                    for t in (first, second) if t["object"] in VEHICLES)
                if fast >= FAST and stopped:
                    out.append((frame, "possible_collision", [a, b], first["zones"][frame]))
                break      # only the first contact of a pair is judged
    return out
