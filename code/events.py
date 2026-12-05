"""Turn video tracks and scripted text frames into logged events and alerts.

python events.py                    rebuild the events and telemetry tables
python events.py --object truck     show all truck events
python events.py --from 00:00 --to 06:00
python events.py --alerts
Run live_table.py and enrich.py first to include the video.
"""
import argparse
import json
import re
import sqlite3
from pathlib import Path

import motion

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "output" / "tracking.db"
SCENARIOS = ROOT / "data" / "scenarios.json"
ZONES = ROOT / "output" / "zones.json"

# alert rules
NIGHT = ("22:00:00", "06:00:00")
LOITER_S = 30                      # person staying in a sensitive place
SENSITIVE_PLACES = {"main gate"}   # plus every "high" zone in zones.json
VISIT_GAP_S = 300                  # a longer absence starts a new visit
EMERGENCY = {"smoke": "smoke", "fire": "fire", "lying": "person on the ground"}

# simulated telemetry for the video (a fixed camera stands in for the drone)
VIDEO_START = "14:00:00"
VIDEO_LOCATION = "courtyard"
VIDEO_ALTITUDE_M = 20
MIN_TRACK_FRAMES = 12              # shorter tracks and zone flickers are noise

OBJECTS = ("person", "truck", "van", "car", "bus", "motorcycle", "bicycle")
COLOURS = ("white", "black", "blue", "red", "silver", "grey", "green", "yellow")
MAKES = ("ford f150", "toyota", "honda", "tata")


def seconds(clock):
    parts = [int(p) for p in clock.split(":")] + [0]
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def clock(total):
    total = int(total) % 86400
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def is_night(t):
    return t >= NIGHT[0] or t < NIGHT[1]


def parse(text):
    """Object, colour and make named in a text frame (None when absent)."""
    low = text.lower()
    find = lambda words: next((w for w in words if re.search(rf"\b{w}\b", low)), None)
    return find(OBJECTS), find(COLOURS), find(MAKES)


def label(obj, colour=None, make=None):
    words = [colour, make.title() if make else obj]
    text = " ".join(w for w in words if w)
    return text[0].upper() + text[1:]


def event(source, t, entity, obj, place, kind, message, severity="info"):
    return dict(source=source, clock=t, entity_id=entity, object=obj, location=place,
                event=kind, severity=severity, message=message)


def scenario_events(scenario, sensitive):
    """Events from scripted frames. Same colour, make and type means the same vehicle."""
    name, out, seen = scenario["name"], [], {}
    for f in sorted(scenario["frames"], key=lambda f: f["time"]):
        t, place, now = f["time"], f["location"], seconds(f["time"])
        obj, colour, make = parse(f["text"])
        for word, meaning in EMERGENCY.items():
            if re.search(rf"\b{word}\b", f["text"].lower()):
                out.append(event(name, t, None, obj, place, "emergency",
                                 f"Emergency: {meaning} at {place}, {t}.", "critical"))
        if obj is None:
            continue
        # people have no colour or make to tell them apart, so they are matched by place
        key = (obj, colour, make, place if obj == "person" else None)
        s = seen.get(key)
        who = label(obj, colour, make)
        if s is None or now - s["last"] > VISIT_GAP_S:
            visits = 1 if s is None else s["visits"] + 1
            ident = s["id"] if s else f"{obj[0].upper()}{len(seen) + 1}"
            s = seen[key] = dict(id=ident, visits=visits, since=now, place=place, alerted=set())
            out.append(event(name, t, ident, obj, place, "spotted", f"{who} spotted at {place}, {t}."))
            if visits > 1 and obj != "person":
                out.append(event(name, t, ident, obj, place, "repeat_visit",
                                 f"{who} seen again, visit {visits} today, at {place}, {t}.", "warning"))
        if place != s["place"]:
            s.update(place=place, since=now)
        s["last"] = now
        if obj == "person":
            if is_night(t) and "night" not in s["alerted"]:
                s["alerted"].add("night")
                out.append(event(name, t, s["id"], obj, place, "night_presence",
                                 f"Person at {place} during night hours, {t}.", "warning"))
            stay = now - s["since"]
            if place in sensitive and stay >= LOITER_S and "loiter" not in s["alerted"]:
                s["alerted"].add("loiter")
                out.append(event(name, t, s["id"], obj, place, "loitering",
                                 f"Person loitering at {place} for {stay}s, {t}.",
                                 "critical" if is_night(t) else "warning"))
    return out


def motion_events(rows, fps, colours):
    """Parked, stopped, started moving and possible collisions, as events."""
    start, out = seconds(VIDEO_START), []
    kind_of, count = {}, {}
    for _, entity, obj, *_ in rows:
        kind_of.setdefault(entity, []).append(obj)
        count[entity] = count.get(entity, 0) + 1
    kind_of = {e: max(set(o), key=o.count) for e, o in kind_of.items()}
    who = lambda e: f"{label(kind_of[e], colours.get(e))} {e}"
    texts = {"parked": "is parked in", "stopped": "stopped and stayed in",
             "started_moving": "started moving in"}
    for frame, kind, entities, zone in sorted(motion.analyse(rows, fps)):
        if any(count[e] < MIN_TRACK_FRAMES for e in entities):
            continue
        t = clock(start + frame / fps)
        place = (VIDEO_LOCATION if zone in ("unzoned", "unaligned") else zone).replace("_", " ")
        severity = "info"
        if kind == "possible_collision":
            second = who(entities[1])
            message = (f"Possible collision between {who(entities[0])} and "
                       f"{second[0].lower() + second[1:]} in {place}, {t}.")
            severity = "critical"
        else:
            message = f"{who(entities[0])} {texts[kind]} {place}, {t}."
            if kind == "started_moving" and is_night(t):
                severity = "warning"
        out.append(event("video", t, entities[0], kind_of[entities[0]], place, kind, message, severity))
    return out


def video_events(rows, fps, sensitive, colours=None):
    """Events from (frame, entity_id, object, zone) rows, ordered by frame."""
    tracks = {}
    for frame, entity, obj, zone in rows:
        tracks.setdefault(entity, []).append((frame, obj, zone))
    last_frame = max((r[0] for r in rows), default=0)
    start, out = seconds(VIDEO_START), []

    for entity, seq in tracks.items():
        if len(seq) < MIN_TRACK_FRAMES:
            continue
        obj = max({o for _, o, _ in seq}, key=[o for _, o, _ in seq].count)

        def add(frame, place, kind, text, severity="info"):
            t = clock(start + frame / fps)
            # outside every zone, fall back to the name of the whole site
            name = VIDEO_LOCATION if place in ("unzoned", "unaligned") else place
            text = text.format(name.replace("_", " "))
            out.append(event("video", t, entity, obj, place, kind,
                             f"{label(obj, (colours or {}).get(entity))} {entity} {text}, {t}.", severity))

        current, candidate, run, entered, alerted = None, None, 0, 0, False
        for frame, _, zone in seq:
            run = run + 1 if zone == candidate else 1
            candidate = zone
            if current is None:
                current, entered = zone, frame
                add(frame, zone, "spotted", "spotted in {}")
                if obj == "person" and is_night(clock(start + frame / fps)):
                    add(frame, zone, "night_presence", "present at night in {}", "warning")
            elif zone != current and run >= MIN_TRACK_FRAMES:
                current, entered, alerted = zone, frame, False
                add(frame, zone, "entered_zone", "entered {}")
            if (obj == "person" and current in sensitive and not alerted
                    and (frame - entered) / fps >= LOITER_S):
                alerted = True
                add(frame, current, "loitering", "loitering in {}", "warning")
        if seq[-1][0] < last_frame - fps / 2:
            add(seq[-1][0], current, "lost", "no longer tracked in {}")
    return out


def area_matches(text, zone):
    """True when every typed word is a word of the zone name: "lawn" matches left_lawn."""
    words = zone.lower().replace("_", " ").split()
    return all(w in words for w in text.lower().replace("_", " ").split())


def rule_events(rows, rules, fps, start, site):
    """Alerts for rules written on the dashboard, from (frame, entity_id, object, zone) rows,
    followed by x1, y1, x2, y2 when a rule is about moving objects.

    A rule is (id, object, area, seconds, severity[, moving]); area "" means anywhere. Each object
    raises a rule at most once, after staying in the area without a break of over 1s.
    """
    tracks, boxes = {}, {}
    for frame, entity, obj, zone, *box in rows:
        tracks.setdefault(entity, []).append((frame, obj, zone))
        if box:
            boxes.setdefault(entity, {})[frame] = box
    speed = {e: motion.speeds(b, fps) for e, b in boxes.items()} if any(r[5:] and r[5] for r in rules) else {}
    out = []
    for _, wanted, area, wait, severity, *moving in rules:
        moving = bool(moving and moving[0])
        # even "as soon as seen" needs a few frames, so noise does not raise alerts
        needed = max(wait * fps, MIN_TRACK_FRAMES - 1)
        for entity, seq in tracks.items():
            obj = max({o for _, o, _ in seq}, key=[o for _, o, _ in seq].count)
            if wanted not in ("any", obj):
                continue
            first = last = None
            for frame, _, zone in seq:
                if area and not area_matches(area, zone):
                    continue
                if moving and speed.get(entity, {}).get(frame, 0) <= motion.MOVING:
                    continue
                if last is None or frame - last > fps:
                    first = frame
                last = frame
                if frame - first >= needed:
                    place = site if zone in ("unzoned", "unaligned") else zone
                    place = place.replace("_", " ")
                    t = clock(start + frame / fps)
                    if moving:
                        what = f"moving in {place}" + (f" for {wait}s" if wait else "")
                    else:
                        what = f"stayed in {place} for {wait}s" if wait else f"seen in {place}"
                    out.append(event("video", t, entity, obj, place, "custom_rule",
                                     f"{label(obj)} {entity} {what}, {t}.", severity))
                    break
    return out


def rules_table(con):
    con.execute("CREATE TABLE IF NOT EXISTS rules (id INTEGER PRIMARY KEY, object TEXT, area TEXT, "
                "seconds INTEGER, severity TEXT, moving INTEGER DEFAULT 0)")
    if "moving" not in [r[1] for r in con.execute("PRAGMA table_info(rules)")]:
        con.execute("ALTER TABLE rules ADD COLUMN moving INTEGER DEFAULT 0")


def insert_events(con, found):
    con.executemany(
        "INSERT INTO events (source, clock, entity_id, object, location, event, severity, message) "
        "VALUES (:source, :clock, :entity_id, :object, :location, :event, :severity, :message)", found)


def apply_rules(con):
    """Replace the dashboard-rule alerts with those of the saved rules. Returns them."""
    rules_table(con)
    con.execute("DELETE FROM events WHERE event = 'custom_rule'")
    rules = con.execute("SELECT id, object, area, seconds, severity, moving FROM rules ORDER BY id").fetchall()
    first = con.execute("SELECT clock, location FROM telemetry WHERE source = 'video' "
                        "ORDER BY rowid LIMIT 1").fetchone()
    found = []
    if rules and first:
        boxed = ", x1, y1, x2, y2" if any(r[5] for r in rules) else ""
        rows = con.execute(f"SELECT frame, entity_id, object, zone{boxed} FROM detections ORDER BY frame").fetchall()
        last_frame, last_s = con.execute("SELECT MAX(frame), MAX(time_s) FROM detections").fetchone()
        found = rule_events(rows, rules, last_frame / last_s, seconds(first[0]), first[1])
        insert_events(con, found)
    con.commit()
    return found


def build(db=DB, fps=23.97):
    sensitive = set(SENSITIVE_PLACES)
    if ZONES.exists():
        zones = json.loads(ZONES.read_text(encoding="utf-8"))["zones"]
        sensitive |= {z["name"] for z in zones if z["sensitivity"] == "high"}
    con = sqlite3.connect(db)
    events, telemetry = [], []

    has_video = con.execute("SELECT 1 FROM pragma_table_info('detections') WHERE name='zone'").fetchone()
    if has_video:
        boxed = con.execute("SELECT frame, entity_id, object, zone, x1, y1, x2, y2 FROM detections "
                            "ORDER BY frame").fetchall()
        rows = [r[:4] for r in boxed]
        online = Path(db).parent / "online.json"
        if online.exists():             # the online demo has no frames: colours were saved
            colours = json.loads(online.read_text(encoding="utf-8"))["colours"]
        else:
            try:
                import colour           # needs OpenCV; without it vehicles have no colour
                colours = colour.vehicle_colours(Path(db).parent / "frames", boxed, motion.VEHICLES)
            except ImportError:
                colours = {}
        events += video_events(rows, fps, sensitive, colours)
        events += motion_events(boxed, fps, colours)
        telemetry += [("video", clock(seconds(VIDEO_START) + n), VIDEO_LOCATION, VIDEO_ALTITUDE_M, None)
                      for n in range(int(max(r[0] for r in rows) / fps) + 1)]
    else:
        print("No zone column: run enrich.py to include the video.")

    for scenario in json.loads(SCENARIOS.read_text(encoding="utf-8")):
        events += scenario_events(scenario, sensitive)
        telemetry += [(scenario["name"], f["time"], f["location"], scenario["altitude_m"], f["text"])
                      for f in scenario["frames"]]

    con.executescript("""
        DROP TABLE IF EXISTS events;
        DROP TABLE IF EXISTS telemetry;
        DROP TABLE IF EXISTS investigations;
        CREATE TABLE events (id INTEGER PRIMARY KEY, source TEXT, clock TEXT, entity_id TEXT,
            object TEXT, location TEXT, event TEXT, severity TEXT, message TEXT);
        CREATE TABLE telemetry (source TEXT, clock TEXT, location TEXT, altitude_m REAL, description TEXT);
    """)
    insert_events(con, sorted(events, key=lambda e: (e["source"], e["clock"])))
    con.executemany("INSERT INTO telemetry VALUES (?, ?, ?, ?, ?)", telemetry)
    if has_video:
        events += apply_rules(con)       # rules survive a rebuild
    con.commit()
    con.close()
    return events


def query(db=DB, obj=None, start=None, end=None, alerts=False):
    where, values = ["1=1"], []
    if obj:
        where.append("object = ?")
        values.append(obj)
    if start:
        where.append("clock >= ?")
        values.append(clock(seconds(start)))
    if end:
        where.append("clock <= ?")
        values.append(clock(seconds(end)))
    if alerts:
        where.append("severity != 'info'")
    con = sqlite3.connect(db)
    rows = con.execute(f"SELECT source, severity, message FROM events WHERE {' AND '.join(where)} "
                       "ORDER BY source, clock, id", values).fetchall()
    con.close()
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--object")
    ap.add_argument("--from", dest="start")
    ap.add_argument("--to", dest="end")
    ap.add_argument("--alerts", action="store_true")
    args = ap.parse_args()
    if args.object or args.start or args.end or args.alerts:
        for source, severity, message in query(obj=args.object, start=args.start, end=args.end,
                                               alerts=args.alerts):
            print(f"[{source}] {severity.upper():8s} {message}")
    else:
        found = build()
        print(f"{len(found)} events, {sum(e['severity'] != 'info' for e in found)} alerts")
