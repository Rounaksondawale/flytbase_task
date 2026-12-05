"""Add zone and re-identification columns to output/tracking.db.

python live_table.py     first: detect and track
python zones.py          first: create zones.json
python enrich.py         rerun after editing zones.json or the thresholds

Adds to detections: zone, entity_id, match_status, possible_entity
Saves output/reid_check.jpg so merged tracks can be checked by eye.
"""
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "data" / "clip_01.mp4"
OUT = ROOT / "output"
DB = OUT / "tracking.db"

REF_FRAME = 466          # the frame the zones were drawn on
MIN_MATCHES = 25         # fewer good feature matches means the view cannot be aligned
MIN_CROP_H = 40          # pixels; smaller crops are too poor to compare
CROPS_PER_TRACK = 5
# cosine similarity of CLIP embeddings
SHORT_GAP_SIM = 0.88     # enough when the position also fits
REVISIT_SIM = 0.98       # after a long gap, appearance alone must be very strong
MAYBE_SIM = 0.92         # only flagged as "possibly seen"
SHORT_GAP_S = 2.0
REACH_BASE = 0.5         # box heights a track may jump when it breaks...
REACH_PER_S = 1.5        # ...plus this many per second of gap


def zone_of(x, y, zones):
    """Smallest zone containing the point."""
    hits = [(cv2.contourArea(p), name) for name, p in zones
            if cv2.pointPolygonTest(p, (float(x), float(y)), False) >= 0]
    return min(hits)[1] if hits else "unzoned"


def features(frame):
    return cv2.ORB_create(2000).detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)


def to_reference(frame, reference):
    """Homography mapping this frame onto the zone frame, or None if the view differs too much."""
    points, desc = features(frame)
    ref_points, ref_desc = reference
    if desc is None or ref_desc is None:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(desc, ref_desc)
    if len(matches) < MIN_MATCHES:
        return None
    src = np.float32([points[m.queryIdx].pt for m in matches])
    dst = np.float32([ref_points[m.trainIdx].pt for m in matches])
    matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    return matrix if matrix is not None and inliers.sum() >= MIN_MATCHES else None


def assign_zones(det, zones):
    """Zone of each object's feet, after correcting the drone's drift for that frame."""
    cap = cv2.VideoCapture(str(VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, REF_FRAME)
    ok, ref = cap.read()
    assert ok, f"Cannot read reference frame {REF_FRAME}"
    reference = features(ref)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    wanted = dict(tuple(det.groupby("frame")))
    result, unaligned = {}, 0
    for frame_no in range(int(det.frame.max()) + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if frame_no not in wanted:
            continue
        matrix = to_reference(frame, reference)
        rows = wanted[frame_no]
        if matrix is None:
            unaligned += 1
            result.update({i: "unaligned" for i in rows.index})
            continue
        feet = np.float32(rows[["foot_x", "y2"]].to_numpy()).reshape(-1, 1, 2)
        for i, (x, y) in zip(rows.index, cv2.perspectiveTransform(feet, matrix).reshape(-1, 2)):
            result[i] = zone_of(x, y, zones)
    cap.release()
    if unaligned:
        print(f"{unaligned} frames could not be aligned with the zone view")
    return [result.get(i, "unaligned") for i in det.index]


def embed_tracks(det):
    """One CLIP embedding per track, from its largest and most confident crops."""
    big = det[det.y2 - det.y1 >= MIN_CROP_H]
    picked = (big.assign(score=big.conf * (big.y2 - big.y1) * (big.x2 - big.x1))
              .sort_values("score", ascending=False)
              .groupby("track_id").head(CROPS_PER_TRACK))
    wanted = dict(tuple(picked.groupby("frame")))
    crops, owners, best = [], [], {}
    cap = cv2.VideoCapture(str(VIDEO))
    assert cap.isOpened(), f"Cannot open {VIDEO}"
    for frame_no in range(int(det.frame.max()) + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if frame_no not in wanted:
            continue
        for r in wanted[frame_no].itertuples():
            crop = frame[max(int(r.y1), 0):int(r.y2), max(int(r.x1), 0):int(r.x2)]
            crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            owners.append(r.track_id)
            if r.score > best.get(r.track_id, (0, None))[0]:
                best[r.track_id] = (r.score, crop.copy())
    cap.release()

    if not crops:            # every object too small to compare
        return {}, {}

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    name = "openai/clip-vit-base-patch32"
    processor = CLIPImageProcessor.from_pretrained(name)
    model = CLIPVisionModelWithProjection.from_pretrained(name, use_safetensors=True).to(device).eval()
    vectors = []
    with torch.no_grad():
        for i in range(0, len(crops), 64):
            batch = processor(images=crops[i:i + 64], return_tensors="pt").to(device)
            v = model(**batch).image_embeds
            vectors.append(torch.nn.functional.normalize(v, dim=1).cpu().numpy())
    vectors = np.concatenate(vectors)

    embeddings = {}
    for tid in set(owners):
        mean = vectors[[i for i, o in enumerate(owners) if o == tid]].mean(axis=0)
        embeddings[tid] = mean / np.linalg.norm(mean)
    return embeddings, {t: crop for t, (_, crop) in best.items()}


def reachable(old, new, gap):
    """Could the object have moved from where one track ended to where the next starts?"""
    height = old.y2 - old.y1
    dist = np.hypot(new.foot_x - old.foot_x, new.y2 - old.y2)
    similar_size = 2 / 3 <= (new.y2 - new.y1) / height <= 1.5
    return similar_size and dist <= height * (REACH_BASE + REACH_PER_S * gap)


def link_entities(det, embeddings):
    """Give each track an entity id, in order of first appearance."""
    first = {t: g.iloc[0] for t, g in det.groupby("track_id")}
    last = {t: g.iloc[-1] for t, g in det.groupby("track_id")}
    kind = det.groupby("track_id")["object"].agg(lambda s: s.mode().iat[0]).to_dict()
    entities, result = [], {}       # entity = {"id", "tracks"}
    for tid in sorted(first, key=lambda t: (first[t].frame, t)):
        merge, maybe = [], []       # (similarity, entity)
        for e in entities:
            if kind[e["tracks"][0]] != kind[tid]:
                continue
            if any(first[tid].frame <= last[t].frame and first[t].frame <= last[tid].frame
                   for t in e["tracks"]):
                continue            # visible at the same time, so cannot be the same
            sims = [float(embeddings[tid] @ embeddings[t]) for t in e["tracks"]
                    if tid in embeddings and t in embeddings]
            if not sims:
                continue
            sim = max(sims)
            old = max((last[t] for t in e["tracks"]), key=lambda r: r.frame)
            gap = first[tid].time_s - old.time_s
            if 0 < gap < SHORT_GAP_S and sim >= SHORT_GAP_SIM and reachable(old, first[tid], gap):
                merge.append((sim, e))
            elif gap >= SHORT_GAP_S and sim >= REVISIT_SIM:
                merge.append((sim, e))
            elif gap >= SHORT_GAP_S and sim >= MAYBE_SIM:
                maybe.append((sim, e))

        possible = None
        if merge:
            e = max(merge, key=lambda m: m[0])[1]
            e["tracks"].append(tid)
            status = "matched"
        else:
            e = {"id": f"{kind[tid][0].upper()}{len(entities) + 1}", "tracks": [tid]}
            entities.append(e)
            status = "new" if tid in embeddings else "not_compared"
            if maybe:
                status, possible = "possibly_seen", max(maybe, key=lambda m: m[0])[1]["id"]
        result[tid] = (e["id"], status, possible)
    return result, entities


def save_check(entities, crops):
    """One row of crops for every entity made of more than one track."""
    rows = []
    for e in entities:
        if len(e["tracks"]) < 2:
            continue
        row, x = np.full((200, 800, 3), 255, np.uint8), 70
        cv2.putText(row, e["id"], (5, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        for tid in e["tracks"]:
            if tid not in crops:
                continue
            crop = crops[tid]
            width = max(int(crop.shape[1] * 170 / crop.shape[0]), 1)
            if x + width > 800:
                break
            row[5:175, x:x + width] = cv2.resize(crop, (width, 170))
            cv2.putText(row, f"#{tid}", (x, 192), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            x += width + 30
        rows.append(row)
    path = OUT / "reid_check.jpg"
    if rows:
        cv2.imwrite(str(path), np.vstack(rows))
    else:
        path.unlink(missing_ok=True)


def main():
    assert DB.exists(), "Run live_table.py first"
    con = sqlite3.connect(DB)
    det = pd.read_sql("SELECT * FROM detections ORDER BY frame, id", con)
    det["foot_x"] = (det.x1 + det.x2) / 2

    zones = [(z["name"], np.array(z["polygon"], np.float32))
             for z in json.loads((OUT / "zones.json").read_text(encoding="utf-8"))["zones"]]
    det["zone"] = assign_zones(det, zones) if zones else "unzoned"

    embeddings, crops = embed_tracks(det)
    links, entities = link_entities(det, embeddings)

    columns = {row[1] for row in con.execute("PRAGMA table_info(detections)")}
    for column in ("zone", "entity_id", "match_status", "possible_entity"):
        if column not in columns:
            con.execute(f"ALTER TABLE detections ADD COLUMN {column} TEXT")
    con.executemany(
        "UPDATE detections SET zone = ?, entity_id = ?, match_status = ?, possible_entity = ? WHERE id = ?",
        [(r.zone, *links[r.track_id], int(r.id)) for r in det.itertuples()])
    con.commit()
    con.close()
    save_check(entities, crops)

    print(f"{len(links)} track IDs -> {len(entities)} entities")
    for tid, (entity, status, possible) in links.items():
        if status == "matched":
            print(f"  track #{tid} joined {entity}")
        elif status == "possibly_seen":
            print(f"  track #{tid} ({entity}) possibly seen before as {possible}")
    print("rows per zone:")
    print(det.zone.value_counts().to_string())


if __name__ == "__main__":
    main()
