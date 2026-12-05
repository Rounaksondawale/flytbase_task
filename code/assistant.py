"""The main agent: one language model that chooses which tools it needs to answer a question.

Tools: query the database, read the scene layout, inspect a frame, look at images with the
vision model, and search objects by appearance with CLIP (a vision transformer).
"""
import json
import sqlite3
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
from PIL import Image

import agent
import vision

MAX_ROUNDS = 5          # model turns that may call tools; keeps cost bounded
MAX_ROWS = 60

INVESTIGATE = """An alert was raised: "{alert}"
Investigate it before answering. Check what else the log says about this object, where the
area is, and look at images of it. Then reply in exactly three short lines:
Seen: what the log and images show, saying if the images are unclear
Concern: low, medium or high, with the reason
Do: one action for the property owner"""

SYSTEM = """You are a security analyst agent for a monitored property.
Answer the question using your tools. Pick only the tools you need:
- query_database: counts, times, places, events, alerts, tracked boxes
- scene_layout: what fixed areas exist (doors, stairs, paths, lawns)
- frame_details: what was in one video frame
- search_by_appearance: find which tracked objects look like a description
- look_at_images: see clothing, colours, bags, actions or surroundings
The current source is '{source}'. {scope}
Alerts were decided by fixed rules: explain them, never add or remove one. Never identify a
person or guess intent. Tracked IDs can split or merge, so call counts approximate.
Appearance search only ranks candidates: confirm with look_at_images before stating a match.
If the tools cannot answer, say so. Reply briefly in plain text without markdown.

Database tables (SQLite):
events(source, clock, entity_id, object, location, event, severity, message)
telemetry(source, clock, location, altitude_m, description)
detections(frame, time_s, track_id, object, conf, x1, y1, x2, y2, zone, entity_id)  -- video only

Overview of this source:
{overview}"""

_embeddings = {}        # CLIP image vectors per database, built on first search
_clip = None


def read_only(db, source=None):
    """A connection that can only read, and gives up on queries that run too long.
    With a source, the table names show only that source's rows."""
    con = sqlite3.connect(f"file:{Path(db).resolve().as_posix()}?mode=ro", uri=True)
    if source is not None:
        quoted = "'" + source.replace("'", "''") + "'"
        # temporary views take precedence over the real tables, whatever the model's SQL says
        for table in ("events", "telemetry"):
            con.execute(f"CREATE TEMP VIEW {table} AS SELECT * FROM main.{table} WHERE source = {quoted}")
        if source != "video" and con.execute(
                "SELECT 1 FROM main.sqlite_master WHERE name = 'detections'").fetchone():
            con.execute("CREATE TEMP VIEW detections AS SELECT * FROM main.detections WHERE 0")
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
    con.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY)
    deadline = time.time() + 5
    con.set_progress_handler(lambda: int(time.time() > deadline), 10_000)
    return con


def clip():
    global _clip
    if _clip is None:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        name = "openai/clip-vit-base-patch32"
        _clip = (torch, CLIPModel.from_pretrained(name, use_safetensors=True).eval(),
                 CLIPProcessor.from_pretrained(name))
    return _clip


def rank_by_text(db, description, top=3):
    """Tracked objects whose close-up best matches the words, as (entity_id, score)."""
    torch, model, processor = clip()
    key = (str(db), Path(db).stat().st_mtime)
    if key not in _embeddings:
        con = read_only(db)
        ids = [r[0] for r in con.execute(
            "SELECT entity_id FROM detections GROUP BY entity_id HAVING MAX(y2 - y1) >= 40")]
        crops = []
        for entity in ids:
            found = vision.close_ups(con, Path(db).parent / "frames", [entity])
            if found:
                crops.append((entity, found[0][1].convert("RGB")))
        con.close()
        if not crops:
            return []
        with torch.no_grad():
            vectors = model.get_image_features(
                **processor(images=[c for _, c in crops], return_tensors="pt"))
        _embeddings[key] = ([e for e, _ in crops], torch.nn.functional.normalize(vectors, dim=1))
    ids, vectors = _embeddings[key]
    with torch.no_grad():
        text = model.get_text_features(**processor(text=[description], return_tensors="pt",
                                                   padding=True, truncation=True))
    scores = vectors @ torch.nn.functional.normalize(text, dim=1)[0]
    best = scores.argsort(descending=True)[:top]
    return [(ids[i], round(float(scores[i]), 3)) for i in best]


def make_tools(llm, source, db, shown):
    """The tools for one question. Images that get looked at are collected in `shown`."""
    folder = Path(db).parent
    is_video = source == "video"
    no_video = "Not available: this source is a scripted scenario with no video."

    @tool
    def query_database(sql: str) -> str:
        """Run one read-only SQLite SELECT. Tables already hold only the current source."""
        if "main." in sql.lower():
            return "Query failed: use the table names without a prefix."
        con = read_only(db, source)
        try:
            cursor = con.execute(sql)
            rows = cursor.fetchmany(MAX_ROWS)
            names = [c[0] for c in cursor.description or []]
            return json.dumps({"columns": names, "rows": rows}, default=str)[:4000]
        except sqlite3.Error as error:
            return f"Query failed: {error}"
        finally:
            con.close()

    @tool
    def scene_layout() -> str:
        """Description of the scene and its named fixed areas."""
        path = folder / "zones.json"
        if not is_video or not path.exists():
            return "No scene layout is available for this source."
        scene = json.loads(path.read_text(encoding="utf-8"))
        areas = [f'{z["name"]} ({z.get("type", "area")}, {z["sensitivity"]} sensitivity)'
                 for z in scene["zones"]]
        return scene.get("description", "") + " Areas: " + ", ".join(areas)

    @tool
    def frame_details(frame: int) -> str:
        """Objects, zones and boxes in one video frame."""
        if not is_video:
            return no_video
        con = read_only(db)
        rows = con.execute("SELECT entity_id, object, zone, ROUND(time_s, 1) FROM detections "
                           "WHERE frame = ?", (frame,)).fetchall()
        last = con.execute("SELECT MAX(frame) FROM detections").fetchone()[0]
        con.close()
        return json.dumps({"last_frame": last, "entity_object_zone_seconds": rows})

    @tool
    def search_by_appearance(description: str) -> str:
        """Rank tracked objects by how well they look like a description, e.g. 'person with a backpack'."""
        if not is_video:
            return no_video
        try:
            found = rank_by_text(db, description[:200])
        except ImportError:
            return "Appearance search is not available on this server."
        return json.dumps({"candidates_unconfirmed": found}) if found else "No images to search."

    @tool
    def look_at_images(question: str, entity_ids: list[str] = [], frame: int = -1) -> str:
        """Look at the video. Give entity_ids for close-ups, or a frame number for one whole
        frame, or neither for frames spread across the video (use this for the surroundings)."""
        if not is_video:
            return no_video
        con = read_only(db)
        path = folder / "frames" / f"frame_{frame:05d}.jpg"
        if entity_ids:
            images = vision.close_ups(con, folder / "frames", entity_ids)
        elif frame >= 0 and path.exists():
            images = [(f"whole frame {frame}", Image.open(path))]
        else:
            images = vision.whole_frames(con, folder / "frames")
        con.close()
        if not images:
            return "The images are not available."
        content = [{"type": "text", "text": f"Question: {question[:300]}"}]
        for note, image in images:
            url = vision.jpeg_url(image)
            shown.append((note, url))
            content += [{"type": "text", "text": f"Image: {note}"},
                        {"type": "image_url", "image_url": {"url": url}}]
        return (llm | StrOutputParser()).invoke(
            [SystemMessage(content=vision.LOOK), HumanMessage(content=content)])

    return [query_database, scene_layout, frame_details, search_by_appearance, look_at_images]


def investigate(alert, db):
    """The agent looks into one alert by itself. Saved, so each alert is looked into once."""
    con = sqlite3.connect(db)
    try:
        con.execute("CREATE TABLE IF NOT EXISTS investigations (alert TEXT PRIMARY KEY, body TEXT)")
        saved = con.execute("SELECT body FROM investigations WHERE alert = ?", (alert,)).fetchone()
        if saved:
            return json.loads(saved[0])
        text, steps, shown = answer("video", INVESTIGATE.format(alert=alert), db)
        body = {"note": text, "steps": steps,
                "images": [{"note": note.split(";")[0], "url": url} for note, url in shown]}
        if steps:       # a reply made without using any tool is not worth keeping
            con.execute("INSERT OR REPLACE INTO investigations VALUES (?, ?)", (alert, json.dumps(body)))
            con.commit()
        return body
    finally:
        con.close()


def answer(source, question, db):
    """Returns (answer, steps taken, [(note, data URL) of every image looked at])."""
    llm = agent.chat_model()
    shown, steps = [], []
    tools = make_tools(llm, source, db, shown)
    by_name = {t.name: t for t in tools}
    scope = ("It is a processed video: use all tools." if source == "video" else
             "It is a scripted scenario: only the database exists, there is no video.")
    messages = [SystemMessage(content=SYSTEM.format(source=source, scope=scope,
                                                    overview=agent.context(source, db)[:3000])),
                HumanMessage(content=question)]
    thinker = agent.chat_model(tools)
    for _ in range(MAX_ROUNDS):
        reply = thinker.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return str(reply.content).strip() or "The AI gave no answer.", steps, shown
        for call in reply.tool_calls:
            steps.append(f'{call["name"]}({json.dumps(call["args"])[:120]})')
            try:
                result = by_name[call["name"]].invoke(call["args"])
            except Exception as error:      # let the model see the problem and try another way
                result = f"Tool failed: {type(error).__name__}"
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    final = thinker.invoke(messages + [HumanMessage(content="Answer now with what you have.")])
    return str(final.content).strip() or "I could not finish within the step limit.", steps, shown
