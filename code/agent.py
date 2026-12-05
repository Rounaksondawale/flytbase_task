"""LLM layer: summary and recommendations, or answers to questions, from the events table.

python agent.py                                  summary and recommendations
python agent.py "What objects were in the video?"
python agent.py --source night_loitering --show  print the data sent, no LLM
Needs OPENROUTER_API_KEY (or GOOGLE_API_KEY). Run events.py first.
"""
import argparse
import hashlib
import json
import os
import sqlite3

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import env          # noqa: F401  reads .env
from events import DB

# tried in order; the later ones are backups
OPENROUTER_MODELS = ("nvidia/nemotron-3.5-super-vl:free", "google/gemma-4-31b-it:free", "openrouter/free")
GEMINI_MODEL = "google_genai:gemini-flash-latest"

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a security analyst for a monitored property. Use only the data given. "
     "Alerts were decided by fixed rules: explain them, never add or remove one. "
     "Do not invent appearance, identity or intent. Tracked IDs can split or merge, "
     "so call counts approximate. If the data cannot answer, say so. "
     "Reply in plain text without markdown."),
    ("human", "{data}\n\nTask: {task}"),
])

SUMMARY = ("Give: 1) a one-sentence summary, 2) each alert with one recommended action. "
           "Write 'No action needed' if there are no alerts.")


def chat_model(tools=None):
    """OpenRouter's free models if there is a key for them, else Gemini, else None."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        from langchain_openai import ChatOpenAI
        first, *backups = [ChatOpenAI(model=m, api_key=key, base_url="https://openrouter.ai/api/v1",
                                      temperature=0, timeout=60, max_retries=1) for m in OPENROUTER_MODELS]
        if tools:
            first, backups = first.bind_tools(tools), [b.bind_tools(tools) for b in backups]
        return first.with_fallbacks(backups)
    google = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if google:
        os.environ["GOOGLE_API_KEY"] = google
        from langchain.chat_models import init_chat_model
        model = init_chat_model(GEMINI_MODEL, temperature=0, timeout=90, max_retries=1)
        return model.bind_tools(tools) if tools else model
    return None


def place(x, y, width, height):
    """Rough position in the picture, such as 'lower right'."""
    row = ("upper", "middle", "lower")[min(int(3 * y / height), 2)]
    column = ("left", "centre", "right")[min(int(3 * x / width), 2)]
    return f"{row} {column}"


def movements(con, min_frames=12):
    """Where each tracked object first and last stood, so direction questions can be answered."""
    if not con.execute("SELECT 1 FROM pragma_table_info('detections') WHERE name = 'entity_id'").fetchone():
        return []
    width, height = con.execute("SELECT MAX(x2), MAX(y2) FROM detections").fetchone()
    seen = {}
    for entity, obj, t, x, y, size in con.execute(
            "SELECT entity_id, object, time_s, (x1 + x2) / 2, y2, y2 - y1 FROM detections ORDER BY frame"):
        seen.setdefault(entity, []).append((obj, t, x, y, size))
    lines = []
    for entity, path in seen.items():
        if len(path) < min_frames:
            continue
        (obj, t0, x0, y0, h0), (_, t1, x1, y1, h1) = path[0], path[-1]
        start, end = place(x0, y0, width, height), place(x1, y1, width, height)
        dx, dy, reach = x1 - x0, y1 - y0, max(h0, h1)
        way = [word for word, moved in (("left", dx < -reach), ("right", dx > reach),
                                        ("up", dy < -reach), ("down", dy > reach)) if moved]
        how = f"moved {' and '.join(way)} in the picture" if way else "moved little"
        lines.append(f"{entity} {obj}: {how}, from {start} to {end}, {t0:.1f}s to {t1:.1f}s")
    return lines


def context(source, db=DB):
    """Counts per object, every alert, and the other events, for one source."""
    con = sqlite3.connect(db)
    counts = con.execute("SELECT object, COUNT(DISTINCT entity_id) FROM events "
                         "WHERE source = ? AND entity_id IS NOT NULL GROUP BY object", (source,)).fetchall()
    rows = con.execute("SELECT severity, event, message FROM events WHERE source = ? "
                       "ORDER BY clock, id", (source,)).fetchall()
    paths = movements(con) if source == "video" else []
    con.close()
    if not rows:
        raise SystemExit(f"No events for source '{source}'. Run events.py first.")
    alerts = [f"[{s}] {m}" for s, _, m in rows if s != "info"]
    other = [m for s, _, m in rows if s == "info"]
    return "\n".join([f"Source: {source}",
                      "Tracked objects: " + ", ".join(f"{o}: {n}" for o, n in counts),
                      "Alerts:", *(alerts or ["none"]), "Events:", *other,
                      *(["Movement of each tracked object:", *paths] if paths else [])])


BRIEF = ('Return only JSON: {{"summary": "one sentence about what happened", '
         '"actions": ["one short recommended action for each alert, in the order listed"]}}')


def brief(llm, source, db=DB):
    """One-sentence summary and an action per alert. Saved, and redone only if the data changes."""
    data = context(source, db)
    key = hashlib.sha256(data.encode()).hexdigest()
    con = sqlite3.connect(db)
    try:
        con.execute("CREATE TABLE IF NOT EXISTS briefs (source TEXT PRIMARY KEY, key TEXT, body TEXT)")
        saved = con.execute("SELECT body FROM briefs WHERE source = ? AND key = ?", (source, key)).fetchone()
        if saved:
            return json.loads(saved[0])
        if llm is None:
            return None
        reply = (PROMPT | llm | JsonOutputParser()).invoke(
            {"data": data, "task": BRIEF.replace("{{", "{").replace("}}", "}")})
        body = {"summary": str(reply["summary"]), "actions": [str(a) for a in reply["actions"]]}
        con.execute("INSERT OR REPLACE INTO briefs VALUES (?, ?, ?)", (source, key, json.dumps(body)))
        con.commit()
        return body
    finally:
        con.close()


RULE = ChatPromptTemplate.from_messages([
    ("system",
     "Turn the owner's sentence into one alert rule. Return only JSON with these keys:\n"
     'object: one of {objects}, or "any"\n'
     "moving: true only if the rule is about something moving or driving, otherwise false\n"
     'area: the area from this list that they mean ({areas}), or a word shared by several of them. '
     'If they name a place that is not in the list, give their own words for it. "" for anywhere\n'
     "seconds: whole number of seconds it must stay, 0 if no duration is given\n"
     'severity: "critical" if they call it urgent, serious or critical, otherwise "warning"\n'
     'problem: "" normally. A rule can ONLY use object, area, moving, duration and severity. A place not in the list is not a problem. If they ask '
     "for anything else (a time of day, a colour, speed, stopping, direction of travel, a count, an unknown object), "
     "say briefly what is not supported instead of leaving it out."),
    ("human", "{text}"),
])


def read_rule(llm, text, objects, areas):
    """What the sentence asks for. The caller checks every value before using it."""
    return (RULE | llm | JsonOutputParser()).invoke(
        {"text": text, "objects": ", ".join(objects), "areas": ", ".join(areas) or "none"})


def ask(llm, source, task=SUMMARY, db=DB):
    return (PROMPT | llm | StrOutputParser()).invoke({"data": context(source, db), "task": task})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default=SUMMARY)
    ap.add_argument("--source", default="video",
                    help="video, day_visits, night_loitering or emergency")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    if args.show:
        print(context(args.source))
    else:
        model = chat_model()
        if model is None:
            raise SystemExit("Set OPENROUTER_API_KEY first.")
        print(ask(model, args.source, args.question))
