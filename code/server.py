"""Web dashboard over saved results.

python code/server.py      then open http://127.0.0.1:8000
"""
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from importlib.util import find_spec
from pathlib import Path

from flask import Flask, abort, jsonify, redirect, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

import env                 # noqa: F401  reads .env before anything needs a key
import agent
import assistant
import events as ev

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024     # largest upload
OUTPUT = ev.DB.parent
if os.environ.get("VERCEL"):
    # the project is read-only there, so work on a copy of the demo results in temporary space.
    # Changes such as new rules last only as long as that server instance.
    OUTPUT = Path(tempfile.gettempdir()) / "demo"
    if not OUTPUT.exists():
        shutil.copytree(ev.ROOT / "demo", OUTPUT)
UPLOADS = ev.ROOT / "data" / "uploads"
VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv"}
MAX_SECONDS = 120
# hosts without the vision libraries can still show results, but cannot process uploads
CAN_PROCESS = all(find_spec(m) for m in ("cv2", "ultralytics", "sahi", "supervision", "transformers"))

job = {"state": "idle", "message": "", "video": None}      # one video at a time
job_lock = threading.Lock()


@app.errorhandler(413)
def too_large(error):
    return jsonify(error="The file is too large. The limit is 500 MB."), 413


def complete(db):
    """False for a run that stopped before the events step."""
    con = sqlite3.connect(db)
    found = con.execute("SELECT 1 FROM sqlite_master WHERE name = 'events'").fetchone()
    con.close()
    return bool(found)


def videos():
    """The first clip lives in output/, videos added with run.py in output/<name>/."""
    candidates = {"original": OUTPUT} | {p.parent.name: p.parent for p in sorted(OUTPUT.glob("*/tracking.db"))}
    return {name: path for name, path in candidates.items()
            if (path / "tracking.db").exists() and complete(path / "tracking.db")}


def folder():
    found = videos()
    name = request.args.get("video", "")
    if name not in found:
        abort(404, "Unknown video")
    return found[name]


def rows(sql, params=()):
    con = sqlite3.connect(folder() / "tracking.db")
    con.row_factory = sqlite3.Row
    result = [dict(r) for r in con.execute(sql, params)]
    con.close()
    return result


@app.get("/")
def home():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/views")
def views():
    """The processed videos shown on the page."""
    return jsonify([dict(video=name, source="video",
                         label="Campus walkway" if name == "original" else name.replace("_", " "),
                         thumb=(path / "frames" / "frame_00000.jpg").exists(),
                         playable=(path / "play.webm").exists() or (path / "video_url.txt").exists())
                    for name, path in videos().items()])


@app.get("/api/events")
def list_events():
    source = request.args.get("source", "video")
    frames = rows("SELECT * FROM telemetry WHERE source = ? ORDER BY clock", (source,))
    for f in frames:
        f["object"] = ev.parse(f["description"])[0] if f.get("description") else None
    return jsonify(source=source, frames=frames,
                   events=rows("SELECT clock, severity, object, message FROM events "
                               "WHERE source = ? ORDER BY clock, id", (source,)))


@app.get("/api/frame")
def frame():
    n = request.args.get("n", 0, type=int)
    last = rows("SELECT MAX(frame) AS n FROM detections")[0]["n"]
    columns = {r["name"] for r in rows("SELECT name FROM pragma_table_info('detections')")}
    zone = "zone" if "zone" in columns else "NULL AS zone"
    return jsonify(last=last,
                   objects=rows(f"SELECT object, {zone} FROM detections WHERE frame = ?", (n,)),
                   image=(folder() / "frames" / f"frame_{n:05d}.jpg").exists())


@app.get("/api/find")
def find():
    """Every tracked object of one kind, with when it was seen."""
    return jsonify(rows("SELECT entity_id, MIN(frame) AS frame, ROUND(MIN(time_s), 1) AS first_s, "
                        "ROUND(MAX(time_s), 1) AS last_s FROM detections WHERE object = ? "
                        "GROUP BY entity_id HAVING COUNT(*) >= ? ORDER BY MIN(frame)",
                        (request.args.get("object", ""), ev.MIN_TRACK_FRAMES)))


def rule_state(con):
    ev.rules_table(con)
    found = [dict(zip(("id", "object", "area", "seconds", "severity", "moving"), r)) for r in
             con.execute("SELECT id, object, area, seconds, severity, moving FROM rules ORDER BY id")]
    areas = [r[0] for r in con.execute("SELECT DISTINCT zone FROM detections "
                                       "WHERE zone NOT IN ('unzoned', 'unaligned') ORDER BY zone")]
    objects = [r[0] for r in con.execute("SELECT DISTINCT object FROM detections ORDER BY object")]
    return dict(rules=found, areas=areas, objects=objects)


@app.route("/api/rules", methods=["GET", "POST"])
def rules():
    """List, add or remove (body {"remove": id}) the alert rules of one video."""
    path = folder() / "tracking.db"
    con = sqlite3.connect(path)
    try:
        if request.method == "POST":
            # only JSON is read, which other websites cannot send to this server unasked
            body = request.get_json(silent=True)
            if not isinstance(body, dict):
                abort(400)
            state = rule_state(con)
            if "text" in body:           # a sentence: the AI reads it, the checks below still apply
                text = str(body["text"]).strip()[:200]
                if not text:
                    return jsonify(error="Type a rule."), 400
                if agent.chat_model() is None:
                    return jsonify(error="No AI API key is configured on the server."), 503
                try:
                    body = dict(agent.read_rule(agent.chat_model(), text, state["objects"],
                                                [a.replace("_", " ") for a in state["areas"]]))
                except Exception as error:
                    app.logger.exception("Rule could not be read")
                    reason = "The free AI limit is used up." if limit_reached(error) else "The AI could not read that. Try again."
                    return jsonify(error=reason), 502
                if body.get("problem"):
                    return jsonify(error="Not added: " + str(body["problem"])[:200]), 400
                body.pop("remove", None)         # a sentence can only add
                body.pop("confirm", None)
                place = " ".join(str(body.get("area") or "").lower().split())[:40]
                if place and not any(ev.area_matches(place, a) for a in state["areas"]):
                    return propose_area(place, body)
            if isinstance(body.get("confirm"), dict):      # the owner accepted a proposed area
                try:
                    import areas
                    areas.add(path.parent, body["confirm"].get("name"), body["confirm"].get("polygon"))
                except ImportError:
                    return jsonify(error="This server cannot add areas. Run the dashboard locally."), 503
                except ValueError as error:
                    return jsonify(error=str(error)), 400
                state = rule_state(con)
                body = dict(body.get("rule") or {})
                body["area"] = areas.clean_name(body.get("area")).replace("_", " ")
                body.pop("remove", None)
            if "remove" in body:
                con.execute("DELETE FROM rules WHERE id = ?", (str(body["remove"]),))
            else:
                obj, area = body.get("object"), " ".join(str(body.get("area") or "").lower().split())[:60]
                severity, wait = body.get("severity"), str(body.get("seconds", ""))
                if area and not any(ev.area_matches(area, a) for a in state["areas"]):
                    names = ", ".join(a.replace("_", " ") for a in state["areas"])
                    hint = f"Areas: {names}." if names else (
                        "This video has no named areas yet. Add them with: python code/rezone.py "
                        f"{request.args.get('video')}, or leave the place out of your rule.")
                    return jsonify(error=f"No area called '{area}'. {hint}"), 400
                if (obj not in ["any", *state["objects"]]
                        or severity not in ("warning", "critical")
                        or not wait.isdecimal() or int(wait) > 3600):
                    return jsonify(error="Not understood. Try: a person stays in the left lawn for 5 seconds."), 400
                if len(state["rules"]) >= 10:
                    return jsonify(error="Remove a rule first (10 at most)."), 400
                con.execute("INSERT INTO rules (object, area, seconds, severity, moving) VALUES (?, ?, ?, ?, ?)",
                            (obj, area, int(wait), severity, int(body.get("moving") is True)))
            ev.apply_rules(con)
        return jsonify(rule_state(con))
    finally:
        con.close()


def propose_area(place, rule):
    """The agent looks at the video for a place it has no area for. Nothing is saved yet."""
    try:
        import areas
        found = areas.locate(agent.chat_model(), folder(), place)
    except ImportError:
        return jsonify(error="This server cannot look for new areas. Run the dashboard locally."), 503
    except Exception as error:
        app.logger.exception("Could not look for the area")
        reason = "The free AI limit is used up." if limit_reached(error) else "The AI could not look for it. Try again."
        return jsonify(error=reason), 502
    if found is None:
        return jsonify(error=f"I looked at the video but could not find '{place}'."), 400
    return jsonify(confirm=found, rule=rule)


def limit_reached(error):
    return type(error).__name__ in ("ResourceExhausted", "RateLimitError") or "429" in str(error)


@app.get("/api/brief")
def brief():
    db = folder() / "tracking.db"
    try:
        body = agent.brief(agent.chat_model(), request.args.get("source", "video"), db=db)
    except SystemExit as error:       # unknown source
        return jsonify(error=str(error)), 404
    except Exception as error:
        app.logger.exception("Summary failed")
        reason = "The free AI limit is used up. " if limit_reached(error) else ""
        return jsonify(error=reason + "The summary could not be written right now."), 502
    return jsonify(body or {"summary": None, "actions": []})


@app.get("/api/video")
def video():
    where = folder()
    path = where / "play.webm"
    if not path.exists():
        link = where / "video_url.txt"       # online demo: the video is a static file
        if link.exists():
            return redirect(link.read_text(encoding="utf-8").strip())
        abort(404)
    return send_file(path, mimetype="video/webm", conditional=True)     # allows seeking


@app.get("/api/image")
def image():
    path = folder() / "frames" / f"frame_{request.args.get('n', 0, type=int):05d}.jpg"
    if not path.exists():
        abort(404)
    return send_file(path)


@app.post("/api/reanalyse")
def reanalyse():
    """Forget the saved AI summary and investigations, so the next load writes them again."""
    # only JSON is accepted, which other websites cannot send to this server unasked
    if not isinstance(request.get_json(silent=True), dict):
        abort(400)
    path = folder() / "tracking.db"
    if agent.chat_model() is None:          # never throw results away if they cannot be redone
        return jsonify(error="No AI API key is configured on the server."), 503
    con = sqlite3.connect(path)
    con.executescript("DROP TABLE IF EXISTS briefs; DROP TABLE IF EXISTS investigations;")
    con.close()
    return jsonify(ok=True)


@app.post("/api/investigate")
def investigate():
    """The agent's own look into one alert of this video."""
    body = request.get_json(silent=True) or {}
    alert = str(body.get("alert", ""))
    db = folder() / "tracking.db"
    if not rows("SELECT 1 FROM events WHERE source = 'video' AND severity != 'info' AND message = ?", (alert,)):
        return jsonify(error="No such alert."), 404
    try:
        if agent.chat_model() is None:
            return jsonify(error="No AI API key is configured on the server."), 503
        return jsonify(assistant.investigate(alert, db))
    except Exception as error:
        app.logger.exception("Investigation failed")
        if limit_reached(error):
            return jsonify(error="The free AI limit is used up."), 429
        return jsonify(error=f"The investigation failed ({type(error).__name__})."), 502


@app.post("/api/ask")
def ask():
    body = request.get_json(silent=True) or {}
    question = str(body.get("question") or "").strip()[:300]
    if not question:
        return jsonify(error="Type a question."), 400
    db = folder() / "tracking.db"
    try:
        if agent.chat_model() is None:
            return jsonify(error="No AI API key is configured on the server."), 503
        text, steps, shown = assistant.answer(str(body.get("source", "video")), question, db)
        return jsonify(answer=text, steps=steps,
                       images=[{"note": note.split(";")[0], "url": url} for note, url in shown])
    except SystemExit as error:       # unknown source
        return jsonify(error=str(error)), 400
    except Exception as error:        # quota, network or key problems
        app.logger.exception("AI request failed")
        if limit_reached(error):
            return jsonify(error="The free AI limit is used up. Try again later."), 429
        return jsonify(error=f"The AI request failed ({type(error).__name__}). Try again later."), 502


def process(path, options):
    """Run run.py on an uploaded video and keep the job status up to date."""
    steps = {"1/4": "Detecting and tracking", "2/4": "Mapping zones",
             "3/4": "Matching zones and re-identification", "4/4": "Raising events and alerts"}
    step, last_lines = "Starting", []
    try:
        child = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).with_name("run.py")), str(path), *options],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            env=os.environ | {"PYTHONIOENCODING": "utf-8"})
        for line in child.stdout:
            line = line.strip()
            last_lines = (last_lines + [line])[-15:]
            step = steps.get(line[:3], step)
            job["message"] = f"{step}: {line.split(':')[0]}" if line.startswith("frame ") else step
        if child.wait() == 0:
            job.update(state="done", message="Finished.", video=path.stem)
        else:
            app.logger.error("Processing failed:\n%s", "\n".join(last_lines))
            job.update(state="failed", message=f"Failed during '{step}': {last_lines[-1][:200]}")
    except Exception as error:
        app.logger.exception("Processing failed")
        job.update(state="failed", message=f"Failed: {type(error).__name__}")


@app.get("/api/job")
def job_status():
    return jsonify(job | {"can_process": CAN_PROCESS})


@app.post("/api/upload")
def upload():
    # the custom header stops other websites from posting files to this local server
    if request.headers.get("X-Upload") != "1":
        abort(403)
    if not CAN_PROCESS:
        return jsonify(error="This server cannot process videos. Run the dashboard locally."), 503
    file = request.files.get("video")
    name = secure_filename(file.filename or "") if file else ""
    if Path(name).suffix.lower() not in VIDEO_TYPES:
        return jsonify(error="Choose an MP4, MOV, AVI or MKV video."), 400
    if request.form.get("fixed") != "yes":
        return jsonify(error="Confirm that this is drone video from a fixed viewpoint."), 400
    start = request.form.get("start") or "14:00"
    try:
        hours, minutes = (int(x) for x in start.split(":")[:2])
        altitude = float(request.form.get("altitude") or 20)
        if not (0 <= hours < 24 and 0 <= minutes < 60 and 0 <= altitude <= 500):
            raise ValueError
    except ValueError:
        return jsonify(error="Check the start time and altitude."), 400

    with job_lock:
        if job["state"] == "running":
            return jsonify(error="Another video is still being processed."), 409
        job.update(state="running", message="Saving upload", video=None)
    try:
        import cv2
        UPLOADS.mkdir(parents=True, exist_ok=True)
        # a unique name, so results and zones of an earlier upload are never reused
        path = UPLOADS / f"{Path(name).stem[:30]}_{time.strftime('%H%M%S')}{Path(name).suffix.lower()}"
        file.save(path)
        cap = cv2.VideoCapture(str(path))
        fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        if fps <= 0 or frames <= 0 or frames / fps > MAX_SECONDS:
            path.unlink()
            job.update(state="idle", message="")
            return jsonify(error=f"The video must be readable and at most {MAX_SECONDS} seconds."), 400
    except Exception:
        job.update(state="failed", message="Could not save the upload.")
        raise

    options = [f"--start={hours:02d}:{minutes:02d}", f"--altitude={altitude}"]
    if request.form.get("topdown") == "yes":
        options.append("--topdown")
    # Gemini names the areas; without a key there are no zones or location rules
    if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        options.append("--no-zones")
    threading.Thread(target=process, args=(path, options), daemon=True).start()
    return jsonify(ok=True), 202


@app.post("/api/try")
def try_rules():
    """Run the alert rules on typed frames: 'HH:MM, location, description' per line."""
    frames, skipped = [], []
    for line in str((request.get_json(silent=True) or {}).get("text", "")).splitlines()[:100]:
        parts = [p.strip() for p in line.split(",", 2)]
        try:
            hours, minutes = (int(x) for x in parts[0].split(":")[:2])
            if len(parts) != 3 or not (0 <= hours < 24 and 0 <= minutes < 60):
                raise ValueError
            frames.append({"time": ev.clock(ev.seconds(parts[0])), "location": parts[1].lower(),
                           "text": parts[2]})
        except ValueError:
            if line.strip():
                skipped.append(line)
    found = ev.scenario_events({"name": "yours", "frames": frames}, ev.SENSITIVE_PLACES)
    return jsonify(events=found, skipped=skipped)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
