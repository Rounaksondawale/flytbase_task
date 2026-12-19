<div align="center">
  <img src="./assets/banner.svg" alt="Drone Security Analyst" width="100%">

  **[▶ Live demo](https://flytbasetask-ten.vercel.app)** · YOLO11 tracking · zone alerts · LLM agent
</div>

---

# Drone Security Analyst

**Turns drone footage into a searchable event log, location-aware alerts and plain-English answers.**

**[Live demo](https://flytbasetask-ten.vercel.app)** · Python · YOLO11 · CLIP · Gemini / OpenRouter · Flask

> Prototype. Footage is processed beforehand; in the demo, the clock time and altitude are simulated.

<!-- TODO: add a screenshot or GIF of the dashboard here, e.g. docs/dashboard.png -->
<!-- ![Dashboard](docs/dashboard.png) -->

## What it does

A security operator can't watch hours of drone video. This project watches it for them:

1. **Detects and tracks** every person and vehicle in the video and gives each one an ID (P14, C17, ...).
2. **Names the areas** the camera sees (walkway, courtyard, lawn...) by asking a vision model once, then checks the outlines with a human.
3. **Logs events** such as "Person P14 stayed in left walkway extension for 5s", parked or moving vehicles and possible collisions.
4. **Raises alerts** from rules you can edit, for example dwell time in an area.
5. **Answers questions** like "What objects were in the video?" with an agent that picks the right tool (database query, frame inspection, vision model, CLIP appearance search).

## How it works

```
video -> detect + track -> zones + re-identification -> events + alerts -> LLM agent -> web dashboard
        (YOLO11 + SAHI)     (Gemini names the areas)     (SQLite tables)    (tool-using)    (Flask)
```

| Stage | File | What it does |
|---|---|---|
| Detect and track | `code/live_table.py` | One database row per tracked object per frame, plus annotated frames |
| Areas | `code/zones.py`, `code/areas.py`, `code/rezone.py` | Vision model proposes areas; the owner confirms before they are used |
| Enrich | `code/enrich.py`, `code/colour.py` | Adds zone, re-identification and a rough vehicle colour |
| Motion | `code/motion.py` | Parked / started moving / stopped / possible collision, measured in the object's own lengths so near and far objects use the same thresholds |
| Events | `code/events.py` | Turns tracks into logged events and alerts |
| Agent | `code/assistant.py`, `code/agent.py` | One LLM picks tools to answer questions and write summaries and recommendations |
| Dashboard | `code/server.py`, `app.py` | Flask app, deployed on Vercel |

## Run it locally

```bash
git clone https://github.com/Rounaksondawale/flytbase_task.git
cd flytbase_task
pip install -r requirements.txt
```

Create a `.env` file with a key for the LLM features (the agent needs `OPENROUTER_API_KEY` or `GOOGLE_API_KEY`; area detection uses `GEMINI_API_KEY`), then:

```bash
# start the dashboard on saved results
python code/server.py        # open http://127.0.0.1:8000

# process your own video (hovering or fixed camera)
cd code
python run.py ../data/yard.mp4 --start 23:30 --altitude 25
```

Handy commands:

```bash
python events.py --alerts                 # show alerts
python events.py --object truck           # all truck events
python agent.py "What objects were in the video?"
```

Local detection also needs `ultralytics`, `sahi`, `supervision`, `torch` and `opencv`. The online demo does not, because it runs on pre-computed results.

## Limitations

- Works for a hovering or fixed viewpoint. Free-flying footage is not supported.
- The online demo uses pre-processed footage; clock time and altitude are simulated.
- Changes made in the online demo (such as new rules) last only as long as the server instance.

## Tech stack

Python, Flask, YOLO11 (Ultralytics) with SAHI for small objects, CLIP, SQLite, LangChain, Gemini and OpenRouter models, Vercel.
