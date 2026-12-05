"""Server and agent checks that need no AI key or video.  python -m unittest  (from code/)"""
import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import assistant
import events
import server

ALERT = "Person P1 stayed in left lawn for 2s, 14:00:02."


def make_db(folder):
    db = Path(folder) / "tracking.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE detections (frame INT, time_s REAL, entity_id TEXT, object TEXT, zone TEXT)")
    con.executemany("INSERT INTO detections VALUES (?, ?, 'P1', 'person', 'left_lawn')",
                    [(n, n / 10) for n in range(60)])
    con.executescript("""
        CREATE TABLE events (id INTEGER PRIMARY KEY, source TEXT, clock TEXT, entity_id TEXT,
            object TEXT, location TEXT, event TEXT, severity TEXT, message TEXT);
        CREATE TABLE telemetry (source TEXT, clock TEXT, location TEXT, altitude_m REAL, description TEXT);
        INSERT INTO telemetry VALUES ('video', '14:00:00', 'courtyard', 20, NULL);
        INSERT INTO events (source, message, severity) VALUES ('scripted', 'secret', 'info');
    """)
    con.commit()
    con.close()
    return db


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        self.db = make_db(folder)
        patcher = mock.patch.object(server, "videos", lambda: {"t": Path(folder)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = server.app.test_client()

    def add_rule(self, seconds=2):
        return self.client.post("/api/rules?video=t", json={
            "object": "person", "area": "left_lawn", "seconds": str(seconds), "severity": "warning"})

    def alerts(self):
        found = self.client.get("/api/events?video=t").get_json()["events"]
        return [e["message"] for e in found if e["severity"] != "info"]


class Rules(Base):
    def test_adding_a_rule_raises_the_alert_and_removing_clears_it(self):
        self.assertEqual(self.add_rule().status_code, 200)
        self.assertEqual(self.alerts(), [ALERT])
        self.client.post("/api/rules?video=t", json={"remove": 1})
        self.assertEqual(self.alerts(), [])

    def test_bad_rules_and_form_posts_are_refused(self):
        self.assertEqual(self.add_rule(seconds=-1).status_code, 400)
        self.assertEqual(self.client.post("/api/rules?video=t", data={"remove": "1"}).status_code, 400)


class SentenceRules(Base):
    def send(self, reading):
        with mock.patch.object(server.agent, "chat_model", return_value=object()),                 mock.patch.object(server.agent, "read_rule", return_value=reading):
            return self.client.post("/api/rules?video=t", json={"text": "a sentence"})

    def test_a_sentence_becomes_a_rule(self):
        reply = self.send({"object": "person", "area": "left lawn", "seconds": 2,
                           "severity": "warning", "problem": ""})
        self.assertEqual(reply.status_code, 200)
        self.assertEqual(self.alerts(), [ALERT])

    def test_unsupported_or_wrong_readings_are_not_added(self):
        good = {"object": "person", "area": "", "seconds": 0, "severity": "warning", "problem": ""}
        for change in ({"problem": "time of day"}, {"object": "dragon"}):
            self.assertEqual(self.send(good | change).status_code, 400, change)
        self.assertEqual(self.alerts(), [])


class NewAreas(Base):
    def test_an_unknown_place_is_proposed_and_nothing_is_saved(self):
        reading = {"object": "person", "area": "moon", "seconds": 0, "severity": "warning", "problem": ""}
        proposal = {"name": "moon", "polygon": [[0, 0], [10, 0], [10, 10]], "image": "x"}
        import areas
        with mock.patch.object(server.agent, "chat_model", return_value=object()), \
                mock.patch.object(server.agent, "read_rule", return_value=reading), \
                mock.patch.object(areas, "locate", return_value=proposal):
            reply = self.client.post("/api/rules?video=t", json={"text": "someone on the moon"})
        self.assertEqual(reply.get_json()["confirm"]["name"], "moon")
        self.assertEqual(self.client.get("/api/rules?video=t").get_json()["rules"], [])

    def test_bad_outlines_are_refused(self):
        import areas
        for points in (None, [[1, 2]], [[0, 0], [2000, 0], [1, 1]], "abc"):
            self.assertIsNone(areas.pixels(points, 1280, 720), points)


class Agent(Base):
    def test_agent_database_access_is_read_only_and_limited_to_its_source(self):
        con = assistant.read_only(self.db, "video")
        self.addCleanup(con.close)
        self.assertEqual(con.execute("SELECT COUNT(*) FROM events").fetchone()[0], 0)
        with self.assertRaises(sqlite3.Error):
            con.execute("DELETE FROM telemetry")

    def test_only_real_alerts_are_investigated(self):
        reply = self.client.post("/api/investigate?video=t", json={"alert": "made up"})
        self.assertEqual(reply.status_code, 404)

    def test_each_alert_is_investigated_once(self):
        answer = ("Seen: a person", ["query_database({})"], [])
        with mock.patch.object(assistant, "answer", return_value=answer) as called:
            first = assistant.investigate(ALERT, self.db)
            self.assertEqual(assistant.investigate(ALERT, self.db), first)
        self.assertEqual(called.call_count, 1)


if __name__ == "__main__":
    unittest.main()
