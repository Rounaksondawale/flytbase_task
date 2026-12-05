"""python -m unittest test_events   (from the code folder)"""
import unittest

import events as e
import motion


def run(frames):
    return e.scenario_events({"name": "t", "frames": [
        {"time": t, "location": place, "text": text} for t, place, text in frames]}, {"main gate"})


def kinds(found):
    return [x["event"] for x in found]


class Rules(unittest.TestCase):
    def test_truck_logged_correctly(self):
        found = run([("12:00:00", "garage", "blue Ford F150 truck parked at garage")])
        self.assertEqual(found[0]["object"], "truck")
        self.assertEqual(found[0]["message"], "Blue Ford F150 spotted at garage, 12:00:00.")

    def test_alert_raised_at_midnight(self):
        found = run([("00:01:00", "main gate", "person at gate"), ("00:01:40", "main gate", "person at gate")])
        self.assertEqual(kinds(found), ["spotted", "night_presence", "loitering"])
        self.assertEqual(found[-1]["severity"], "critical")

    def test_daytime_passer_by_raises_nothing(self):
        found = run([("12:00:00", "main gate", "person walking"), ("12:00:05", "main gate", "person walking")])
        self.assertEqual(kinds(found), ["spotted"])

    def test_vehicle_returning_is_flagged_once(self):
        found = run([("09:00:00", "garage", "blue truck"), ("09:01:00", "garage", "blue truck"),
                     ("15:00:00", "main gate", "blue truck")])
        self.assertEqual(kinds(found), ["spotted", "spotted", "repeat_visit"])

    def test_different_colour_is_a_different_vehicle(self):
        found = run([("09:00:00", "garage", "blue truck"), ("15:00:00", "garage", "red truck")])
        self.assertNotIn("repeat_visit", kinds(found))

    def test_emergency(self):
        found = run([("14:00:00", "warehouse", "smoke from roof")])
        self.assertEqual((found[0]["event"], found[0]["severity"]), ("emergency", "critical"))

    def test_words_inside_other_words_do_not_match(self):
        self.assertEqual(run([("14:00:00", "yard", "firewood and a carpet")]), [])


class Video(unittest.TestCase):
    def test_zone_flicker_ignored_and_real_move_logged(self):
        rows = [(f, "P1", "person", "b" if f == 20 else "a") for f in range(40)]
        rows += [(f, "P1", "person", "b") for f in range(40, 80)]
        found = e.video_events(rows, 24, set())
        self.assertEqual(kinds(found), ["spotted", "entered_zone"])

    def test_noise_track_ignored(self):
        self.assertEqual(e.video_events([(0, "P1", "person", "a")], 24, set()), [])


class DashboardRules(unittest.TestCase):
    # 10 frames per second: person P1 on the lawn for 6s, car C2 elsewhere for 2s
    ROWS = ([(n, "P1", "person", "left_lawn") for n in range(60)]
            + [(n, "C2", "car", "unzoned") for n in range(20)])

    def run_rule(self, obj, area, wait, rows=None):
        rule = (1, obj, area, wait, "warning")
        return e.rule_events(rows or self.ROWS, [rule], 10, 14 * 3600, "campus")

    def test_fires_once_after_the_stay(self):
        found = self.run_rule("person", "left_lawn", 5)
        self.assertEqual([e["message"] for e in found],
                         ["Person P1 stayed in left lawn for 5s, 14:00:05."])

    def test_object_area_and_duration_must_match(self):
        self.assertEqual(self.run_rule("person", "left_lawn", 10), [])
        self.assertEqual(self.run_rule("car", "left_lawn", 0), [])
        self.assertEqual([e["entity_id"] for e in self.run_rule("any", "", 0)], ["P1", "C2"])

    def test_typed_part_of_a_name_matches_the_area(self):
        self.assertEqual([e["location"] for e in self.run_rule("person", "Lawn", 5)], ["left lawn"])
        self.assertEqual(self.run_rule("person", "law", 5), [])

    def test_a_moving_rule_ignores_standing_objects(self):
        parked = [(n, "C1", "car", "road", 100, 100, 140, 120) for n in range(50)]
        driving = [(n, "C2", "car", "road", 6 * n, 200, 6 * n + 40, 220) for n in range(50)]
        found = e.rule_events(parked + driving, [(1, "car", "road", 0, "warning", 1)], 10, 0, "site")
        self.assertEqual([x["entity_id"] for x in found], ["C2"])

    def test_a_long_break_restarts_the_stay(self):
        rows = [(n, "P1", "person", "left_lawn") for n in [*range(30), *range(60, 90)]]
        self.assertEqual(self.run_rule("person", "left_lawn", 5, rows), [])


class Movement(unittest.TestCase):
    FPS = 10

    def car(self, entity, positions):
        """One 40 px long car; positions are its left edge, frame by frame."""
        return [(n, entity, "car", "road", x, 100, x + 40, 120) for n, x in enumerate(positions)]

    def found(self, rows):
        return [(kind, ids) for _, kind, ids, _ in motion.analyse(rows, self.FPS)]

    def test_parked_then_started_moving(self):
        rows = self.car("C1", [100] * 60 + [100 + 6 * n for n in range(40)])
        self.assertEqual(self.found(rows), [("parked", ["C1"]), ("started_moving", ["C1"])])

    def test_moving_then_stopped(self):
        rows = self.car("C1", [6 * n for n in range(30)] + [174] * 80)
        self.assertEqual(self.found(rows), [("stopped", ["C1"])])

    def test_fast_contact_where_both_stay_stopped_is_a_possible_collision(self):
        left = self.car("C1", [100 + 8 * n for n in range(30)] + [332] * 70)
        right = self.car("C2", [600 - 8 * n for n in range(30)] + [368] * 70)
        self.assertIn(("possible_collision", ["C1", "C2"]), self.found(left + right))

    def test_passing_cars_are_not_a_collision(self):
        left = self.car("C1", [100 + 8 * n for n in range(80)])
        right = self.car("C2", [600 - 8 * n for n in range(80)])
        self.assertEqual(self.found(left + right), [])

    def test_slow_parking_beside_another_car_is_not_a_collision(self):
        parked = self.car("C1", [300] * 140)
        arriving = self.car("C2", [420 - n for n in range(83)] + [337] * 57)
        self.assertNotIn("possible_collision", [k for k, _ in self.found(parked + arriving)])


if __name__ == "__main__":
    unittest.main()
