"""Video pipeline tests: no network, no keys. Uses the real GW16 dashboard data frozen in tests/data."""
import copy
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from video import checks, facts as vf, gate, make, voice  # noqa: E402

DATA = Path(__file__).parent / "data"


class VideoFacts(unittest.TestCase):
    def setUp(self):
        self.facts = json.loads((DATA / "gw16_facts.json").read_text(encoding="utf-8"))
        self.script = json.loads((DATA / "gw16_script.json").read_text(encoding="utf-8"))

    def test_running_total_adds_up_and_skips_the_retrospective_week(self):
        r = self.facts["running_total"]
        self.assertEqual(r["model_actual"], sum(w["actual"] for w in r["weeks"]))
        self.assertNotIn(1, [w["gw"] for w in r["weeks"]])
        self.assertEqual(r["not_tracked"], [6, 14])

    def test_captain_miss_counts_double(self):
        miss = self.facts["last_week"]["biggest_miss"]
        self.assertTrue(miss["captain"])
        self.assertAlmostEqual(miss["difference_counting_armband"], 2 * miss["difference"], delta=0.11)

    def test_only_the_models_team_is_in_the_facts(self):
        text = json.dumps(self.facts)
        for word in ("my_team", "my_real_team", "free_transfers", "mine"):
            self.assertNotIn(word, text)
        squad = self.facts["model_team"]["squad"]
        self.assertEqual([p["name"] for p in squad if p["captain"]], [self.facts["captain"]["pick"]["name"]])

    def test_squad_changes_pair_positions_and_rank_by_gain(self):
        p = lambda i, pos, pts, start=True: {"id": i, "web_name": str(i), "team_name": "T", "position": pos, "predicted_points": pts, "is_starter": start}
        cards = {1: 2.0, 3: 6.0, 4: 5.0, 5: 4.0}
        old, new = [p(1, "DEF", 2), p(2, "MID", 1), p(5, "MID", 4)], [p(3, "DEF", 6), p(4, "MID", 5), p(5, "MID", 4)]
        n, moves = vf.squad_changes(old, new, lambda i: {"name": str(i), "position": "DEF" if i in (1, 3) else "MID", "predicted": cards[i]} if i in cards else None)
        self.assertEqual(n, 2)
        self.assertEqual([(m["out"]["name"], m["in"]["name"], m["predicted_gain"]) for m in moves], [("2", "4", 5.0), ("1", "3", 4.0)])

    def test_launch_episode_starts_the_scoreboard_at_zero(self):
        facts = json.loads((DATA / "gw18_launch_facts.json").read_text(encoding="utf-8"))
        script = json.loads((DATA / "gw18_launch_script.json").read_text(encoding="utf-8"))
        self.assertEqual(facts["episode"], "launch")
        self.assertNotIn("running_total", facts)
        self.assertNotIn("last_week", facts)
        self.assertEqual(checks.check(script, facts, set()), [])
        script["sections"][0]["beats"][0]["visual"] = "running_total_chart"
        self.assertIn("no data for the visual", " ".join(checks.check(script, facts, set())))

    def test_only_weeks_from_the_start_count(self):
        history = [{"event": n, "predicted_total": 60, "actual_total": 50 + n, "game_average": 50} for n in (17, 18, 19)]
        weeks = [w for w in vf.tracked_weeks(history, {}) if w["gw"] >= 18]
        self.assertEqual(vf.totals(weeks)["model_actual"], 68 + 69)

    def test_good_script_passes(self):
        self.assertEqual(checks.check(self.script, self.facts, set()), [])

    def test_invented_number_spelled_number_player_and_source_are_rejected(self):
        for field, value, expected in [("narration", "He scored 47.3 points", "47.3"), ("narration", "about forty points", "digits")]:
            bad = copy.deepcopy(self.script)
            bad["sections"][1]["beats"][0][field] = value
            self.assertTrue(any(expected in p for p in checks.check(bad, self.facts, set())))
        bad = copy.deepcopy(self.script)
        bad["sections"][1]["beats"][0].update(visual="player", player="Nobody")
        bad["team_news"] = [{"claim": "x is out", "url": "https://made.up"}]
        problems = " ".join(checks.check(bad, self.facts, {"https://real.example"}))
        self.assertIn("Nobody", problems)
        self.assertIn("not in the search results", problems)

    def test_tags_use_searchable_names_and_fit(self):
        tags = make.tags(self.facts, self.script)
        for t in ("Jackson fpl", "Fernandes fpl", "Jacquet fpl", "fpl gw16"):
            self.assertIn(t, tags)
        self.assertLess(sum(len(t) + 3 for t in tags), 500)

    def test_views_are_read_per_gameweek_and_examples_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "v.md"
            path.write_text("<!--\n## GW7\nexample\n-->\n## GW17\nKeep Calafiori.\n\n## GW18\nOther\n", encoding="utf-8")
            self.assertEqual(vf.read_views(17, path), "Keep Calafiori.")
            self.assertIsNone(vf.read_views(7, path))
            self.assertIsNone(vf.read_views(1, path))


class Voice(unittest.TestCase):
    def test_pieces_join_into_written_words(self):
        pieces = [("78.5", "", 0.1, 0.9), ("%", " ", None, None), ("own", " ", 0.9, 1.1), ("him", "", 1.1, 1.3), (".", "", None, None)]
        self.assertEqual(voice.group_words(pieces, "78.5% own him."), [["78.5%", 0.1, 0.9], ["own", 0.9, 1.1], ["him.", 1.1, 1.3]])
        self.assertIsNone(voice.group_words(pieces, "something else"))

    def test_names_are_marked_whole_words_only(self):
        self.assertIn("[Groß](/", voice.mark_names("Groß, at home."))
        self.assertEqual(voice.mark_names("Rayan"), "Rayan")


class Gate(unittest.TestCase):
    now = datetime(2026, 12, 18, 12, tzinfo=timezone.utc)

    def world(self, hours, played=True, checked=True):
        events = [{"id": 15, "deadline_time": "2026-12-12T11:00:00Z", "finished": checked, "data_checked": checked},
                  {"id": 16, "deadline_time": (self.now + timedelta(hours=hours)).isoformat(), "finished": False, "data_checked": False}]
        return events, [{"event": 15, "finished_provisional": played}, {"event": 16, "finished_provisional": False}]

    def test_window(self):
        for hours, played, checked, done, due in [
            (24, True, True, [], True), (60, True, True, [], False), (1, True, True, [], False),
            (24, False, False, [], False), (24, True, False, [], False), (6, True, False, [], False), (24, True, True, ["2026-27-gw16"], False)]:
            events, fixtures = self.world(hours, played, checked)
            self.assertEqual(gate.decide(events, fixtures, done, self.now)[0], due, (hours, played, checked, done))


if __name__ == "__main__":
    unittest.main()
