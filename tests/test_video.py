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

from video import checks, facts as vf, gate, make  # noqa: E402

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
        for t in ("Jackson fpl", "Fernandes fpl", "Muharemovic fpl", "fpl gw16"):
            self.assertIn(t, tags)
        self.assertLess(sum(len(t) + 3 for t in tags), 500)

    def test_views_are_read_per_gameweek_and_examples_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "v.md"
            path.write_text("<!--\n## GW7\nexample\n-->\n## GW17\nKeep Calafiori.\n\n## GW18\nOther\n", encoding="utf-8")
            self.assertEqual(vf.read_views(17, path), "Keep Calafiori.")
            self.assertIsNone(vf.read_views(7, path))
            self.assertIsNone(vf.read_views(1, path))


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
