"""The public website: python -m unittest tests.test_site"""
import importlib.util
import json
import re
import unittest
from html import unescape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("site_build", ROOT / "site" / "build.py")
site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site)
CONFIG = {"name": "Test <site>", "url": "", "youtube_url": "", "contact_email": "", "next_season": "2027/28"}


class Site(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dashboard = site.vf.read_dashboard()
        cls.scored = [w["gw"] for w in site.vf.tracked_weeks(cls.dashboard["TEAM_HISTORY"], {})]
        cls.launch, _ = site.render(cls.dashboard, CONFIG, start=max(cls.scored) + 1)
        cls.weekly, _ = site.render(cls.dashboard, CONFIG, start=cls.scored[-3])

    def test_everything_is_filled_in_and_escaped(self):
        for page in (self.launch, self.weekly):
            self.assertNotRegex(page, r"\{\{|\bNone\b|\bnan\b")
            self.assertIn("Test &lt;site&gt;", page)
            self.assertNotIn("<site>", page)

    def test_the_pitch_adds_up_to_the_locked_prediction(self):
        points = [float(x) for x in re.findall(r'class="pts">([\d.]+)', self.launch)]
        captain = float(re.search(r'<li class=cap>.*?class="pts">([\d.]+)', self.launch)[1])
        total = float(re.search(r"The model says ([\d.]+) points", self.launch)[1])
        self.assertEqual(len(points), 11)
        self.assertAlmostEqual(sum(points) + captain, total, delta=0.6)    # 12 numbers, each rounded to 0.1

    def test_nobodys_own_team_is_on_the_page(self):
        mine = json.dumps(self.dashboard["MY_TEAM"])
        event = self.dashboard["META"]["next_event"]
        model = {p["web_name"] for t in self.dashboard["TEAM_HISTORY"] for p in t["squad"]}
        shown = set(re.findall(r'<strong>([^<]+)</strong><small>', self.launch))
        top = {p["web_name"] for p in sorted((p for p in self.dashboard["PLAYERS"] if p["weeks_ahead"] == 1), key=lambda p: -p["predicted_points"])[:8]}
        self.assertTrue({unescape(s) for s in shown} <= model | top)
        for private in ("team_name", "manager_name", "player_name", "entry_name"):
            value = re.search(rf'"{private}": "([^"]+)"', mine) if private != "team_name" else None
            if value:
                self.assertNotIn(value[1], self.launch + self.weekly)
        self.assertGreater(event, 0)

    def test_scores_appear_only_once_counted(self):
        self.assertIn("The count starts at zero", self.launch)
        self.assertNotIn('id="last-week"', self.launch)
        self.assertIn("3 gameweeks counted", self.weekly)
        self.assertEqual(self.weekly.count("<h3>Gameweek "), 4)    # three scored, one waiting
        self.assertIn('id="last-week"', self.weekly)


if __name__ == "__main__":
    unittest.main()
