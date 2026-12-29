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


def tiny_season(dashboard):
    """One real player id, 20 real clubs, one finished match."""
    names = sorted({p["team_name"] for p in dashboard["PLAYERS"]} | {p["opponent_name"] for p in dashboard["PLAYERS"]})
    row = dict.fromkeys(site.stats.SOURCE, 0) | {"minutes": 90, "total_points": 9, "expected_goals": "0.50", "fixture": 7, "round": 1,
                                                 "opponent_team": 1, "was_home": False, "team_h_score": 1, "team_a_score": 2}
    element = {"id": 1, "web_name": "X", "first_name": "A", "second_name": "X", "team": 1, "element_type": 4, "now_cost": 50, "cost_change_start": 0,
               "selected_by_percent": "1.0", "transfers_in_event": 0, "transfers_out_event": 0, "chance_of_playing_next_round": None, "status": "a",
               "news": "", "penalties_order": None, "direct_freekicks_order": None, "corners_and_indirect_freekicks_order": None}
    return {"b": {"teams": [{"id": i + 1, "name": n, "short_name": n[:3]} for i, n in enumerate(names)], "elements": [element]},
            "fx": [{"id": 7, "event": 1, "finished": True, "team_h": 1, "team_a": 2, "team_h_score": 1, "team_a_score": 2}], "H": {"1": {"history": [row]}}}


class Site(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dashboard = site.vf.read_dashboard()
        cls.scored = [w["gw"] for w in site.vf.tracked_weeks(cls.dashboard["TEAM_HISTORY"], {})]
        cls.launch, _ = site.render(cls.dashboard, CONFIG, start=max(cls.scored) + 1)
        cls.weekly, _ = site.render(cls.dashboard, CONFIG, start=cls.scored[-3])

        dashboard = {**cls.dashboard, "MATCHES": site.read_matches()}
        cls.data, cls.matches = site.stats.build(tiny_season(cls.dashboard), dashboard)

    def test_stats_use_the_club_a_player_was_at_that_day(self):
        # Player 1 plays for team 1 now, but was at team 2 (away to team 1) in gameweek 1.
        gw1 = [r for r in self.data["results"] if r[0] == 1]
        self.assertEqual(gw1, [[1, 1, 2, 1, 1, 2, 0, 0.5], [1, 2, 1, 0, 2, 1, 0.5, 0]])
        row = dict(zip(self.matches["columns"], self.matches["players"]["1"][0]))
        self.assertEqual((row["opp"], row["home"], row["gf"], row["ga"], row["pts"], row["xg"]), (1, 0, 2, 1, 9, 0.5))

    def test_every_club_has_its_own_shirt(self):
        source = (ROOT / "site" / "app.js").read_text(encoding="utf-8")
        kits = dict(re.findall(r'\b([A-Z]{3}): \[([^\]]+)\]', source[source.index("const KIT"):source.index("const PATTERN")]))
        clubs = {f[k] for f in site.read_matches()["fixtures"] for k in ("home_short", "away_short")}
        self.assertEqual(clubs - set(kits), set(), "clubs with no shirt")
        self.assertEqual(len(set(kits.values())), len(kits), "two clubs share a shirt")

    def test_stats_files_are_plain_json_with_five_forecasts(self):
        text = site.stats.dumps(self.data)    # allow_nan=False, so this raises on NaN
        self.assertEqual(json.loads(text)["columns"], self.data["columns"])
        player = dict(zip(self.data["columns"], self.data["players"][0]))
        self.assertTrue(all(len(f) == 6 for f in player["next"]))

    def test_everything_is_filled_in_and_escaped(self):
        for page in (self.launch, self.weekly):
            self.assertNotRegex(page, r"\{\{|\bNone\b|\bnan\b")
            self.assertIn("Test &lt;site&gt;", page)
            self.assertNotIn("<site>", page)

    def test_the_pitch_adds_up_to_the_locked_prediction(self):
        points = [float(x) for x in re.findall(r'class="pts">([\d.]+)', self.launch)]
        captain = float(re.search(r'<li class=cap>.*?class="pts">([\d.]+)', self.launch)[1])
        total = float(re.search(r"([\d.]+) points predicted</p>", self.launch)[1])
        self.assertEqual(len(points), 11)
        self.assertAlmostEqual(sum(points) + captain, total, delta=0.6)    # 12 numbers, each rounded to 0.1

    def test_the_squad_to_copy_is_fifteen_players_in_budget(self):
        table = self.launch[self.launch.index('class="grid tight squad"'):]
        table = table[:table.index("</table>")]
        self.assertEqual(table.count('href="#player-'), 15)
        prices = [float(x) for x in re.findall(r"£([\d.]+)m", table)]
        self.assertAlmostEqual(sum(prices[:-1]), prices[-1], places=1)

    def test_nobodys_own_team_is_on_the_page(self):
        mine = json.dumps(self.dashboard["MY_TEAM"], ensure_ascii=False)
        model = {p["web_name"] for t in self.dashboard["TEAM_HISTORY"] for p in t["squad"]}
        shown = set(re.findall(r'<strong>([^<]+)</strong><small>', self.launch))
        self.assertTrue({unescape(s) for s in shown} <= model)
        everything = self.launch + self.weekly + json.dumps(self.data, ensure_ascii=False)
        for key in ("manager_name", "player_name", "entry_name"):
            for value in re.findall(rf'"{key}": "([^"]+)"', mine):
                self.assertNotIn(value, everything)

    def test_scores_appear_only_once_counted(self):
        self.assertIn("The count starts at zero", self.launch)
        self.assertNotIn('id="last-week"', self.launch)
        self.assertIn("3 gameweeks counted", self.weekly)
        self.assertEqual(self.weekly.count("<h3>Gameweek "), 4)    # three scored, one waiting
        self.assertIn('id="last-week"', self.weekly)


if __name__ == "__main__":
    unittest.main()
