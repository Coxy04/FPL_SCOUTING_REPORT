"""Core regression tests for the decision logic. Run from the project folder with:

    fpl_env\\Scripts\\python.exe -m unittest discover -s tests -v

No network: every test builds its own small synthetic inputs. Each test names the bug or rule it
protects, so a failure says what broke.
"""
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import fetch_my_team as fmt  # noqa: E402
import fpl_ml_model as fm  # noqa: E402
import pick_team as pt  # noqa: E402

POSITIONS = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3


def player(pid, pos, cost, pts, team=None, **extra):
    return {"id": pid, "web_name": f"P{pid}", "team_name": team or f"T{pid}", "position": pos, "now_cost": cost, "predicted_points": pts, **extra}


class SeasonLabels(unittest.TestCase):
    def test_season_from_first_deadline(self):
        boot = {"events": [{"id": 2, "deadline_time": "2026-08-22T10:00:00Z"}, {"id": 1, "deadline_time": "2026-08-15T10:00:00Z"}]}
        self.assertEqual(fm.season_of(boot), "2026-27")

    def test_unlabelled_snapshot_is_legacy_season(self):
        self.assertEqual(fm.snapshot_season(pd.DataFrame({"id": [1]})), fm.LEGACY_SEASON)
        self.assertEqual(fm.snapshot_season(pd.DataFrame({"season": ["2027-28"], "id": [1]})), "2027-28")


class TransferFlow(unittest.TestCase):
    def test_flow_is_previous_round_and_managers_are_selected_over_15(self):
        # Two players, 15 managers' worth of selections per round -> managers = sum(selected) / 15.
        rows = []
        for rnd, (s1, s2, f1) in enumerate([(150, 75, 0), (150, 75, 30), (165, 60, -15)], start=1):
            rows += [{"element": 1, "round": rnd, "selected": s1, "transfers_balance": f1}, {"element": 2, "round": rnd, "selected": s2, "transfers_balance": 0}]
        f = fm.flow_by_round(pd.DataFrame(rows)).set_index(["element", "round"])
        managers_r2 = (150 + 75) / 15.0
        self.assertAlmostEqual(f.loc[(1, 3), "flow_prev_pct"], 100 * 30 / managers_r2)      # round 3 sees round 2's flow
        self.assertAlmostEqual(f.loc[(1, 2), "flow_prev_pct"], 0.0)                          # round 2 sees round 1's (0)
        self.assertAlmostEqual(f.loc[(1, 1), "flow_prev_pct"], 0.0)                          # nothing before round 1


class BenchWeight(unittest.TestCase):
    def test_outfield_bench_valued_keeper_bench_tiebreak(self):
        self.assertEqual(pt.bench_weight("GK"), pt.BENCH_GK_WEIGHT)
        self.assertEqual(pt.bench_weight("MID"), pt.BENCH_WEIGHT)
        self.assertGreater(pt.BENCH_WEIGHT, pt.BENCH_GK_WEIGHT)


class SquadOptimiser(unittest.TestCase):
    def test_pick_squad_respects_quotas_budget_and_club_limit(self):
        players = []
        pid = 0
        for pos, n in (("GK", 4), ("DEF", 10), ("MID", 10), ("FWD", 6)):
            for k in range(n):
                pid += 1
                players.append(player(pid, pos, 45 + 5 * (k % 4), 2 + k * 0.5, team=f"T{pid % 8}"))
        squad = pt.pick_squad(players, budget=1000)
        self.assertEqual(len(squad), 15)
        counts = pd.Series([p["position"] for p in squad]).value_counts().to_dict()
        self.assertEqual(counts, pt.SQUAD_QUOTAS)
        self.assertLessEqual(sum(p["now_cost"] for p in squad), 1000)
        self.assertLessEqual(pd.Series([p["team_name"] for p in squad]).value_counts().max(), pt.MAX_PER_CLUB)
        self.assertEqual(sum(1 for p in squad if p["is_starter"]), 11)
        self.assertEqual(sum(1 for p in squad if p.get("is_captain")), 1)

    def test_transfer_budget_charges_kept_players_at_selling_price(self):
        # Bug fixed 2026-12-01: kept players were charged at listed price (60) against a budget of
        # bank + SELLING value (55 each), so a like-for-like swap that fits in the app was refused.
        current = [player(i + 1, pos, 60, 3.0, team=f"T{i}") for i, pos in enumerate(POSITIONS)]
        target = player(99, "MID", 55, 9.0, team="T99")
        all_players = current + [target]
        current_ids = {p["id"] for p in current}
        old_lock = fmt.LOCKED_IDS
        fmt.LOCKED_IDS = set()
        fmt.SELLING_PRICES = {p["id"]: 55 for p in current}
        try:
            squad = fmt.pick_with_transfers(current_ids, current_value=15 * 55, bank=0, all_players=all_players, max_transfers=1)
        finally:
            fmt.LOCKED_IDS = old_lock
            fmt.SELLING_PRICES = {}
        self.assertIsNotNone(squad)
        self.assertIn(99, {p["id"] for p in squad})


class EliteBlend(unittest.TestCase):
    def test_blend_reorders_but_keeps_the_points_scale(self):
        preds = pd.DataFrame({"id": range(1, 13), "weeks_ahead": 1, "minutes": 90.0})
        players = [player(i, "MID", 60, float(20 - i), elite_interest=(0.9 if i == 12 else 0.01)) for i in range(1, 13)]
        before = sorted(p["predicted_points"] for p in players)
        fmt.apply_elite_blend(players, preds.assign(elite_interest=0.0))
        self.assertEqual(sorted(p["predicted_points"] for p in players), before)  # same values, re-dealt
        top_elite = next(p for p in players if p["id"] == 12)
        self.assertGreater(top_elite["predicted_points"], top_elite["model_points"])  # model's worst, elite's favourite -> moved up


class FirstSetChips(unittest.TestCase):
    def timing(self, values):
        return {"free_hit": [{"event": 13 + i, "gap": v, "bench_boost": 5.0, "triple_captain": 6.0, "triple_captain_name": "X"} for i, v in enumerate(values)]}

    def test_hold_when_this_week_best_only_by_noise(self):
        advice = fmt.first_set_chip_advice(self.timing([15.0, 14.0, 12.0, 11.0, 10.0]), {"3xc", "wildcard"}, 13)
        fh = next(a for a in advice if a["chip"] == "freehit")
        self.assertTrue(fh["action"].startswith("HOLD"))

    def test_play_now_when_clearly_best(self):
        advice = fmt.first_set_chip_advice(self.timing([20.0, 14.0, 12.0, 11.0, 10.0]), {"3xc", "wildcard"}, 13)
        self.assertEqual(next(a for a in advice if a["chip"] == "freehit")["action"], "PLAY NOW")

    def test_play_regardless_at_the_last_week(self):
        timing = {"free_hit": [{"event": 19, "gap": 1.0, "bench_boost": 1.0, "triple_captain": 1.0, "triple_captain_name": "X"}]}
        advice = fmt.first_set_chip_advice(timing, {"3xc", "wildcard"}, 19)
        self.assertTrue(all(a["action"] == "PLAY NOW" for a in advice))

    def test_nothing_after_the_first_set_expires(self):
        self.assertEqual(fmt.first_set_chip_advice(self.timing([20.0]), set(), 20), [])


class CaptainRule(unittest.TestCase):
    def test_defers_to_template_inside_margin_and_overrides_outside(self):
        template = player(1, "FWD", 150, 7.0, ownership_pct=75.0)
        close = player(2, "MID", 100, 7.0 + fmt.CAPTAIN_TEMPLATE_MARGIN - 0.1, ownership_pct=20.0)
        rec = fmt.recommend_captain([template, close], [template, close])
        self.assertEqual(rec["chosen_id"], 1)
        far = player(3, "MID", 100, 7.0 + fmt.CAPTAIN_TEMPLATE_MARGIN + 0.5, ownership_pct=20.0)
        rec = fmt.recommend_captain([template, far], [template, far])
        self.assertEqual(rec["chosen_id"], 3)


if __name__ == "__main__":
    unittest.main()
