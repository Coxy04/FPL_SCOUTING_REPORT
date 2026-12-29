"""Player, team and fixture stats for the website.

fetch() downloads this season's match log for every player from the Fantasy Premier League API; build() turns it, plus
the model's forecasts from the dashboard, into the two files the site loads. Rows are arrays (column names once, at the
top) to keep the download small. Only facts about footballers and clubs go in: no manager's team is ever read.
"""
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

MATCH = ["gw", "opp", "home", "gf", "ga", "min", "pts", "g", "a", "cs", "gc", "xg", "xa", "xgc", "sv", "bon", "bps", "cbi", "rec", "tk", "dc", "yc", "rc", "st"]
SOURCE = ["minutes", "total_points", "goals_scored", "assists", "clean_sheets", "goals_conceded", "expected_goals", "expected_assists",
          "expected_goals_conceded", "saves", "bonus", "bps", "clearances_blocks_interceptions", "recoveries", "tackles",
          "defensive_contribution", "yellow_cards", "red_cards", "starts"]
WHY = {
    "minutes": "Minutes played", "minutes_sd": "Steady minutes", "difficulty": "Fixture difficulty", "own_prev_pct": "Popularity with managers",
    "now_cost": "Price", "threat": "Goal threat", "ict_index": "Overall involvement", "expected_goals_conceded": "Chances his team allows",
    "season_ppg": "Points per game", "clearances_blocks_interceptions": "Clearances and blocks", "creativity": "Chance creation",
    "opp_xg_against_form": "Opponent's defence", "opp_xg_for_form": "Opponent's attack", "bps": "Bonus point record", "own_change_prev": "Change in popularity",
    "flow_prev_pct": "Transfers last week", "expected_assists": "Expected assists", "expected_goals": "Expected goals", "own_days_rest": "Days of rest",
    "opp_days_rest": "Opponent's rest", "team_xg_against_form": "His team's defence", "team_xg_for_form": "His team's attack", "bonus": "Bonus points",
    "defensive_contribution": "Defensive actions", "tackles": "Tackles", "recoveries": "Recoveries", "points_form": "Recent points",
    "is_penalty_taker": "Takes penalties", "is_freekick_taker": "Takes free kicks", "is_corner_taker": "Takes corners", "saves": "Saves", "was_home": "Home or away",
}


def fetch():
    from fpl_ml_model import get_json, make_session
    session = make_session()
    bootstrap, fixtures = get_json(session, "bootstrap-static/"), get_json(session, "fixtures/")

    def one(pid):
        history = get_json(session, f"element-summary/{pid}/")["history"]
        time.sleep(0.05)
        return str(pid), {"history": history}
    with ThreadPoolExecutor(6) as pool:
        return {"b": bootstrap, "fx": fixtures, "H": dict(pool.map(one, [p["id"] for p in bootstrap["elements"] if p["minutes"] > 0]))}


def num(x, dp=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    x = round(float(x), dp)
    return int(x) if x.is_integer() else x


def build(raw, dashboard):
    b = raw["b"]
    teams = {t["id"]: t for t in b["teams"]}
    by_name = {t["name"]: t["id"] for t in b["teams"]}
    fixtures = {f["id"]: f for f in raw["fx"]}

    matches, team_xg = {}, {}
    for pid, data in raw["H"].items():
        rows = []
        for r in data["history"]:
            f, home = fixtures[r["fixture"]], r["was_home"]
            if r["team_h_score"] is None:
                continue
            gf, ga = (r["team_h_score"], r["team_a_score"]) if home else (r["team_a_score"], r["team_h_score"])
            # A player's club that day is the other side of the fixture, which stays right after a January move.
            side = f["team_h"] if home else f["team_a"]
            team_xg[r["fixture"], side] = team_xg.get((r["fixture"], side), 0) + float(r["expected_goals"])
            if r["minutes"]:
                rows.append([r["round"], r["opponent_team"], int(home), gf, ga] + [num(r[c]) for c in SOURCE])
        matches[pid] = rows

    results = []
    for f in raw["fx"]:
        if f["finished"] and f["event"]:
            h, a = f["team_h"], f["team_a"]
            xh, xa = num(team_xg.get((f["id"], h), 0)), num(team_xg.get((f["id"], a), 0))
            results.append([f["event"], h, a, 1, f["team_h_score"], f["team_a_score"], xh, xa])
            results.append([f["event"], a, h, 0, f["team_a_score"], f["team_h_score"], xa, xh])

    forecasts = {}
    for p in sorted(dashboard["PLAYERS"], key=lambda p: (p["weeks_ahead"], p.get("fixture_index") or 0)):
        forecasts.setdefault(p["id"], []).append(p)
    players = []
    for p in b["elements"]:
        ahead = forecasts.get(p["id"], [])
        first = ahead[0] if ahead else {}
        chance = p["chance_of_playing_next_round"]
        players.append({
            "id": p["id"], "name": p["web_name"], "full": f'{p["first_name"]} {p["second_name"]}', "team": p["team"], "pos": p["element_type"],
            "price": p["now_cost"] / 10, "rise": num(p["cost_change_start"] / 10), "own": num(p["selected_by_percent"]),
            "in": p["transfers_in_event"], "out": p["transfers_out_event"], "push": num(p.get("price_change_percent"), 0),
            "status": p["status"], "chance": chance, "news": p["news"],
            "pen": p["penalties_order"], "fk": p["direct_freekicks_order"], "cor": p["corners_and_indirect_freekicks_order"],
            "haul": num(first.get("haul_prob")),
            "next": [[f["event"], by_name.get(f["opponent_name"]), int(bool(f["was_home"])), num(f["predicted_points"]),
                      num(f["predicted_points_low"]), num(f["predicted_points_high"])] for f in ahead if not f.get("is_blank")],
            "why": [[WHY[x["feature"]], num(x["contribution"])] for x in first.get("explanation") or [] if x["feature"] in WHY],
        })
    columns = list(players[0])
    m = dashboard["MATCHES"] or {"fixtures": []}
    return {
        "updated": dashboard["META"]["generated_at"], "next": dashboard["META"]["next_event"], "deadline": dashboard["META"]["deadline_time"],
        "last": max((r[0] for r in results), default=0),
        "teams": {t: {"name": x["name"], "short": x["short_name"]} for t, x in teams.items()},
        "columns": columns, "players": [[p[c] for c in columns] for p in players],
        "results": results,
        "fixtures": [[f["event"], by_name[f["home"]], by_name[f["away"]], f["kickoff"], f["xg_home"], f["xg_away"], num(f["p_home"], 3), num(f["p_draw"], 3),
                      num(f["p_away"], 3), num(f["p_cs_home"], 3), num(f["p_cs_away"], 3), f["likely_score"]] for f in m["fixtures"]],
    }, {"columns": MATCH, "players": matches}


def dumps(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
