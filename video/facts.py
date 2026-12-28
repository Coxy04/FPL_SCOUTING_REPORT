"""Everything the video is allowed to say, in one dict.

Reads the data baked into docs/index.html, so the video can never disagree with the dashboard, and
works out every total and difference here in code. The script writer is told to do no arithmetic and
checks.py rejects any number that is not in this dict.
"""
import json
import math
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD = ROOT / "docs" / "index.html"
VIEWS = Path(__file__).resolve().parent / "my_views.md"
ADJUSTMENTS = Path(__file__).resolve().parent / "adjustments.md"
STORY = Path(__file__).resolve().parent / "build_story.json"
SERIES_START = 18    # the public scoreboard starts at zero here; everything before it was testing
LONDON = ZoneInfo("Europe/London")
DIFFERENTIAL_MAX_OWNERSHIP = 10.0


def read_dashboard(path=DASHBOARD):
    html = Path(path).read_text(encoding="utf-8")
    out = {}
    for name in ("PLAYERS", "META", "TEAM_HISTORY", "MY_TEAM", "SCORECARD"):
        marker = f"const {name} = "
        out[name] = json.JSONDecoder().raw_decode(html[html.index(marker) + len(marker):])[0]
    return out


def read_views(event, path=VIEWS):
    """The text under '## GW<n>' in my_views.md or adjustments.md, or None if there is none this week."""
    if not Path(path).exists():
        return None
    text = re.sub(r"<!--.*?-->", "", Path(path).read_text(encoding="utf-8"), flags=re.S)
    match = re.search(rf"^## GW{event}\b[^\n]*\n(.*?)(?=^## |\Z)", text, flags=re.S | re.M)
    return (match.group(1).strip() or None) if match else None


def r1(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 1)


def next_week_player(p):
    chance = p.get("chance_of_playing_next_round")
    return {
        "name": p["web_name"], "team": p["team_name"], "position": p["position"],
        "opponent": p["opponent_name"], "venue": "home" if p["was_home"] else "away",
        "price": p["now_cost"] / 10, "predicted": r1(p["predicted_points"]),
        "range_low": r1(p["predicted_points_low"]), "range_high": r1(p["predicted_points_high"]),
        "chance_of_8_plus_pct": round(100 * (p.get("haul_prob") or 0)),
        "owned_pct": r1(p["ownership_pct"]), "predicted_next_5": r1(p.get("predicted_points_5gw")),
        "points_per_game": r1(p.get("season_ppg")),
        "fpl_flag": None if p.get("status", "a") == "a" else p["status"],
        "chance_of_playing_pct": None if chance is None or math.isnan(chance) else int(chance),
    }


def squad_changes(old, new, card):
    """What the model changed in its own team, best swap first. FPL position quotas are fixed, so every arrival has a departure."""
    before, after = {p["id"]: p for p in old}, {p["id"]: p for p in new}
    arrivals = sorted((p for i, p in after.items() if i not in before), key=lambda p: -p["predicted_points"])
    leavers = [card(i) or {"name": p["web_name"], "team": p["team_name"], "position": p["position"]} for i, p in before.items() if i not in after]
    moves = []
    for p in arrivals:
        # Best arrival replaces the weakest leaver in that position; no forecast (a blank gameweek) counts as 0.
        out = min((x for x in leavers if x["position"] == p["position"]), key=lambda x: x.get("predicted") or 0)
        leavers.remove(out)
        if p["is_starter"]:
            moves.append({"out": out, "in": card(p["id"]), "predicted_gain": r1(card(p["id"])["predicted"] - (out.get("predicted") or 0))})
    return len(arrivals), sorted(moves, key=lambda m: -m["predicted_gain"])[:3]


def tracked_weeks(team_history, averages):
    # GW1's pick was made after the event, so it never counts.
    return [{"gw": e["event"], "predicted": r1(e["predicted_total"]), "actual": e["actual_total"],
             "average": e.get("game_average") or averages.get(e["event"])}
            for e in team_history if e.get("actual_total") is not None and not e.get("retrospective")]


def totals(weeks):
    total = lambda key: sum(w[key] or 0 for w in weeks)
    return {
        "weeks_counted": len(weeks), "from_gameweek": weeks[0]["gw"], "to_gameweek": weeks[-1]["gw"],
        "model_predicted": r1(total("predicted")), "model_actual": total("actual"),
        "actual_minus_predicted": r1(total("actual") - total("predicted")), "game_average": total("average"),
        "model_vs_average": total("actual") - total("average"),
        "weeks_model_beat_average": sum(w["actual"] > (w["average"] or 0) for w in weeks),
    }


def how_we_built_it(meta):
    """Video 1's material. Counts come from the code and data; the rest is build_story.json, where every line names its evidence."""
    source = (ROOT / "fpl_ml_model.py").read_text(encoding="utf-8")
    signals = re.findall(r'"(\w+)"', re.search(r"^FEATURES = \[(.*?)^\]", source, re.S | re.M)[1])
    return {
        "past_performances_learned_from": meta["training_rows_total"], "this_season": meta["training_rows_current_season"],
        "last_season": meta["training_rows_archive"], "players_forecast": meta["predicted_players"],
        "signals_per_player": sum(not s.startswith("position_") for s in signals), "gameweeks_ahead": meta["max_weeks_ahead"],
        "position_models": 4, "tests_of_what_to_feed_it": len(list(ROOT.glob("ablation_*.py"))),
        **json.loads(STORY.read_text(encoding="utf-8")),
    }


def build(dashboard=None, views=None, start=SERIES_START):
    d = dashboard or read_dashboard()
    meta = d["META"]
    event = meta["next_event"]
    deadline = datetime.fromisoformat(meta["deadline_time"].replace("Z", "+00:00"))
    rows = [p for p in d["PLAYERS"] if p["weeks_ahead"] == 1 and not p.get("is_blank")]
    # A double gameweek gives a player two rows; the first fixture carries the shared fields.
    by_id = {}
    for p in rows:
        if p["id"] in by_id:
            by_id[p["id"]]["predicted_points"] += p["predicted_points"]
            by_id[p["id"]]["opponent_name"] += f" and {p['opponent_name']}"
        else:
            by_id[p["id"]] = dict(p)
    ranked = sorted(by_id.values(), key=lambda p: -p["predicted_points"])

    # The early weeks' game averages are only stored next to my own results. Nothing else about my team is read.
    averages = {h["event"]: h["average"] for h in d["MY_TEAM"]["my_history"]}
    everything = tracked_weeks(d["TEAM_HISTORY"], averages)
    weeks, testing = [w for w in everything if w["gw"] >= start], [w for w in everything if w["gw"] < start]
    history = {e["event"]: e for e in d["TEAM_HISTORY"]}
    last = history[everything[-1]["gw"]]
    squad = {p["web_name"]: p for p in last["squad"]}
    players = []
    for b in last["breakdown"]:
        p, mult = squad[b["web_name"]], 2 if b["captain"] else 1
        predicted, actual = p["predicted_points"], b["actual_points"]
        players.append({
            "name": b["web_name"], "team": p["team_name"], "position": p["position"],
            "opponent": p["opponent_name"], "venue": "home" if p["was_home"] else "away",
            "captain": b["captain"], "predicted": r1(predicted), "actual": actual,
            "difference": r1(actual - predicted), "difference_counting_armband": r1(mult * (actual - predicted)),
            "range_low": r1(p.get("predicted_points_low")), "range_high": r1(p.get("predicted_points_high")),
            "chance_of_8_plus_pct": round(100 * (p.get("haul_prob") or 0)), "owned_pct": r1(p.get("ownership_pct")),
        })
    players.sort(key=lambda p: -p["difference_counting_armband"])

    cap_weeks = [w for w in d["SCORECARD"]["gameweeks"] if w["event"] >= start]
    last_cap = next((w for w in cap_weeks if w["event"] == last["event"]), None)

    team = history.get(event)
    if team is None:
        raise RuntimeError(f"no model team recorded for GW{event}; run pick_team.py and build_dashboard.py first")
    lookup = lambda pid: next_week_player(by_id[pid]) if pid in by_id else None
    captain = lookup(next(p["id"] for p in team["squad"] if p["is_captain"]))
    rival = next_week_player(next(p for p in ranked if p["web_name"] != captain["name"]))
    changes, moves = squad_changes(last["squad"], team["squad"], lookup)
    picked = {p["id"] for p in team["squad"]}
    diff = next((p for p in ranked if p["ownership_pct"] < DIFFERENTIAL_MAX_OWNERSHIP and p.get("status") == "a"
                 and p["position"] != "GK"), None)

    facts = {
        "episode": "weekly" if weeks else "launch", "series_starts_at_gameweek": start,
        "gameweek": event, "last_gameweek": last["event"],
        "deadline": deadline.astimezone(LONDON).strftime("%A %-d %B, %H:%M UK time"),
        "deadline_iso": meta["deadline_time"],
        "last_week": {
            "model_predicted": r1(last["predicted_total"]), "model_actual": last["actual_total"],
            "model_difference": r1(last["actual_total"] - last["predicted_total"]),
            "game_average": last.get("game_average"),
            "model_vs_average": last["actual_total"] - last["game_average"] if last.get("game_average") else None,
            "most_owned_players_team": last.get("template_total"),
            "players": players, "biggest_hit": players[0], "biggest_miss": players[-1],
            "captains": None if not last_cap else {
                "top_prediction": last_cap["model_captain"], "most_owned": last_cap["template_captain"],
                "best_possible": last_cap["best_captain"]},
        },
        "how_the_model_team_works": "The model picks a fresh squad within the 100 million budget every gameweek, with no "
                                    "transfer limits and no automatic substitutions.",
        "captain": {
            "pick": captain, "next_best": rival, "gap_between_them": r1(captain["predicted"] - rival["predicted"]),
            "top_5": [next_week_player(p) for p in ranked[:5]],
        },
        "transfers": {
            "what_this_is": "changes the model made to its own team; it has no transfer limit, so these are ideas, not a plan for one real team",
            "compared_with_gameweek": last["event"], "players_changed": changes, "players_kept": len(team["squad"]) - changes, "moves": moves,
        },
        "differential": {**next_week_player(diff), "in_model_team": diff["id"] in picked} if diff else None,
        "model_team": {
            "predicted_total": r1(team["predicted_total"]),
            "squad": [{**(lookup(p["id"]) or {"name": p["web_name"], "position": p["position"], "predicted": 0}),
                       "starter": p["is_starter"], "captain": p["is_captain"]} for p in team["squad"]],
        },
        "my_views": views if views is not None else read_views(event),
        "adjustments": read_views(event, ADJUSTMENTS),
    }
    if not weeks:    # video 1: how it was built, and one line on how testing went
        del facts["last_week"], facts["transfers"]
        facts["how_we_built_it"] = how_we_built_it(meta)
        facts["testing"] = {**totals(testing), "what_this_is": "testing before this series' scoreboard starts (the dashboard was already public, so do not call it private or secret); the model was still being changed"}
        return facts
    facts["running_total"] = {"weeks": weeks, **totals(weeks),
                              "not_tracked": [n for n in range(weeks[0]["gw"], last["event"]) if n not in {w["gw"] for w in weeks}]}
    if cap_weeks:
        points = lambda who: sum(w[who]["actual"] or 0 for w in cap_weeks)
        facts["captain_record"] = {"weeks": len(cap_weeks), "model_top_pick_points": points("model_captain"),
                                   "most_owned_player_points": points("template_captain"), "best_possible_points": points("best_captain"),
                                   "note": "points before doubling"}
    return facts


def known_players(facts):
    """name -> next-week card, for the player visuals."""
    out = {}
    def add(p):
        if p and p.get("name"):
            out.setdefault(p["name"], {}).update({k: v for k, v in p.items() if v is not None})
    for p in facts["captain"]["top_5"] + facts["model_team"]["squad"] + [facts["captain"]["pick"], facts["captain"]["next_best"], facts["differential"]]:
        add(p)
    for m in facts.get("transfers", {}).get("moves", []):
        add(m["in"]); add(m["out"])
    return out
