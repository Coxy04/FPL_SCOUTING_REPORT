"""Do the elite carry a playing bench or dead wood to fund the XI?

Nathan, 2026-12-01. FPL keeps every manager's picks for the current season only (past seasons give
totals and ranks), so this uses the 2026-27 elite sample cached by elite_study.py: 50 managers each
at ranks 1-50, ~10k, ~100k and ~1M, plus Nathan, every gameweek played.

Per manager per gameweek, from each player's own match history:
  bench_cost          price of the four bench players (GBP m)
  fodder              bench players at the position's floor price (GK/DEF 4.0-4.5, MID/FWD 4.5-5.0)
  dead_wood           bench players who played 0 minutes that gameweek
  bench_played        bench players who played at all
  autosub_points      points that came in from the bench (FPL's own auto-substitution total)
  xi_cost             price of the starting eleven
  premium_xi          starters at GBP 9.5m+
Plus what the money bought: average XI points and bench points left unused.
"""
from collections import defaultdict

import numpy as np
import pandas as pd
import requests

from elite_study import MY_TEAM_ID, TIERS, load_manager, sample_tier
from fpl_ml_model import POSITION_MAP, ensure_utf8_stdout, fetch_all_histories, get_json

FLOOR = {"GK": 45, "DEF": 45, "MID": 50, "FWD": 50}


def main():
    s = requests.Session(); s.headers.update({"User-Agent": "Mozilla/5.0"})
    boot = get_json(s, "bootstrap-static/")
    elements = {e["id"]: e for e in boot["elements"]}
    last_gw = max(e["id"] for e in boot["events"] if e["finished"])
    histories = fetch_all_histories(boot["elements"], s)
    mins, pts, price = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for pid, h in histories.items():
        for m in h:
            mins[pid][m["round"]] = mins[pid].get(m["round"], 0) + m["minutes"]
            pts[pid][m["round"]] = pts[pid].get(m["round"], 0) + m["total_points"]
            price[pid][m["round"]] = m["value"]
    managers = []
    for tier, page in TIERS.items():
        for entry_id, _, _ in sample_tier(s, page, False):
            managers.append((tier, load_manager(s, entry_id, last_gw, False)))
    managers.append(("Nathan", load_manager(s, MY_TEAM_ID, last_gw, False)))
    rows = []
    for tier, m in managers:
        for gw, p in m["picks"].items():
            if gw > last_gw or p.get("active_chip") in ("bboost", "freehit"):
                continue
            picks = p["picks"]
            bench = [x["element"] for x in picks if x["position"] > 11]
            xi = [x["element"] for x in picks if x["position"] <= 11]
            pos = lambda pid: POSITION_MAP.get(elements[pid]["element_type"], "?") if pid in elements else "?"
            cost = lambda pid: price[pid].get(gw, elements.get(pid, {}).get("now_cost", 0))
            rows.append({
                "tier": tier, "gw": gw,
                "bench_cost": sum(cost(pid) for pid in bench) / 10,
                "fodder": sum(1 for pid in bench if cost(pid) <= FLOOR.get(pos(pid), 45)),
                "dead_wood": sum(1 for pid in bench if mins[pid].get(gw, 0) == 0),
                "outfield_bench_played": sum(1 for pid in bench if pos(pid) != "GK" and mins[pid].get(gw, 0) > 0),
                "autosub_points": p["entry_history"].get("points_on_bench", 0) if False else None,
                "bench_points_unused": p["entry_history"].get("points_on_bench", 0),
                "xi_cost": sum(cost(pid) for pid in xi) / 10,
                "premium_xi": sum(1 for pid in xi if cost(pid) >= 95),
                "xi_non_players": sum(1 for pid in xi if mins[pid].get(gw, 0) == 0),
                "squad_value": p["entry_history"]["value"] / 10,
                "gw_points": p["entry_history"]["points"] - p["entry_history"]["event_transfers_cost"],
            })
    df = pd.DataFrame(rows)
    order = list(TIERS) + ["Nathan"]
    cols = ["bench_cost", "fodder", "dead_wood", "outfield_bench_played", "bench_points_unused", "xi_cost", "premium_xi", "xi_non_players", "squad_value", "gw_points"]
    table = df.groupby("tier")[cols].mean().reindex(order).round(2)
    print(f"Per manager per gameweek, GW1-{last_gw} 2026-27 (Bench Boost and Free Hit weeks excluded)")
    print(table.to_string())
    print("\nShare of bench players at the floor price, and share who did not play, by tier")
    share = df.groupby("tier")[["fodder", "dead_wood"]].mean().reindex(order) / 4
    print((100 * share).round(0).to_string())
    print("\nHow often an XI player failed to play (the moment a bench matters), per manager-week:")
    print(df.groupby("tier")["xi_non_players"].apply(lambda x: (x > 0).mean()).reindex(order).round(2).to_string())


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
