"""Second pass over the elite-manager sample (see elite_study.py): HOW the good tiers play, not just
how much they score. Nathan's follow-up questions on 2026-12-01: what formation, who did they bring
in each week and on what evidence.

Per tier (top 50, ~10k, ~100k, ~1M, Nathan), from the cached picks/transfers/histories:
  1. Formation each week (DEF-MID-FWD among starters) and the squad shape behind it: money by
     position, premiums, bench value, how many of the 15 are "nailed".
  2. Week-by-week buys and sells with counts, so the moves that defined each tier's season are
     visible in order.
  3. Evidence at the time of every buy and sell (all computed from gameweeks BEFORE the move):
     points last 3, season PPG, minutes last 3, hauled last week (8+), next-5 fixture difficulty,
     price and price change over the previous 2 GWs, overall ownership (from our snapshots), the
     model's 5-week forecast and the player's rank on it within his position. Then what the player
     actually scored over the following 5 gameweeks. Tier medians for buys vs sells, and the share
     of buys that fit each pattern ("just hauled", "top-20 by model", "rising price", "low owned").
  4. Captaincy each week: the top choices per tier with their share.
  5. Timing vs the crowd: overall ownership of a player at the moment each tier bought him. Low =
     early. The same for sells.
Outputs fpl_ml_elite_study_deep.json and prints the tables. Reads elite_cache/ (run elite_study.py
first); fetches player histories and fixtures.
"""
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import requests

from elite_study import MY_TEAM_ID, TIERS, load_manager, load_snapshots, sample_tier
from fpl_ml_model import POSITION_MAP, ensure_utf8_stdout, fetch_all_histories, get_json

OUTPUT_FILE = "fpl_ml_elite_study_deep.json"
PREMIUM = 95
REALISED_WEEKS = 5


def main():
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    boot = get_json(session, "bootstrap-static/")
    elements = {e["id"]: e for e in boot["elements"]}
    name = lambda pid: elements[pid]["web_name"] if pid in elements else f"#{pid}"
    pos = lambda pid: POSITION_MAP.get(elements[pid]["element_type"], "?") if pid in elements else "?"
    last_gw = max(e["id"] for e in boot["events"] if e["finished"])
    fixtures = get_json(session, "fixtures/")
    fdr = {}  # (team, gw) -> difficulty of that team's fixture(s)
    for f in fixtures:
        if f.get("event"):
            fdr.setdefault((f["team_h"], f["event"]), []).append(f["team_h_difficulty"])
            fdr.setdefault((f["team_a"], f["event"]), []).append(f["team_a_difficulty"])

    print("Fetching player histories...")
    histories = fetch_all_histories(boot["elements"], session)
    pts, mins, value = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for pid, h in histories.items():
        for m in h:
            pts[pid][m["round"]] = pts[pid].get(m["round"], 0) + m["total_points"]
            mins[pid][m["round"]] = mins[pid].get(m["round"], 0) + m["minutes"]
            value[pid][m["round"]] = m["value"]
    snaps = load_snapshots()
    model_rank = {}
    for gw, f in snaps.items():
        f = f.copy()
        f["rank_in_pos"] = f.groupby("position")["predicted_points_5gw"].rank(ascending=False)
        model_rank[gw] = f

    def evidence(pid, gw):
        before = [g for g in pts[pid] if g < gw]
        last3 = sorted(before)[-3:]
        apps = [g for g in before if mins[pid].get(g, 0) > 0]
        team = elements[pid]["team"] if pid in elements else None
        nxt = [np.mean(fdr.get((team, g), [np.nan])) for g in range(gw, gw + 5)]
        nxt = [x for x in nxt if not np.isnan(x)]
        snap = model_rank.get(gw)
        ev = {
            "pts_last3": sum(pts[pid].get(g, 0) for g in last3),
            "season_ppg": (sum(pts[pid][g] for g in apps) / len(apps)) if apps else 0.0,
            "mins_last3": sum(mins[pid].get(g, 0) for g in last3),
            "hauled_last_gw": int(pts[pid].get(gw - 1, 0) >= 8),
            "fdr_next5": float(np.mean(nxt)) if nxt else np.nan,
            "price": (value[pid].get(gw - 1) or elements.get(pid, {}).get("now_cost", 0)) / 10,
            "price_change_2gw": ((value[pid].get(gw - 1, 0) - value[pid].get(gw - 3, value[pid].get(gw - 1, 0))) / 10) if value[pid] else 0.0,
            "ownership_pct": float(snap.loc[pid, "ownership_pct"]) if snap is not None and pid in snap.index else np.nan,
            "model_5gw": float(snap.loc[pid, "predicted_points_5gw"]) if snap is not None and pid in snap.index else np.nan,
            "model_rank_in_pos": float(snap.loc[pid, "rank_in_pos"]) if snap is not None and pid in snap.index else np.nan,
            "realised_next5": sum(pts[pid].get(g, 0) for g in range(gw, min(gw + REALISED_WEEKS, last_gw) + 1)),
        }
        return ev

    managers = {}
    for tier, page in TIERS.items():
        for entry_id, rank, total in sample_tier(session, page, False):
            managers[entry_id] = {"tier": tier, **load_manager(session, entry_id, last_gw, False)}
    managers[MY_TEAM_ID] = {"tier": "Nathan", **load_manager(session, MY_TEAM_ID, last_gw, False)}
    tiers = list(TIERS) + ["Nathan"]
    result = {"last_gw": last_gw, "tiers": {}}

    for tier in tiers:
        rows = [m for m in managers.values() if m["tier"] == tier]
        # 1. formation and shape
        formations = Counter(); shape = defaultdict(list)
        for m in rows:
            for gw, p in m["picks"].items():
                starters = [x["element"] for x in p["picks"] if x["position"] <= 11]
                c = Counter(pos(pid) for pid in starters)
                formations[f"{c['DEF']}-{c['MID']}-{c['FWD']}"] += 1
                if gw == last_gw:
                    squad = [x["element"] for x in p["picks"]]
                    for position in ("GK", "DEF", "MID", "FWD"):
                        shape[f"spend_{position}"].append(sum(elements[pid]["now_cost"] for pid in squad if pos(pid) == position) / 10)
                    shape["premiums"].append(sum(1 for pid in squad if elements.get(pid, {}).get("now_cost", 0) >= PREMIUM))
                    bench = [x["element"] for x in p["picks"] if x["position"] > 11]
                    shape["bench_value"].append(sum(elements[pid]["now_cost"] for pid in bench) / 10)
                    shape["bench_ppg"].append(np.mean([float(elements[pid]["points_per_game"]) for pid in bench]))
                    shape["nailed_15"].append(sum(1 for pid in squad if sum(1 for g in range(max(1, last_gw - 5), last_gw + 1) if mins[pid].get(g, 0) >= 60) >= 5))
        n_weeks = sum(formations.values()) or 1
        # 2. weekly buys/sells; 3. evidence; 5. timing
        weekly = defaultdict(lambda: {"in": Counter(), "out": Counter()})
        buy_ev, sell_ev = [], []
        for m in rows:
            chip_gws = {c["event"] for c in m["history"].get("chips", []) if c["name"] in ("wildcard", "freehit")}
            for t in m["transfers"]:
                gw = t["event"]
                if gw < 2 or gw > last_gw:
                    continue
                weekly[gw]["in"][name(t["element_in"])] += 1
                weekly[gw]["out"][name(t["element_out"])] += 1
                if gw in chip_gws:
                    continue
                buy_ev.append({"gw": gw, "player": name(t["element_in"]), **evidence(t["element_in"], gw)})
                sell_ev.append({"gw": gw, "player": name(t["element_out"]), **evidence(t["element_out"], gw)})
        buys, sells = pd.DataFrame(buy_ev), pd.DataFrame(sell_ev)
        cols = ["pts_last3", "season_ppg", "mins_last3", "fdr_next5", "price", "price_change_2gw", "ownership_pct", "model_5gw", "model_rank_in_pos", "realised_next5"]
        # 4. captaincy per week
        captains = defaultdict(Counter)
        for m in rows:
            for gw, p in m["picks"].items():
                cap = next((x["element"] for x in p["picks"] if x["is_captain"]), None)
                if cap:
                    captains[gw][name(cap)] += 1
        n_rows = len(rows) or 1
        result["tiers"][tier] = {
            "managers": len(rows),
            "formations": {k: round(v / n_weeks, 3) for k, v in formations.most_common(6)},
            "shape": {k: round(float(np.mean(v)), 2) for k, v in shape.items()},
            "weekly": {gw: {"in": weekly[gw]["in"].most_common(5), "out": weekly[gw]["out"].most_common(5)} for gw in sorted(weekly)},
            "buy_median": {c: (round(float(buys[c].median()), 2) if len(buys) and buys[c].notna().any() else None) for c in cols},
            "sell_median": {c: (round(float(sells[c].median()), 2) if len(sells) and sells[c].notna().any() else None) for c in cols},
            "buy_patterns": {} if not len(buys) else {
                "just_hauled": round(float(buys["hauled_last_gw"].mean()), 2),
                "top20_model_in_position": round(float((buys["model_rank_in_pos"] <= 20).mean()), 2),
                "price_rising": round(float((buys["price_change_2gw"] > 0).mean()), 2),
                "owned_under_10pct": round(float((buys["ownership_pct"] < 10).mean()), 2),
                "owned_over_30pct": round(float((buys["ownership_pct"] > 30).mean()), 2),
                "played_60plus_all_last3": round(float((buys["mins_last3"] >= 180).mean()), 2),
            },
            "sell_patterns": {} if not len(sells) else {
                "just_hauled": round(float(sells["hauled_last_gw"].mean()), 2),
                "blanked_last3_under_6pts": round(float((sells["pts_last3"] < 6).mean()), 2),
                "minutes_risk_under_180": round(float((sells["mins_last3"] < 180).mean()), 2),
            },
            "captains": {gw: [(n, round(c / n_rows, 2)) for n, c in captains[gw].most_common(3)] for gw in sorted(captains)},
            "transfers_scored": int(len(buys)),
        }
        if tier == "Nathan":
            result["tiers"][tier]["buys"] = buys.round(2).to_dict("records")

    # ---- print
    T = result["tiers"]
    print("\nFORMATION (share of manager-weeks)")
    for tier in tiers:
        print(f"  {tier:<10} " + ", ".join(f"{k} {100*v:.0f}%" for k, v in T[tier]["formations"].items()))
    print("\nSQUAD SHAPE at GW%d (means)" % last_gw)
    print(pd.DataFrame({t: T[t]["shape"] for t in tiers}).T.to_string())
    print("\nEVIDENCE AT THE TIME OF A BUY (tier medians) and what the buy then scored over 5 GWs")
    print(pd.DataFrame({t: T[t]["buy_median"] for t in tiers}).T.to_string())
    print("\nEVIDENCE AT THE TIME OF A SELL (tier medians)")
    print(pd.DataFrame({t: T[t]["sell_median"] for t in tiers}).T.to_string())
    print("\nBUY PATTERNS (share of buys)")
    print(pd.DataFrame({t: T[t]["buy_patterns"] for t in tiers}).T.to_string())
    print("\nSELL PATTERNS (share of sells)")
    print(pd.DataFrame({t: T[t]["sell_patterns"] for t in tiers}).T.to_string())
    print("\nWEEK BY WEEK -- top-100k tier (buys / sells, count of 50 managers)")
    for gw, w in T["rank~100k"]["weekly"].items():
        print(f"  GW{gw:>2} in: " + ", ".join(f"{n} {c}" for n, c in w["in"]) + "  |  out: " + ", ".join(f"{n} {c}" for n, c in w["out"]))
    print("\nWEEK BY WEEK -- top 50")
    for gw, w in T["top50"]["weekly"].items():
        print(f"  GW{gw:>2} in: " + ", ".join(f"{n} {c}" for n, c in w["in"]) + "  |  out: " + ", ".join(f"{n} {c}" for n, c in w["out"]))
    print("\nCAPTAINS BY WEEK (top-100k tier, share)")
    for gw, c in T["rank~100k"]["captains"].items():
        print(f"  GW{gw:>2}: " + ", ".join(f"{n} {100*s:.0f}%" for n, s in c))
    print("\nNATHAN'S BUYS WITH EVIDENCE")
    for b in T["Nathan"].get("buys", []):
        print(f"  GW{b['gw']:>2} {b['player']:<14} last3 {b['pts_last3']:>3} ppg {b['season_ppg']:.1f} mins3 {b['mins_last3']:>3} hauled {b['hauled_last_gw']} fdr5 {b['fdr_next5']:.1f} "
              f"price {b['price']:.1f} ({b['price_change_2gw']:+.1f}) owned {b['ownership_pct']} model5 {b['model_5gw']} rank {b['model_rank_in_pos']} -> next5 {b['realised_next5']}")
    with open(OUTPUT_FILE, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\nSaved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
