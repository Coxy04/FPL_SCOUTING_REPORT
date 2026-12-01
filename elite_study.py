"""What do good managers actually do each week, and what does our data say about those decisions?

Nathan's ask (2026-12-01, after GW12, 7.58M overall): "go back and look at what the top players did
each week and try apply data to those decisions". The FPL API exposes every manager's picks,
transfers, chips and weekly points, and the overall league (id 314) is paginated by rank, so a
slice of managers at any rank is 50 entries per page. This samples four tiers -- the top 50, rank
~10k, rank ~100k (the target) and rank ~1M -- plus Nathan, pulls their full season, and reports:

  1. Tier profile: points per week, hits, transfers, bench points, chips and when, captain points,
     how often the captain was the most-owned player, premium count and team value.
  2. The template at the latest GW per tier, and Nathan's overlap with it.
  3. Transfer decisions scored with OUR data: for every transfer from GW3 on, the model's 5-week
     forecast for the player in vs out at the time (prediction_history snapshots), season PPG in vs
     out at the time, and what the two players actually scored over the following weeks. Per tier:
     share of moves the model agreed with, share PPG agreed with, mean realised gain.
  4. Captaincy decisions by tier vs the model's top pick and the most-owned player, in real points.

Every manager's data is cached under elite_cache/ (gitignored) so reruns are cheap. Output:
fpl_ml_elite_study.json. Run: python elite_study.py [--refresh]
"""
import gzip
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import requests

from fpl_ml_model import ensure_utf8_stdout, fetch_all_histories, get_json

CACHE = Path("elite_cache")
OUTPUT_FILE = "fpl_ml_elite_study.json"
OVERALL_LEAGUE = 314
MY_TEAM_ID = 4340534
TIERS = {"top50": 1, "rank~10k": 200, "rank~100k": 2000, "rank~1M": 20000}  # page_standings (50 per page)
PREMIUM_PRICE = 95  # tenths of £m
SNAPSHOT_DIR = Path("prediction_history")
REALISED_WEEKS = 5


def cached_json(session, key, endpoint, refresh=False):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{key}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    data = get_json(session, endpoint)
    path.write_text(json.dumps(data), encoding="utf-8")
    time.sleep(0.08)
    return data


def sample_tier(session, page, refresh):
    data = cached_json(session, f"standings_p{page}", f"leagues-classic/{OVERALL_LEAGUE}/standings/?page_standings={page}", refresh)
    return [(r["entry"], r["rank"], r["total"]) for r in data["standings"]["results"]]


def load_manager(session, entry_id, last_gw, refresh):
    history = cached_json(session, f"entry_{entry_id}_history", f"entry/{entry_id}/history/", refresh)
    transfers = cached_json(session, f"entry_{entry_id}_transfers", f"entry/{entry_id}/transfers/", refresh)
    picks = {}
    for gw in range(1, last_gw + 1):
        try:
            picks[gw] = cached_json(session, f"entry_{entry_id}_gw{gw}", f"entry/{entry_id}/event/{gw}/picks/", refresh)
        except Exception:
            continue
    return {"history": history, "transfers": transfers, "picks": picks}


def load_snapshots(season=None):
    from fpl_ml_model import LEGACY_SEASON, snapshot_season
    season = season or LEGACY_SEASON
    snaps = {}
    for path in sorted(SNAPSHOT_DIR.glob("gw*.csv.gz")):
        gw = int(path.stem[2:4])
        f = pd.read_csv(path)
        if snapshot_season(f) != season:
            continue
        f = f[f["weeks_ahead"] == 1].drop_duplicates("id").set_index("id")
        snaps[gw] = f
    return snaps


def main():
    refresh = "--refresh" in sys.argv
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    boot = get_json(session, "bootstrap-static/")
    elements = {e["id"]: e for e in boot["elements"]}
    name = lambda pid: elements[pid]["web_name"] if pid in elements else f"#{pid}"
    finished = [e["id"] for e in boot["events"] if e["finished"]]
    last_gw = max(finished)
    averages = {e["id"]: e["average_entry_score"] for e in boot["events"] if e["finished"]}
    print(f"Season through GW{last_gw}. Sampling tiers {list(TIERS)} plus Nathan.")

    print("Fetching every player's match history (for PPG-at-the-time and realised points)...")
    histories = fetch_all_histories(boot["elements"], session)
    pts = defaultdict(dict)  # pts[pid][gw] = points that gw (summed over DGW)
    played = defaultdict(dict)
    for pid, h in histories.items():
        for m in h:
            pts[pid][m["round"]] = pts[pid].get(m["round"], 0) + m["total_points"]
            played[pid][m["round"]] = played[pid].get(m["round"], 0) + (1 if m["minutes"] > 0 else 0)

    def ppg_before(pid, gw):
        apps = sum(1 for g in played[pid] if g < gw and played[pid][g])
        return (sum(pts[pid][g] for g in pts[pid] if g < gw) / apps) if apps else 0.0

    def realised(pid, gw):
        weeks = [g for g in range(gw, min(gw + REALISED_WEEKS, last_gw) + 1)]
        return sum(pts[pid].get(g, 0) for g in weeks), len(weeks)

    snaps = load_snapshots()
    print(f"Model snapshots available for GWs {sorted(snaps)}")
    # Most-owned player each GW (template captain) from the latest snapshot's ownership; falls back to current.
    most_owned = {}
    for gw, f in snaps.items():
        most_owned[gw] = int(f["ownership_pct"].idxmax())

    managers = {}
    for tier, page in TIERS.items():
        entries = sample_tier(session, page, refresh)
        print(f"  {tier}: ranks {entries[0][1]}-{entries[-1][1]}, points {min(e[2] for e in entries)}-{max(e[2] for e in entries)}")
        for entry_id, rank, total in entries:
            managers[entry_id] = {"tier": tier, "rank": rank, "total": total, **load_manager(session, entry_id, last_gw, refresh)}
    managers[MY_TEAM_ID] = {"tier": "Nathan", "rank": None, "total": None, **load_manager(session, MY_TEAM_ID, last_gw, refresh)}
    tiers = list(TIERS) + ["Nathan"]
    print(f"Loaded {len(managers)} managers.\n")

    # ---- 1. Tier profile
    profile = {}
    for tier in tiers:
        rows = [m for m in managers.values() if m["tier"] == tier]
        weekly = defaultdict(list); hits = []; bench = []; n_transfers = []; cap_pts = []; cap_template = []; cap_haaland = []
        chips = Counter(); premiums = []; value = []; weekly_vs_avg = []
        for m in rows:
            cur = m["history"].get("current", [])
            for r in cur:
                weekly[r["event"]].append(r["points"] - r["event_transfers_cost"])
                weekly_vs_avg.append(r["points"] - r["event_transfers_cost"] - averages.get(r["event"], 0))
            hits.append(sum(r["event_transfers_cost"] for r in cur))
            bench.append(sum(r["points_on_bench"] for r in cur))
            n_transfers.append(sum(r["event_transfers"] for r in cur))
            for c in m["history"].get("chips", []):
                chips[f"{c['name']}@GW{c['event']}"] += 1
            for gw, p in m["picks"].items():
                cap = next((x["element"] for x in p["picks"] if x["is_captain"]), None)
                if cap is None:
                    continue
                cap_pts.append(pts[cap].get(gw, 0) * (3 if p.get("active_chip") == "3xc" else 2))
                if gw in most_owned:
                    cap_template.append(cap == most_owned[gw])
                cap_haaland.append(name(cap) == "Haaland")
            if last_gw in m["picks"]:
                squad = [x["element"] for x in m["picks"][last_gw]["picks"]]
                premiums.append(sum(1 for pid in squad if elements.get(pid, {}).get("now_cost", 0) >= PREMIUM_PRICE))
                value.append(m["picks"][last_gw]["entry_history"]["value"] / 10)
        n = len(rows) or 1
        profile[tier] = {
            "managers": len(rows),
            "total_points_mean": round(sum(m["total"] or sum(r["points"] - r["event_transfers_cost"] for r in m["history"]["current"]) for m in rows) / n, 1),
            "points_per_week": round(sum(weekly_vs_avg) / max(1, len(weekly_vs_avg)) + sum(averages.values()) / len(averages), 1),
            "vs_game_average_per_week": round(sum(weekly_vs_avg) / max(1, len(weekly_vs_avg)), 2),
            "hits_total": round(sum(hits) / n, 1), "transfers_total": round(sum(n_transfers) / n, 1), "bench_points": round(sum(bench) / n, 1),
            "captain_points_per_week": round(sum(cap_pts) / max(1, len(cap_pts)), 2),
            "captain_is_most_owned_share": round(sum(cap_template) / max(1, len(cap_template)), 2),
            "captain_is_haaland_share": round(sum(cap_haaland) / max(1, len(cap_haaland)), 2),
            "premiums_in_squad": round(sum(premiums) / max(1, len(premiums)), 2), "team_value": round(sum(value) / max(1, len(value)), 1),
            "chips": dict(chips.most_common(8)),
            "weekly_mean": {gw: round(sum(v) / len(v), 1) for gw, v in sorted(weekly.items())},
        }

    # ---- 2. Template per tier at the last GW, Nathan's overlap
    template = {}
    my_squad = {x["element"] for x in managers[MY_TEAM_ID]["picks"].get(last_gw, {"picks": []})["picks"]}
    for tier in TIERS:
        rows = [m for m in managers.values() if m["tier"] == tier and last_gw in m["picks"]]
        own = Counter()
        for m in rows:
            for x in m["picks"][last_gw]["picks"]:
                own[x["element"]] += 1
        top = own.most_common(15)
        template[tier] = {"top15": [(name(pid), round(100 * c / len(rows))) for pid, c in top],
                          "nathan_overlap_top15": sum(1 for pid, _ in top if pid in my_squad)}

    # ---- 3. Transfer decisions scored with our data
    decisions = {}
    for tier in tiers:
        rows = [m for m in managers.values() if m["tier"] == tier]
        recs = []
        for m in rows:
            chip_gws = {c["event"] for c in m["history"].get("chips", []) if c["name"] in ("wildcard", "freehit")}
            for t in m["transfers"]:
                gw = t["event"]
                if gw < 3 or gw in chip_gws or gw > last_gw:
                    continue
                i, o = t["element_in"], t["element_out"]
                rec = {"gw": gw, "in": name(i), "out": name(o), "ppg_in": ppg_before(i, gw), "ppg_out": ppg_before(o, gw)}
                r_in, n_weeks = realised(i, gw); r_out, _ = realised(o, gw)
                rec["realised_gain"] = r_in - r_out; rec["weeks"] = n_weeks
                if gw in snaps and i in snaps[gw].index and o in snaps[gw].index:
                    rec["model_in"] = float(snaps[gw].loc[i, "predicted_points_5gw"]); rec["model_out"] = float(snaps[gw].loc[o, "predicted_points_5gw"])
                recs.append(rec)
        scored = [r for r in recs if "model_in" in r]
        decisions[tier] = {
            "transfers": len(recs),
            "model_agreed_share": round(sum(r["model_in"] > r["model_out"] for r in scored) / max(1, len(scored)), 2),
            "ppg_agreed_share": round(sum(r["ppg_in"] > r["ppg_out"] for r in recs) / max(1, len(recs)), 2),
            "realised_gain_per_transfer": round(sum(r["realised_gain"] for r in recs) / max(1, len(recs)), 2),
            "realised_gain_when_model_agreed": round(sum(r["realised_gain"] for r in scored if r["model_in"] > r["model_out"]) / max(1, sum(r["model_in"] > r["model_out"] for r in scored)), 2),
            "realised_gain_when_model_disagreed": round(sum(r["realised_gain"] for r in scored if r["model_in"] <= r["model_out"]) / max(1, sum(r["model_in"] <= r["model_out"] for r in scored)), 2),
            "most_common_buys": Counter(r["in"] for r in recs).most_common(8),
            "most_common_sells": Counter(r["out"] for r in recs).most_common(8),
        }
        if tier == "Nathan":
            decisions[tier]["every_move"] = recs

    # ---- 4. Captaincy by tier vs model and most-owned
    captaincy = {}
    for tier in tiers:
        rows = [m for m in managers.values() if m["tier"] == tier]
        own_pts, model_pts, template_pts, n = 0, 0, 0, 0
        choices = Counter()
        for m in rows:
            for gw, p in m["picks"].items():
                if gw not in snaps:
                    continue
                cap = next((x["element"] for x in p["picks"] if x["is_captain"]), None)
                if cap is None:
                    continue
                xi = [x["element"] for x in p["picks"] if x["position"] <= 11]
                snap = snaps[gw]
                in_xi = [pid for pid in xi if pid in snap.index]
                model_pick = max(in_xi, key=lambda pid: snap.loc[pid, "predicted_points"]) if in_xi else cap
                own_pts += pts[cap].get(gw, 0); model_pts += pts[model_pick].get(gw, 0); template_pts += pts[most_owned[gw]].get(gw, 0); n += 1
                choices[name(cap)] += 1
        captaincy[tier] = {"weeks": n, "own_captain_pts": round(own_pts / max(1, n), 2), "model_pick_in_their_xi_pts": round(model_pts / max(1, n), 2),
                           "most_owned_pts": round(template_pts / max(1, n), 2), "choices": choices.most_common(6)}

    # ---- print
    print("TIER PROFILE (per manager)")
    cols = ["managers", "total_points_mean", "vs_game_average_per_week", "hits_total", "transfers_total", "bench_points", "captain_points_per_week",
            "captain_is_most_owned_share", "captain_is_haaland_share", "premiums_in_squad", "team_value"]
    print(pd.DataFrame(profile).T[cols].to_string())
    for tier in tiers:
        print(f"  {tier} chips: {profile[tier]['chips']}")
    print("\nWEEKLY POINTS (net of hits)")
    print(pd.DataFrame({t: profile[t]["weekly_mean"] for t in tiers}).assign(game_avg=pd.Series(averages)).to_string())
    print("\nTEMPLATE AT GW%d (ownership %% in tier) and Nathan's overlap" % last_gw)
    for tier in TIERS:
        print(f"  {tier} (overlap {template[tier]['nathan_overlap_top15']}/15): " + ", ".join(f"{n} {p}%" for n, p in template[tier]["top15"]))
    print("\nTRANSFER DECISIONS (GW3+, excluding wildcard/free-hit weeks), scored with our data")
    print(pd.DataFrame(decisions).T[["transfers", "model_agreed_share", "ppg_agreed_share", "realised_gain_per_transfer", "realised_gain_when_model_agreed", "realised_gain_when_model_disagreed"]].to_string())
    for tier in tiers:
        print(f"  {tier} buys: {decisions[tier]['most_common_buys'][:6]}")
        print(f"  {tier} sells: {decisions[tier]['most_common_sells'][:6]}")
    print("\nCAPTAINCY (weeks with a model snapshot), real points per week")
    print(pd.DataFrame(captaincy).T[["weeks", "own_captain_pts", "model_pick_in_their_xi_pts", "most_owned_pts"]].to_string())
    for tier in tiers:
        print(f"  {tier} captains: {captaincy[tier]['choices']}")
    if decisions["Nathan"].get("every_move"):
        print("\nNATHAN'S MOVES")
        for r in decisions["Nathan"]["every_move"]:
            model = f"model {r['model_out']:.1f}->{r['model_in']:.1f}" if "model_in" in r else "no snapshot"
            print(f"  GW{r['gw']:>2} {r['out']} -> {r['in']}: PPG {r['ppg_out']:.1f}->{r['ppg_in']:.1f}, {model}, realised {r['realised_gain']:+d} over {r['weeks']} wk")

    with open(OUTPUT_FILE, "w") as f:
        json.dump({"last_gw": last_gw, "profile": profile, "template": template, "decisions": decisions, "captaincy": captaincy,
                   "tier_points_range": {t: [min(e[2] for e in sample_tier(session, p, False)), max(e[2] for e in sample_tier(session, p, False))] for t, p in TIERS.items()}}, f, indent=2, default=str)
    print(f"\nSaved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
