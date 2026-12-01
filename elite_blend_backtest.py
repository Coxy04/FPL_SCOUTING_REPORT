"""Would blending elite interest into the transfer ranking have picked better players this season?

Walk-forward over 2026-27: for each decision gameweek g, the elite-interest model is trained ONLY on
gameweeks before g (labels known by then) and predicts g. Players are then ranked three ways among
regulars (180+ minutes in the last three):
  model  -- the production 5-week forecast from that week's prediction snapshot
  elite  -- the elite-interest probability
  blend  -- average of the two percentile ranks
and each ranking is scored against what the players actually scored from g onward (up to 5 GWs):
Spearman, and the mean actual points of the top 5 per position (what a transfer would buy).
Also a budget squad: the best 1-4-4-2 XI under GBP 83m picked greedily by each score.
Output fpl_ml_elite_blend_backtest.json.
"""
import json
from collections import defaultdict

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

from elite_interest import ELITE_BUY_THRESHOLD, ELITE_TIERS, FEATURES, build_panel
from elite_study import TIERS, load_manager, load_snapshots, sample_tier
from fpl_ml_model import ensure_utf8_stdout, fetch_all_histories, get_json

OUTPUT_FILE = "fpl_ml_elite_blend_backtest.json"
FIRST_DECISION = 6
FORMATION = {"DEF": 4, "MID": 4, "FWD": 2}
XI_BUDGET = 78.0  # outfield ten, leaving ~GBP 5m for a keeper


def spearman(a, b):
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def pick_xi(frame, score):
    budget, chosen = XI_BUDGET, []
    need = dict(FORMATION)
    for _, p in frame.sort_values(score, ascending=False).iterrows():
        if need.get(p["position"], 0) and p["price"] <= budget - 4.0 * (sum(need.values()) - 1):
            chosen.append(p); need[p["position"]] -= 1; budget -= p["price"]
        if not any(need.values()):
            break
    return pd.DataFrame(chosen)


def main():
    s = requests.Session(); s.headers.update({"User-Agent": "Mozilla/5.0"})
    boot = get_json(s, "bootstrap-static/")
    teams = {t["id"]: t["name"] for t in boot["teams"]}
    for e in boot["elements"]:
        e["team_name"] = teams[e["team"]]
    last_gw = max(e["id"] for e in boot["events"] if e["finished"])
    elite_net = defaultdict(lambda: defaultdict(int))
    for tier in ELITE_TIERS:
        for entry_id, _, _ in sample_tier(s, TIERS[tier], False):
            m = load_manager(s, entry_id, last_gw, False)
            chip_gws = {c["event"] for c in m["history"].get("chips", []) if c["name"] in ("wildcard", "freehit")}
            for t in m["transfers"]:
                if t["event"] not in chip_gws:
                    elite_net[t["element_in"]][t["event"]] += 1
                    elite_net[t["element_out"]][t["event"]] -= 1
    print("Fetching histories...")
    histories = fetch_all_histories(boot["elements"], s)
    snaps = load_snapshots()
    for gw, f in snaps.items():
        f["rank_in_pos"] = f.groupby("position")["predicted_points_5gw"].rank(ascending=False)
    panel = build_panel(boot, histories, get_json(s, "fixtures/"), elite_net, snaps, list(range(3, last_gw + 1)), boot["total_players"], last_gw)
    panel = panel.dropna(subset=["own_pct_prev"])
    panel["y"] = (panel["elite_net"] >= ELITE_BUY_THRESHOLD).astype(int)

    rows, per_week = [], []
    for g in range(FIRST_DECISION, last_gw + 1):
        if g not in snaps:
            continue
        train, test = panel[panel["gw"] < g], panel[panel["gw"] == g].copy()
        clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8,
                                 colsample_bytree=0.8, random_state=42, verbosity=-1).fit(train[FEATURES], train["y"])
        test["elite"] = clf.predict_proba(test[FEATURES])[:, 1]
        test = test[(test["mins_last3"] >= 180) & test["model_5gw"].notna()].copy()
        test["model"] = test["model_5gw"]
        test["blend"] = test["model"].rank(pct=True) + test["elite"].rank(pct=True)
        test["horizon"] = min(5, last_gw - g + 1)
        w = {"gw": g, "weeks_scored": int(test["horizon"].iloc[0]), "players": int(len(test))}
        for k in ("model", "elite", "blend"):
            w[f"rho_{k}"] = round(spearman(test[k], test["next5_pts"]), 3)
            w[f"top5pos_{k}"] = round(float(test.groupby("position").apply(lambda d: d.nlargest(5, k)["next5_pts"].mean(), include_groups=False).mean()), 2)
            xi = pick_xi(test, k)
            w[f"xi_{k}"] = round(float(xi["next5_pts"].sum()), 1) if len(xi) else None
        per_week.append(w)
        print(f"  GW{g} ({w['weeks_scored']} wk): rho model {w['rho_model']} elite {w['rho_elite']} blend {w['rho_blend']} | "
              f"top-5/pos {w['top5pos_model']} / {w['top5pos_elite']} / {w['top5pos_blend']} | XI {w['xi_model']} / {w['xi_elite']} / {w['xi_blend']}")
    df = pd.DataFrame(per_week)
    full = df[df["weeks_scored"] >= 3]
    summary = {}
    for label, d in (("all decision weeks", df), ("weeks with 3+ scored GWs", full)):
        summary[label] = {k: round(float(d[k].mean()), 3) for k in d.columns if k.startswith(("rho_", "top5pos_", "xi_"))}
        summary[label]["weeks"] = int(len(d))
        s_ = summary[label]
        print(f"\n{label} ({s_['weeks']}): rho model {s_['rho_model']} elite {s_['rho_elite']} blend {s_['rho_blend']} | "
              f"top-5 per position actual {s_['top5pos_model']} / {s_['top5pos_elite']} / {s_['top5pos_blend']} | "
              f"greedy XI actual {s_['xi_model']} / {s_['xi_elite']} / {s_['xi_blend']}")
        wins = int((d["xi_blend"] > d["xi_model"]).sum())
        print(f"  blend XI beat model XI in {wins} of {len(d)} weeks")
    with open(OUTPUT_FILE, "w") as f:
        json.dump({"per_week": per_week, "summary": summary}, f, indent=2)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
