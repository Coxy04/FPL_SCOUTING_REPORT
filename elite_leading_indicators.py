"""What do the elite see before the crowd does?

Nathan, 2026-12-01: "clearly they pick the players before the crowd but how do they know who is
going to lead to the crowd following? there must be some early indicators".

Uses the elite sample cached by elite_study.py (top 50, ~10k, ~100k: 150 managers) and every
player's per-gameweek FPL history (points, minutes, starts, xGI, BPS, ICT, price, ownership count,
transfer flow). Builds a player x gameweek panel for GW3..last with every feature computed from
gameweeks BEFORE that one, and two labels:
  elite_net      net buys among the 150 elite managers in that gameweek
  crowd_follow   overall ownership three gameweeks later minus ownership the week before (pp)

Then answers three things:
  1. LEAD TIME. For every player whose overall ownership rose by 5+ points inside four weeks, the
     week of the elite's biggest net buy versus the week of the crowd's biggest inflow.
  2. EARLY INDICATORS. Among players owned by under 15% of the game, compare the week-before
     profile of (a) players the elite bought in numbers and the crowd then followed, (b) players
     the elite bought and the crowd did not follow, (c) everyone else. Medians and the lift of
     each indicator.
  3. A MODEL OF THE ELITE. LightGBM on the same features, trained on GW3-8, tested on GW9-last:
     can we predict who the elite buy next week (AUC, precision of the top 10), and does the
     predicted elite interest rank the following five weeks' points better than, or alongside,
     our own points forecast?
Outputs fpl_ml_elite_leading.json. Evidence only -- nothing here changes a recommendation.
"""
import json
from collections import defaultdict

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

from elite_study import TIERS, load_manager, load_snapshots, sample_tier
from fpl_ml_model import POSITION_MAP, ensure_utf8_stdout, fetch_all_histories, get_json

OUTPUT_FILE = "fpl_ml_elite_leading.json"
ELITE_TIERS = ("top50", "rank~10k", "rank~100k")
ELITE_BUY_THRESHOLD = 5       # net buys among 150 elite managers that count as "the elite moved"
LOW_OWNERSHIP = 15.0          # pp; a buy below this is "before the crowd"
CROWD_FOLLOW_PP = 5.0         # ownership rise over the next 3 GWs that counts as the crowd following
FEATURES = ["pts_last1", "pts_last3", "xgi_last3", "xgi_minus_returns3", "bps_last3", "ict_last3", "threat_last3",
            "mins_last1", "mins_last3", "starts_last3", "new_starter", "price", "price_change_3gw",
            "own_pct_prev", "own_change_prev", "flow_prev_pct", "fdr_next3", "fdr_swing", "model_5gw", "model_rank_in_pos",
            "pos_DEF", "pos_MID", "pos_FWD"]


def main():
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    boot = get_json(session, "bootstrap-static/")
    elements = {e["id"]: e for e in boot["elements"]}
    total_players = boot["total_players"]
    last_gw = max(e["id"] for e in boot["events"] if e["finished"])
    fixtures = get_json(session, "fixtures/")
    fdr = defaultdict(list)
    for f in fixtures:
        if f.get("event"):
            fdr[(f["team_h"], f["event"])].append(f["team_h_difficulty"])
            fdr[(f["team_a"], f["event"])].append(f["team_a_difficulty"])

    print("Fetching player histories...")
    histories = fetch_all_histories(boot["elements"], session)
    H = {}
    for pid, h in histories.items():
        if not h:
            continue
        f = pd.DataFrame(h)
        for c in ("expected_goal_involvements", "ict_index", "threat", "bps", "selected", "transfers_balance", "value", "starts", "minutes", "total_points", "goals_scored", "assists"):
            f[c] = pd.to_numeric(f.get(c), errors="coerce").fillna(0)
        H[pid] = f.groupby("round").agg(pts=("total_points", "sum"), mins=("minutes", "sum"), starts=("starts", "sum"), xgi=("expected_goal_involvements", "sum"),
                                        returns=("goals_scored", "sum"), assists=("assists", "sum"), bps=("bps", "sum"), ict=("ict_index", "sum"), threat=("threat", "sum"),
                                        selected=("selected", "max"), flow=("transfers_balance", "sum"), value=("value", "max"))

    print("Loading elite transfers from cache...")
    elite_net = defaultdict(lambda: defaultdict(int))
    elite_buys = defaultdict(lambda: defaultdict(int))
    n_elite = 0
    for tier in ELITE_TIERS:
        for entry_id, _, _ in sample_tier(session, TIERS[tier], False):
            m = load_manager(session, entry_id, last_gw, False)
            n_elite += 1
            chip_gws = {c["event"] for c in m["history"].get("chips", []) if c["name"] in ("wildcard", "freehit")}
            for t in m["transfers"]:
                if t["event"] in chip_gws:
                    continue
                elite_net[t["element_in"]][t["event"]] += 1
                elite_buys[t["element_in"]][t["event"]] += 1
                elite_net[t["element_out"]][t["event"]] -= 1
    snaps = load_snapshots()
    for gw, s in snaps.items():
        s["rank_in_pos"] = s.groupby("position")["predicted_points_5gw"].rank(ascending=False)

    rows = []
    for pid, f in H.items():
        e = elements.get(pid)
        if e is None or e["element_type"] == 1:
            continue
        team = e["team"]
        pos = POSITION_MAP[e["element_type"]]
        for gw in range(3, last_gw + 1):
            prev = f[f.index < gw]
            if prev.empty or prev.index.max() < gw - 1:
                continue
            l3 = prev.tail(3); l1 = prev.tail(1)
            own_prev = 100 * prev.loc[gw - 1, "selected"] / total_players if (gw - 1) in prev.index else np.nan
            own_prev2 = 100 * prev.loc[gw - 2, "selected"] / total_players if (gw - 2) in prev.index else own_prev
            starts_recent = int(prev.loc[[g for g in (gw - 1, gw - 2) if g in prev.index], "starts"].sum())
            starts_earlier = int(prev.loc[[g for g in (gw - 5, gw - 4, gw - 3) if g in prev.index], "starts"].sum())
            nxt = [np.mean(fdr[(team, g)]) for g in range(gw, gw + 3) if fdr.get((team, g))]
            prv = [np.mean(fdr[(team, g)]) for g in range(gw - 3, gw) if fdr.get((team, g))]
            snap = snaps.get(gw)
            fut = f[(f.index >= gw) & (f.index <= min(gw + 4, last_gw))]
            own_later = 100 * f.loc[gw + 3, "selected"] / total_players if (gw + 3) in f.index else np.nan
            rows.append({
                "id": pid, "web_name": e["web_name"], "position": pos, "gw": gw,
                "pts_last1": float(l1["pts"].sum()), "pts_last3": float(l3["pts"].sum()),
                "xgi_last3": float(l3["xgi"].sum()), "xgi_minus_returns3": float(l3["xgi"].sum() - (l3["returns"].sum() + l3["assists"].sum())),
                "bps_last3": float(l3["bps"].sum()), "ict_last3": float(l3["ict"].sum()), "threat_last3": float(l3["threat"].sum()),
                "mins_last1": float(l1["mins"].sum()), "mins_last3": float(l3["mins"].sum()), "starts_last3": float(l3["starts"].sum()),
                "new_starter": int(starts_recent >= 2 and starts_earlier <= 1),
                "price": float(prev.iloc[-1]["value"]) / 10, "price_change_3gw": float(prev.iloc[-1]["value"] - prev.iloc[max(0, len(prev) - 4)]["value"]) / 10,
                "own_pct_prev": own_prev, "own_change_prev": own_prev - own_prev2,
                "flow_prev_pct": 100 * float(prev.iloc[-1]["flow"]) / total_players,
                "fdr_next3": float(np.mean(nxt)) if nxt else np.nan, "fdr_swing": (float(np.mean(prv)) - float(np.mean(nxt))) if (nxt and prv) else np.nan,
                "model_5gw": float(snap.loc[pid, "predicted_points_5gw"]) if snap is not None and pid in snap.index else np.nan,
                "model_rank_in_pos": float(snap.loc[pid, "rank_in_pos"]) if snap is not None and pid in snap.index else np.nan,
                "pos_DEF": int(pos == "DEF"), "pos_MID": int(pos == "MID"), "pos_FWD": int(pos == "FWD"),
                "elite_net": elite_net[pid].get(gw, 0), "elite_buys": elite_buys[pid].get(gw, 0),
                "crowd_follow_pp": (own_later - own_prev) if not np.isnan(own_later) else np.nan,
                "next5_pts": float(fut["pts"].sum()), "next5_weeks": int(len(fut)),
            })
    panel = pd.DataFrame(rows)
    print(f"Panel: {len(panel)} player-gameweeks, {n_elite} elite managers, GW3-{last_gw}")

    # ---- 1. lead time
    leads = []
    for pid, g in panel.groupby("id"):
        g = g.sort_values("gw")
        rise = g["own_pct_prev"].diff(3)
        if rise.max() >= CROWD_FOLLOW_PP:
            elite_week = int(g.loc[g["elite_net"].idxmax(), "gw"]) if g["elite_net"].max() >= ELITE_BUY_THRESHOLD else None
            crowd_week = int(g.loc[g["flow_prev_pct"].idxmax(), "gw"]) - 1  # flow_prev is the previous GW's inflow
            peak_week = int(g.loc[rise.idxmax(), "gw"])
            leads.append({"player": g["web_name"].iloc[0], "elite_week": elite_week, "crowd_inflow_week": crowd_week, "ownership_peak_rise_week": peak_week,
                          "lead_weeks": (crowd_week - elite_week) if elite_week else None, "rise_pp": round(float(rise.max()), 1)})
    lead_frame = pd.DataFrame(leads)
    with_lead = lead_frame.dropna(subset=["lead_weeks"])
    lead_summary = {"players_crowd_adopted": int(len(lead_frame)), "with_elite_move": int(len(with_lead)),
                    "lead_weeks_distribution": with_lead["lead_weeks"].value_counts().sort_index().to_dict() if len(with_lead) else {},
                    "elite_before_crowd_share": round(float((with_lead["lead_weeks"] > 0).mean()), 2) if len(with_lead) else None,
                    "same_week_share": round(float((with_lead["lead_weeks"] == 0).mean()), 2) if len(with_lead) else None}

    # ---- 2. early indicators among low-owned players
    low = panel[(panel["own_pct_prev"] < LOW_OWNERSHIP) & panel["crowd_follow_pp"].notna()].copy()
    low["elite_moved"] = low["elite_net"] >= ELITE_BUY_THRESHOLD
    low["crowd_followed"] = low["crowd_follow_pp"] >= CROWD_FOLLOW_PP
    groups = {"elite bought, crowd followed": low[low["elite_moved"] & low["crowd_followed"]],
              "elite bought, crowd did not": low[low["elite_moved"] & ~low["crowd_followed"]],
              "crowd followed without elite": low[~low["elite_moved"] & low["crowd_followed"]],
              "everyone else (low-owned)": low[~low["elite_moved"] & ~low["crowd_followed"]]}
    indicator_cols = ["pts_last1", "pts_last3", "xgi_last3", "xgi_minus_returns3", "bps_last3", "ict_last3", "mins_last3", "starts_last3", "new_starter",
                      "price", "price_change_3gw", "own_pct_prev", "own_change_prev", "flow_prev_pct", "fdr_next3", "fdr_swing", "model_5gw", "model_rank_in_pos", "next5_pts"]
    medians = pd.DataFrame({k: g[indicator_cols].median() for k, g in groups.items()}).T
    medians["n"] = [len(g) for g in groups.values()]
    base = groups["everyone else (low-owned)"]
    # Lift: share of the "elite bought, crowd followed" group that clears a threshold set at the baseline's 80th percentile.
    lift = {}
    target = groups["elite bought, crowd followed"]
    for c in indicator_cols:
        if c in ("next5_pts",):
            continue
        q = base[c].quantile(0.8)
        lift[c] = {"baseline_p80": round(float(q), 2), "share_target_above": round(float((target[c] > q).mean()), 2) if len(target) else None}
    lift_frame = pd.DataFrame(lift).T.sort_values("share_target_above", ascending=False)

    # ---- 3. model of the elite
    train = panel[(panel["gw"] <= 8)].dropna(subset=["own_pct_prev"])
    test = panel[(panel["gw"] >= 9)].dropna(subset=["own_pct_prev"])
    results = {}
    for label, y_train, y_test in (("elite_buy", (train["elite_net"] >= ELITE_BUY_THRESHOLD).astype(int), (test["elite_net"] >= ELITE_BUY_THRESHOLD).astype(int)),
                                   ("crowd_follow", (train["crowd_follow_pp"] >= CROWD_FOLLOW_PP).astype(int), (test["crowd_follow_pp"] >= CROWD_FOLLOW_PP).astype(int))):
        clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1)
        clf.fit(train[FEATURES], y_train)
        p = clf.predict_proba(test[FEATURES])[:, 1]
        t = test.assign(p=p, y=y_test.to_numpy())
        auc = roc_auc_score(t["y"], t["p"]) if t["y"].nunique() == 2 else None
        top10 = t.sort_values("p", ascending=False).groupby("gw").head(10)
        imp = pd.Series(clf.booster_.feature_importance(importance_type="gain"), index=FEATURES)
        imp = (100 * imp / imp.sum()).sort_values(ascending=False)
        # Does predicted elite interest rank the next five weeks' points? Among regulars with 5 weeks of outcome.
        reg = t[(t["mins_last3"] >= 180) & (t["next5_weeks"] >= 3)]
        rho_p = reg.groupby("gw").apply(lambda g: g["p"].rank().corr(g["next5_pts"].rank())).mean()
        rho_model = reg.groupby("gw").apply(lambda g: g["model_5gw"].rank().corr(g["next5_pts"].rank())).mean()
        reg = reg.assign(combo=reg["p"].rank(pct=True) + reg["model_5gw"].rank(pct=True))
        rho_combo = reg.groupby("gw").apply(lambda g: g["combo"].rank().corr(g["next5_pts"].rank())).mean()
        results[label] = {"auc_test": None if auc is None else round(float(auc), 3), "top10_precision": round(float(top10["y"].mean()), 2),
                          "top10_examples": top10.sort_values("gw")[["gw", "web_name", "p", "y", "next5_pts"]].round(2).head(20).to_dict("records"),
                          "feature_importance_pct": imp.round(1).head(12).to_dict(),
                          "rho_next5_predicted_interest": round(float(rho_p), 3), "rho_next5_points_model": round(float(rho_model), 3), "rho_next5_combined": round(float(rho_combo), 3)}

    # ---- print
    print("\n1. LEAD TIME -- players whose ownership rose 5+ pp within four weeks")
    print(f"  {lead_summary['players_crowd_adopted']} such players; {lead_summary['with_elite_move']} had an elite net buy of {ELITE_BUY_THRESHOLD}+ (of {n_elite}).")
    print(f"  Elite before the crowd's inflow week: {lead_summary['elite_before_crowd_share']}, same week: {lead_summary['same_week_share']}. Lead weeks: {lead_summary['lead_weeks_distribution']}")
    if len(with_lead):
        print(with_lead.sort_values("rise_pp", ascending=False).head(15).to_string(index=False))
    print(f"\n2. WEEK-BEFORE PROFILE among players owned by <{LOW_OWNERSHIP:.0f}% (medians)")
    print(medians.round(2).to_string())
    print("\n   LIFT: share of 'elite bought, crowd followed' above the low-owned baseline's 80th percentile (0.20 = no signal)")
    print(lift_frame.to_string())
    for label, r in results.items():
        print(f"\n3. MODEL OF '{label}' -- trained GW3-8, tested GW9-{last_gw}")
        print(f"  AUC {r['auc_test']}, top-10-per-week precision {r['top10_precision']}")
        print(f"  feature importance (%): {r['feature_importance_pct']}")
        print(f"  next-5 points ranked by predicted interest {r['rho_next5_predicted_interest']} vs points model {r['rho_next5_points_model']} vs combined {r['rho_next5_combined']}")
        print("  top-10 predicted per week (examples): " + ", ".join(f"GW{x['gw']} {x['web_name']} p={x['p']:.2f} y={x['y']} next5={x['next5_pts']:.0f}" for x in r["top10_examples"][:12]))
    with open(OUTPUT_FILE, "w") as f:
        json.dump({"lead_time": lead_summary, "profiles": medians.round(3).to_dict(), "lift": lift, "models": results, "n_elite": n_elite,
                   "thresholds": {"elite_buy": ELITE_BUY_THRESHOLD, "low_ownership": LOW_OWNERSHIP, "crowd_follow_pp": CROWD_FOLLOW_PP}}, f, indent=2, default=str)
    print(f"\nSaved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
