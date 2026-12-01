"""What do players who are ABOUT TO BECOME GOOD look like at the moment the elite bring them in?

Nathan, 2026-12-01: "there is still merit in checking out what stats the players about to become
good are showing at the point the elites bring them in".

Outcome-first, unlike elite_leading_indicators.py (which split by whether the crowd followed). Uses
the same player x gameweek panel (every feature from earlier gameweeks only) plus trend features,
and the realised points over the next five gameweeks (needs 3+ to have been played).

Groups, among outfield regulars-to-be at decision week g (GW3..last-2):
  HIT    -- elite net buy >= 5 at g, and next-5 points per week >= 5 (a breakout the elite caught)
  MISS   -- elite net buy >= 5 at g, next-5 per week < 3.5 (an elite buy that flopped)
  UNSEEN -- next-5 per week >= 5, owned < 15%, and NOT bought by the elite (breakouts they missed)
  BASE   -- every other outfield player who averaged 60+ minutes over the last three
For each feature: group medians, HIT vs MISS effect size (difference in medians over BASE IQR),
and a single-feature AUC for HIT vs MISS. Then a shallow tree on HIT vs MISS for readable rules.
Output fpl_ml_breakout_profile.json.
"""
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier, export_text

from elite_interest import ELITE_BUY_THRESHOLD, ELITE_TIERS, build_panel
from elite_study import TIERS, load_manager, load_snapshots, sample_tier
from fpl_ml_model import ensure_utf8_stdout, fetch_all_histories, get_json

OUTPUT_FILE = "fpl_ml_breakout_profile.json"
HIT_PPW, MISS_PPW = 5.0, 3.5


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

    # Trend features: last 3 vs the 3 before, from the raw histories.
    hist = {}
    for pid, h in histories.items():
        f = pd.DataFrame(h)
        if f.empty:
            continue
        for c in ("expected_goal_involvements", "threat", "creativity", "bps", "minutes", "total_points", "expected_goals", "expected_assists"):
            f[c] = pd.to_numeric(f.get(c), errors="coerce").fillna(0)
        hist[pid] = f.groupby("round").agg(xgi=("expected_goal_involvements", "sum"), threat=("threat", "sum"), creat=("creativity", "sum"),
                                           bps=("bps", "sum"), mins=("minutes", "sum"), pts=("total_points", "sum"), xg=("expected_goals", "sum"), xa=("expected_assists", "sum"))

    def trend(row):
        f = hist.get(row["id"])
        if f is None:
            return pd.Series({"xgi_trend": np.nan, "threat_trend": np.nan, "mins_trend": np.nan, "xgi_per90_last3": np.nan, "xg_share_last3": np.nan, "creat_last3": np.nan})
        prev = f[f.index < row["gw"]]
        a, b = prev.tail(3), prev.iloc[-6:-3] if len(prev) >= 6 else prev.iloc[:-3]
        mins = a["mins"].sum()
        xgi = a["xgi"].sum()
        return pd.Series({
            "xgi_trend": xgi - (b["xgi"].sum() if len(b) else 0),
            "threat_trend": a["threat"].sum() - (b["threat"].sum() if len(b) else 0),
            "mins_trend": mins - (b["mins"].sum() if len(b) else 0),
            "xgi_per90_last3": 90 * xgi / mins if mins else 0.0,
            "xg_share_last3": a["xg"].sum() / xgi if xgi else np.nan,
            "creat_last3": a["creat"].sum(),
        })

    panel = panel[(panel["gw"] <= last_gw - 2) & panel["own_pct_prev"].notna()].copy()
    panel = pd.concat([panel, panel.apply(trend, axis=1)], axis=1)
    panel["ppw_next"] = panel["next5_pts"] / panel["next5_weeks"].clip(lower=1)
    bought = panel["elite_net"] >= ELITE_BUY_THRESHOLD
    groups = {
        "HIT (elite bought, then 5+/wk)": panel[bought & (panel["ppw_next"] >= HIT_PPW)],
        "MISS (elite bought, then <3.5/wk)": panel[bought & (panel["ppw_next"] < MISS_PPW)],
        "UNSEEN (broke out, elite didn't buy)": panel[~bought & (panel["ppw_next"] >= HIT_PPW) & (panel["own_pct_prev"] < 15) & (panel["mins_last3"] >= 180)],
        "BASE (other regulars)": panel[~bought & (panel["mins_last3"] >= 180) & (panel["ppw_next"] < HIT_PPW)],
    }
    feats = ["pts_last1", "pts_last3", "xgi_last3", "xgi_per90_last3", "xgi_trend", "xgi_minus_returns3", "xg_share_last3", "threat_last3", "threat_trend",
             "creat_last3", "bps_last3", "ict_last3", "mins_last3", "mins_trend", "starts_last3", "new_starter", "price", "price_change_3gw",
             "own_pct_prev", "own_change_prev", "flow_prev_pct", "fdr_next3", "fdr_swing", "model_5gw", "model_rank_in_pos"]
    med = pd.DataFrame({k: g[feats].median() for k, g in groups.items()}).T
    med["n"] = [len(g) for g in groups.values()]
    hit, miss, base = groups["HIT (elite bought, then 5+/wk)"], groups["MISS (elite bought, then <3.5/wk)"], groups["BASE (other regulars)"]
    sep = []
    for f in feats:
        h, m = hit[f].dropna(), miss[f].dropna()
        if len(h) < 5 or len(m) < 5:
            continue
        iqr = (base[f].quantile(.75) - base[f].quantile(.25)) or 1.0
        y = np.r_[np.ones(len(h)), np.zeros(len(m))]
        auc = roc_auc_score(y, np.r_[h.values, m.values])
        sep.append({"feature": f, "hit_median": round(float(h.median()), 2), "miss_median": round(float(m.median()), 2),
                    "effect_iqr": round(float((h.median() - m.median()) / iqr), 2), "auc_hit_vs_miss": round(float(auc), 3)})
    sep = pd.DataFrame(sep)
    sep["strength"] = (sep["auc_hit_vs_miss"] - 0.5).abs()
    sep = sep.sort_values("strength", ascending=False).drop(columns="strength")

    hm = pd.concat([hit.assign(y=1), miss.assign(y=0)])
    tree_feats = [f for f in feats if hm[f].notna().mean() > 0.9]
    X = hm[tree_feats].fillna(hm[tree_feats].median())
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=8, random_state=0).fit(X, hm["y"])
    rules = export_text(tree, feature_names=tree_feats, decimals=2)

    # How well does each single rule-of-thumb pick hits among ALL elite buys (precision) and how many hits it keeps (recall)?
    eb = panel[bought].copy(); eb["hit"] = eb["ppw_next"] >= HIT_PPW
    checks = {
        "xGI/90 last 3 >= 0.45": eb["xgi_per90_last3"] >= 0.45,
        "xGI trend > 0 (rising chances)": eb["xgi_trend"] > 0,
        "xGI exceeds returns (not over-performing)": eb["xgi_minus_returns3"] > 0,
        "price <= 6.5": eb["price"] <= 6.5,
        "owned < 15% when bought": eb["own_pct_prev"] < 15,
        "model top-10 in position": eb["model_rank_in_pos"] <= 10,
        "fixture swing easier (>0)": eb["fdr_swing"] > 0,
        "270 mins last 3 (ever-present)": eb["mins_last3"] >= 260,
    }
    base_rate = float(eb["hit"].mean())
    rule_table = [{"rule": k, "elite_buys_passing": int(v.sum()), "hit_rate": round(float(eb.loc[v, "hit"].mean()), 2) if v.sum() else None,
                   "hit_rate_failing": round(float(eb.loc[~v, "hit"].mean()), 2) if (~v).sum() else None} for k, v in checks.items()]

    pd.set_option("display.width", 250)
    print(f"\nGROUP MEDIANS at the moment of the decision (GW3-{last_gw - 2}, outcome over the following weeks)")
    print(med.round(2).T.to_string())
    print("\nWHAT SEPARATES ELITE HITS FROM ELITE MISSES (AUC 0.5 = nothing; effect in units of a typical regular's spread)")
    print(sep.head(14).to_string(index=False))
    print(f"\nRULES OF THUMB among all {len(eb)} elite buys (base hit rate {base_rate:.0%})")
    print(pd.DataFrame(rule_table).to_string(index=False))
    print("\nSHALLOW TREE, HIT vs MISS (readable rules)")
    print(rules)
    with open(OUTPUT_FILE, "w") as f:
        json.dump({"groups": {k: int(len(g)) for k, g in groups.items()}, "medians": med.round(3).to_dict(), "separation": sep.to_dict("records"),
                   "rules_of_thumb": rule_table, "base_hit_rate": base_rate, "tree": rules}, f, indent=2, default=str)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
