"""Two upgrades to the elite-interest model, tested before adopting. Nathan, 2026-12-01:
  1. "people dont go for McBurnie because hes at a lower ranked club and those players are more
     flash in the pan. same with Barry" -> club strength features, and a history test of whether hot
     streaks at weaker clubs really fade faster.
  2. "We can see GW transfer in actually before a deadline. will that help?" -> FPL publishes each
     player's net transfers for the coming gameweek live (bootstrap transfers_in_event /
     transfers_out_event); only WHO made them is hidden. The elite move as the first wave of the same
     week's inflow, so this week's flow should predict their buys. Historically the full week's
     count is in each round's transfers_balance; live, the refresh sees the count so far (most
     elite moves are in 12-24h before the deadline), so the full-week number is an upper bound.

Part A, this season, elite labels (150 managers, net buys >= 5): train GW3-9, test GW10-13 (GW13's
moves became visible at its deadline). Arms: base features, + club strength, + this-week flow, + both.
Scored on AUC, top-10-per-week precision, and whether each predicted the actual top buys.
Part B, 2024-25 + 2025-26: hot regulars (15+ pts in their last three) at bottom/middle/top-third
clubs by points-per-game so far: next-five points per week versus same-position regulars.
"""
import json
from collections import defaultdict

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import average_precision_score, roc_auc_score

from elite_interest import ELITE_BUY_THRESHOLD, ELITE_TIERS, FEATURES, build_panel
from elite_study import TIERS, load_manager, load_snapshots, sample_tier
from fpl_ml_model import ensure_utf8_stdout, fetch_all_histories, get_json, load_prior_season_archive

OUTPUT_FILE = "fpl_ml_elite_upgrade.json"
CLUB = ["team_ppg", "team_gf_pg", "team_ga_pg", "team_ppg_rank"]
FLOW_NOW = ["flow_now_pct", "flow_now_rel_own"]


def club_table(fixtures, teams_ids):
    """Per (team, gw): points per game, goals for/against per game from fixtures finished before gw."""
    fx = [f for f in fixtures if f.get("finished") and f.get("event")]
    out = {}
    for gw in range(1, 40):
        stats = {t: [0, 0, 0, 0] for t in teams_ids}  # pts, gf, ga, games
        for f in fx:
            if f["event"] >= gw:
                continue
            h, a, hs, as_ = f["team_h"], f["team_a"], f["team_h_score"], f["team_a_score"]
            if hs is None:
                continue
            for t, gf, ga in ((h, hs, as_), (a, as_, hs)):
                st = stats[t]; st[1] += gf; st[2] += ga; st[3] += 1
                st[0] += 3 if gf > ga else 1 if gf == ga else 0
        ppg = {t: (v[0] / v[3] if v[3] else 1.4) for t, v in stats.items()}
        ranks = pd.Series(ppg).rank(ascending=False)
        for t, v in stats.items():
            out[(t, gw)] = {"team_ppg": ppg[t], "team_gf_pg": v[1] / v[3] if v[3] else 1.4, "team_ga_pg": v[2] / v[3] if v[3] else 1.4, "team_ppg_rank": float(ranks[t])}
    return out


def part_a():
    s = requests.Session(); s.headers.update({"User-Agent": "Mozilla/5.0"})
    boot = get_json(s, "bootstrap-static/")
    teams = {t["id"]: t["name"] for t in boot["teams"]}
    for e in boot["elements"]:
        e["team_name"] = teams[e["team"]]
    elements = {e["id"]: e for e in boot["elements"]}
    last_gw = max(e["id"] for e in boot["events"] if e["finished"])
    current = next(e["id"] for e in boot["events"] if e["is_current"])
    label_gw = current  # its deadline has passed, so its elite transfers are visible
    net = defaultdict(lambda: defaultdict(int))
    for tier in ELITE_TIERS:
        for entry_id, _, _ in sample_tier(s, TIERS[tier], False):
            m = load_manager(s, entry_id, last_gw, False)
            chip_gws = {c["event"] for c in m["history"].get("chips", []) if c["name"] in ("wildcard", "freehit")}
            for t in m["transfers"]:
                if t["event"] not in chip_gws:
                    net[t["element_in"]][t["event"]] += 1
                    net[t["element_out"]][t["event"]] -= 1
    fixtures = get_json(s, "fixtures/")
    histories = fetch_all_histories(boot["elements"], s)
    snaps = load_snapshots()
    for gw, f in snaps.items():
        f["rank_in_pos"] = f.groupby("position")["predicted_points_5gw"].rank(ascending=False)
    panel = build_panel(boot, histories, fixtures, net, snaps, list(range(3, label_gw + 1)), boot["total_players"], last_gw)
    panel["elite_net"] = [net[i].get(g, 0) for i, g in zip(panel["id"], panel["gw"])]
    panel = panel.dropna(subset=["own_pct_prev"]).copy()
    panel["y"] = (panel["elite_net"] >= ELITE_BUY_THRESHOLD).astype(int)
    # club strength as of the gameweek
    ct = club_table(fixtures, list(teams))
    for c in CLUB:
        panel[c] = [ct[(elements[i]["team"], g)][c] for i, g in zip(panel["id"], panel["gw"])]
    # this week's net transfers: the round's own transfers_balance; for the live round, bootstrap's counts
    managers = defaultdict(float)
    flow = {}
    for pid, h in histories.items():
        for m in h:
            managers[m["round"]] += float(m.get("selected") or 0) / 15.0
            flow[(pid, m["round"])] = flow.get((pid, m["round"]), 0) + float(m.get("transfers_balance") or 0)
    for e in boot["elements"]:
        flow[(e["id"], current)] = float(e["transfers_in_event"] - e["transfers_out_event"])
    n_cur = boot["total_players"]
    panel["flow_now_pct"] = [100 * flow.get((i, g), 0) / (managers.get(g) or n_cur) for i, g in zip(panel["id"], panel["gw"])]
    panel["flow_now_rel_own"] = panel["flow_now_pct"] / panel["own_pct_prev"].clip(lower=0.5)
    arms = {"base": FEATURES, "+club": FEATURES + CLUB, "+this-week flow": FEATURES + FLOW_NOW, "+both": FEATURES + CLUB + FLOW_NOW}
    train, test = panel[panel["gw"] <= 9], panel[panel["gw"] >= 10]
    out = {}
    for name, feats in arms.items():
        clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1)
        clf.fit(train[feats], train["y"])
        t = test.assign(p=clf.predict_proba(test[feats])[:, 1])
        top = t.sort_values("p", ascending=False).groupby("gw").head(10)
        per_week = {int(g): {"hits_top10": int(d.nlargest(10, "p")["y"].sum()), "actual_buys": int(d["y"].sum()),
                             "top_actual": d.nlargest(3, "elite_net")[["web_name", "elite_net"]].values.tolist(),
                             "their_model_rank": [int(r) for r in d["p"].rank(ascending=False)[d.nlargest(3, "elite_net").index]]} for g, d in t.groupby("gw")}
        imp = pd.Series(clf.booster_.feature_importance(importance_type="gain"), index=feats)
        out[name] = {"auc": round(float(roc_auc_score(t["y"], t["p"])), 3), "avg_precision": round(float(average_precision_score(t["y"], t["p"])), 3),
                     "top10_precision": round(float(top["y"].mean()), 3), "per_week": per_week,
                     "top_features": (100 * imp / imp.sum()).round(1).sort_values(ascending=False).head(8).to_dict()}
        print(f"  {name:<16} AUC {out[name]['auc']}  avg precision {out[name]['avg_precision']}  top-10 precision {out[name]['top10_precision']}  | "
              + "  ".join(f"GW{g}: {v['hits_top10']}/10 (top buys ranked {v['their_model_rank']})" for g, v in per_week.items()))
    jac = test[(test["web_name"] == "Jacquet") & (test["gw"] == label_gw)]
    if len(jac):
        r = jac.iloc[0]
        out["jacquet_gw13"] = {c: round(float(r[c]), 3) for c in ["own_pct_prev", "flow_prev_pct", "flow_now_pct", "flow_now_rel_own", "pts_last3", "xgi_last3", "bps_last3", "mins_last3", "price", "team_ppg_rank", "fdr_next3", "fdr_swing", "model_rank_in_pos", "elite_net"]}
        print(f"  Jacquet GW{label_gw}: {out['jacquet_gw13']}")
    return out


def part_b():
    res = {}
    for season in ("2024-25", "2025-26"):
        gw, _, team_names, _, _, _ = load_prior_season_archive(season)
        gw = gw.copy()
        for c in ("total_points", "minutes", "team_h_score", "team_a_score"):
            gw[c] = pd.to_numeric(gw[c], errors="coerce")
        gw = gw[gw["position"].isin(["DEF", "MID", "FWD"])]
        # team points per game before each GW, from the rows' own scores
        team_games = gw.drop_duplicates(["team", "fixture"])[["team", "GW", "was_home", "team_h_score", "team_a_score"]].copy()
        team_games["gf"] = np.where(team_games["was_home"], team_games["team_h_score"], team_games["team_a_score"])
        team_games["ga"] = np.where(team_games["was_home"], team_games["team_a_score"], team_games["team_h_score"])
        team_games["pts"] = np.select([team_games["gf"] > team_games["ga"], team_games["gf"] == team_games["ga"]], [3, 1], 0)
        per = gw.groupby(["element", "GW"]).agg(team=("team", "first"), position=("position", "first"), pts=("total_points", "sum"), mins=("minutes", "sum")).reset_index()
        rows = []
        for el, f in per.groupby("element"):
            f = f.set_index("GW").sort_index()
            for g in range(6, 34):
                prev = f[f.index < g]
                if len(prev) < 3 or prev.index[-1] != g - 1:
                    continue
                a = prev.tail(3); fut = f[(f.index >= g) & (f.index <= g + 4)]
                if len(fut) < 3 or a["mins"].sum() < 180:
                    continue
                rows.append({"element": el, "gw": g, "team": f["team"].iloc[-1], "position": f["position"].iloc[0], "pts3": a["pts"].sum(), "ppw_next": fut["pts"].sum() / len(fut)})
        df = pd.DataFrame(rows)
        tppg = {}
        for g in range(6, 34):
            tg = team_games[team_games["GW"] < g].groupby("team")["pts"].mean()
            for t, v in tg.items():
                tppg[(t, g)] = v
        df["team_ppg"] = [tppg.get((t, g), np.nan) for t, g in zip(df["team"], df["gw"])]
        df["club_third"] = df.groupby("gw")["team_ppg"].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=["bottom", "middle", "top"]))
        df["base"] = df.groupby(["gw", "position"])["ppw_next"].transform("mean")
        hot = df[df["pts3"] >= 15]
        res[season] = {str(k): {"n": int(len(g)), "ppw": round(float(g["ppw_next"].mean()), 2), "lift": round(float((g["ppw_next"] - g["base"]).mean()), 2),
                                "se": round(float((g["ppw_next"] - g["base"]).std() / np.sqrt(len(g))), 2)} for k, g in hot.groupby("club_third", observed=True)}
        print(f"  {season} hot regulars (15+ in last 3) by club: " + "  ".join(f"{k}: n={v['n']} {v['ppw']} pts/wk, lift {v['lift']:+.2f} ±{v['se']}" for k, v in res[season].items()))
    return res


def main():
    print("Part A: elite-buy model with club strength and this week's transfers (train GW3-9, test GW10-13)")
    a = part_a()
    print("\nPart B: do hot streaks at weaker clubs fade faster? (two seasons)")
    b = part_b()
    with open(OUTPUT_FILE, "w") as f:
        json.dump({"part_a": a, "part_b": b}, f, indent=2, default=str)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
