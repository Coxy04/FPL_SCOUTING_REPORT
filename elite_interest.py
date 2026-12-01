"""Elite interest: for every player, the chance that the top-tier managers buy him this week, and a
"first wave" screen of the players who look like the ones they get right.

Why: elite_leading_indicators.py (2026-12-01) showed the elite are the first wave of the crowd, not
weeks ahead of it, and that the players they get right share a week-before profile -- strong
underlying involvement (xGI, BPS, ICT) with ownership just starting to move. A LightGBM trained on
that profile predicted elite net buys and, more usefully, ranked the next five weeks' points at
0.35 against 0.24 for the production points model. This script makes that a weekly signal.

What it does each run:
  1. Refreshes the elite sample's season (150 managers cached by elite_study.py at ranks 1-50,
     ~10k, ~100k): new gameweek picks, transfers and history. ~450 cheap requests. --resample
     re-draws the managers from the current standings (survivorship: the sample is whoever is at
     those ranks today, so last month's labels come from managers who did well since).
  2. Builds the player x gameweek panel (features only from earlier gameweeks) for GW3..next,
     labels elite net buys >= 5 for finished gameweeks, trains on every labelled week, holds out
     the last three for an honest score, then predicts the NEXT gameweek.
  3. Writes fpl_ml_elite_interest.csv and .json, attaches `elite_interest` to the predictions file
     and the GW snapshot so the dashboard, the team tool and the live scorecard see it.
  4. First-wave screen: low-owned players (under 15%) with xGI >= 1.0 and BPS >= 60 over the last
     three, 180+ minutes, and a positive transfer flow last week -- the profile of the elite buys
     the crowd then followed.

Decision rule (unchanged): this is evidence shown next to the model, not a recommendation input,
until the live scorecard has four scored weeks and a clear win.
"""
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

from elite_study import CACHE, MY_TEAM_ID, TIERS, cached_json, load_manager, load_snapshots, sample_tier
from fpl_ml_model import PREDICTION_HISTORY_DIR, POSITION_MAP, ensure_utf8_stdout, fetch_all_histories, get_json

OUTPUT_CSV = "fpl_ml_elite_interest.csv"
OUTPUT_JSON = "fpl_ml_elite_interest.json"
ELITE_TIERS = ("top50", "rank~10k", "rank~100k")
ELITE_BUY_THRESHOLD = 5
HOLDOUT_WEEKS = 3
FEATURES = ["pts_last1", "pts_last3", "xgi_last3", "xgi_minus_returns3", "bps_last3", "ict_last3", "threat_last3",
            "mins_last1", "mins_last3", "starts_last3", "new_starter", "price", "price_change_3gw",
            "own_pct_prev", "own_change_prev", "flow_prev_pct", "fdr_next3", "fdr_swing", "model_5gw", "model_rank_in_pos",
            "pos_DEF", "pos_MID", "pos_FWD", "flow_now_pct", "flow_now_rel_own"]
FEATURES_NO_LIVE = [f for f in FEATURES if not f.startswith("flow_now")]
# flow_now_*: net transfers in the window BEFORE this gameweek's deadline -- the window the elite move
# in. FPL publishes the running count live (bootstrap transfers_in_event - transfers_out_event); only
# who made them is hidden. elite_model_upgrade.py, train GW3-9 / test GW10-12: top-10 precision
# 0.30 -> 0.53, average precision 0.40 -> 0.49+. Trained on full-week counts, so a refresh made late
# in the window (Friday morning, not Wednesday) sees most of the signal.
FIRST_WAVE = {"own_pct_max": 15.0, "xgi_last3_min": 1.0, "bps_last3_min": 60, "mins_last3_min": 180}


def refresh_sample(session, last_gw, resample):
    managers = {}
    for tier in ELITE_TIERS:
        page = TIERS[tier]
        if resample:
            (CACHE / f"standings_p{page}.json").unlink(missing_ok=True)
        for entry_id, _, _ in sample_tier(session, page, resample):
            cached_json(session, f"entry_{entry_id}_history", f"entry/{entry_id}/history/", refresh=True)
            cached_json(session, f"entry_{entry_id}_transfers", f"entry/{entry_id}/transfers/", refresh=True)
            managers[entry_id] = load_manager(session, entry_id, last_gw, False)
    return managers


def build_panel(boot, histories, fixtures, elite_net, snaps, gws, total_players, last_gw, live_flow=None):
    elements = {e["id"]: e for e in boot["elements"]}
    fdr = defaultdict(list)
    for f in fixtures:
        if f.get("event"):
            fdr[(f["team_h"], f["event"])].append(f["team_h_difficulty"])
            fdr[(f["team_a"], f["event"])].append(f["team_a_difficulty"])
    H = {}
    for pid, h in histories.items():
        if not h:
            continue
        f = pd.DataFrame(h)
        # A gameweek in progress already has a (partial, mostly zero) row for every player; only
        # finished gameweeks are evidence. Without this a run made during a live gameweek fed
        # half-played rows into "last 3" features for the following week's prediction.
        f = f[pd.to_numeric(f["round"], errors="coerce") <= last_gw]
        if f.empty:
            continue
        for c in ("expected_goal_involvements", "ict_index", "threat", "bps", "selected", "transfers_balance", "value", "starts", "minutes", "total_points", "goals_scored", "assists"):
            f[c] = pd.to_numeric(f.get(c), errors="coerce").fillna(0)
        H[pid] = f.groupby("round").agg(pts=("total_points", "sum"), mins=("minutes", "sum"), starts=("starts", "sum"), xgi=("expected_goal_involvements", "sum"),
                                        returns=("goals_scored", "sum"), assists=("assists", "sum"), bps=("bps", "sum"), ict=("ict_index", "sum"), threat=("threat", "sum"),
                                        selected=("selected", "max"), flow=("transfers_balance", "sum"), value=("value", "max"))
    rows = []
    managers = defaultdict(float)
    for f in H.values():
        for rnd, sel in f["selected"].items():
            managers[rnd] += sel / 15.0
    live_flow = live_flow or {}
    for pid, f in H.items():
        e = elements.get(pid)
        if e is None or e["element_type"] == 1:
            continue
        team, pos = e["team"], POSITION_MAP[e["element_type"]]
        for gw in gws:
            prev = f[f.index < gw]
            # Labelled rows need a fixture in the previous gameweek; the upcoming row only needs the
            # player to have featured in the last finished one (gw may be last_gw + 2 mid-gameweek).
            required_last = gw - 1 if gw <= last_gw else last_gw
            if prev.empty or prev.index.max() < required_last:
                continue
            l3, l1 = prev.tail(3), prev.tail(1)
            own_prev = 100 * prev.loc[gw - 1, "selected"] / total_players
            own_prev2 = 100 * prev.loc[gw - 2, "selected"] / total_players if (gw - 2) in prev.index else own_prev
            starts_recent = int(prev.loc[[g for g in (gw - 1, gw - 2) if g in prev.index], "starts"].sum())
            starts_earlier = int(prev.loc[[g for g in (gw - 5, gw - 4, gw - 3) if g in prev.index], "starts"].sum())
            nxt = [np.mean(fdr[(team, g)]) for g in range(gw, gw + 3) if fdr.get((team, g))]
            prv = [np.mean(fdr[(team, g)]) for g in range(gw - 3, gw) if fdr.get((team, g))]
            snap = snaps.get(gw)
            fut = f[(f.index >= gw) & (f.index <= min(gw + 4, last_gw))]
            rows.append({
                "id": pid, "web_name": e["web_name"], "team_name": e["team_name"] if "team_name" in e else None, "position": pos, "gw": gw,
                "pts_last1": float(l1["pts"].sum()), "pts_last3": float(l3["pts"].sum()),
                "xgi_last3": float(l3["xgi"].sum()), "xgi_minus_returns3": float(l3["xgi"].sum() - (l3["returns"].sum() + l3["assists"].sum())),
                "bps_last3": float(l3["bps"].sum()), "ict_last3": float(l3["ict"].sum()), "threat_last3": float(l3["threat"].sum()),
                "mins_last1": float(l1["mins"].sum()), "mins_last3": float(l3["mins"].sum()), "starts_last3": float(l3["starts"].sum()),
                "new_starter": int(starts_recent >= 2 and starts_earlier <= 1),
                "price": float(prev.iloc[-1]["value"]) / 10, "price_change_3gw": float(prev.iloc[-1]["value"] - prev.iloc[max(0, len(prev) - 4)]["value"]) / 10,
                "own_pct_prev": own_prev, "own_change_prev": own_prev - own_prev2, "flow_prev_pct": 100 * float(prev.iloc[-1]["flow"]) / total_players,
                "flow_now_pct": (100 * float(f.loc[gw, "flow"]) / (managers.get(gw) or total_players)) if (gw <= last_gw and gw in f.index)
                                else (100 * float(live_flow.get(pid, 0)) / total_players),
                "fdr_next3": float(np.mean(nxt)) if nxt else np.nan, "fdr_swing": (float(np.mean(prv)) - float(np.mean(nxt))) if (nxt and prv) else np.nan,
                "model_5gw": float(snap.loc[pid, "predicted_points_5gw"]) if snap is not None and pid in snap.index else np.nan,
                "model_rank_in_pos": float(snap.loc[pid, "rank_in_pos"]) if snap is not None and pid in snap.index else np.nan,
                "pos_DEF": int(pos == "DEF"), "pos_MID": int(pos == "MID"), "pos_FWD": int(pos == "FWD"),
                "elite_net": elite_net[pid].get(gw, 0) if gw <= last_gw else np.nan,
                "next5_pts": float(fut["pts"].sum()) if gw <= last_gw else np.nan, "next5_weeks": int(len(fut)),
            })
    panel = pd.DataFrame(rows)
    if len(panel):
        panel["flow_now_rel_own"] = panel["flow_now_pct"] / panel["own_pct_prev"].clip(lower=0.5)
    return panel


def attach(gw, frame):
    cols = frame[["id", "elite_interest"]].drop_duplicates("id")
    for path, compression in ((Path("fpl_ml_predictions.csv"), None), (PREDICTION_HISTORY_DIR / f"gw{gw:02d}.csv.gz", "gzip")):
        if not path.exists():
            continue
        f = pd.read_csv(path)
        f = f.drop(columns=[c for c in ("elite_interest",) if c in f.columns])
        merged = f.merge(cols, on="id", how="left")
        merged.loc[merged["event"] != gw, "elite_interest"] = np.nan
        merged.to_csv(path, index=False, compression=compression)
        print(f"  attached elite_interest to {path}")


def main():
    resample = "--resample" in sys.argv
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    boot = get_json(session, "bootstrap-static/")
    elements = {e["id"]: e for e in boot["elements"]}
    teams = {t["id"]: t["name"] for t in boot["teams"]}
    for e in boot["elements"]:
        e["team_name"] = teams[e["team"]]
    total_players = boot["total_players"]
    last_gw = max(e["id"] for e in boot["events"] if e["finished"])
    next_gw = next(e["id"] for e in boot["events"] if e["is_next"])
    # Target the gameweek the predictions file targets (fpl_ml_model.py's deadline-locked event) so
    # the attached column lands on the right rows; fall back to FPL's is_next.
    if Path("fpl_ml_predictions.csv").exists():
        preds = pd.read_csv("fpl_ml_predictions.csv", usecols=["weeks_ahead", "event"])
        target = int(preds.loc[preds["weeks_ahead"] == 1, "event"].iloc[0])
        if target > last_gw:
            next_gw = target
    fixtures = get_json(session, "fixtures/")

    print(f"Refreshing the elite sample through GW{last_gw}{' (resampling the standings)' if resample else ''}...")
    managers = refresh_sample(session, last_gw, resample)
    elite_net = defaultdict(lambda: defaultdict(int))
    for m in managers.values():
        chip_gws = {c["event"] for c in m["history"].get("chips", []) if c["name"] in ("wildcard", "freehit")}
        for t in m["transfers"]:
            if t["event"] in chip_gws:
                continue
            elite_net[t["element_in"]][t["event"]] += 1
            elite_net[t["element_out"]][t["event"]] -= 1
    print(f"  {len(managers)} managers, {sum(len(m['transfers']) for m in managers.values())} transfers")

    print("Fetching player histories...")
    histories = fetch_all_histories(boot["elements"], session)
    snaps = load_snapshots()
    for gw, s in snaps.items():
        s["rank_in_pos"] = s.groupby("position")["predicted_points_5gw"].rank(ascending=False)
    gws = list(range(3, last_gw + 1)) + ([next_gw] if next_gw > last_gw else [])
    nxt_event = next((e for e in boot["events"] if e["is_next"]), None)
    live_flow = {e["id"]: e["transfers_in_event"] - e["transfers_out_event"] for e in boot["elements"]} if nxt_event and nxt_event["id"] == next_gw else {}
    print(f"  this week's transfers so far: {'live counts for GW' + str(next_gw) if live_flow else 'not available (window not open)'}")
    panel = build_panel(boot, histories, fixtures, elite_net, snaps, gws, total_players, last_gw, live_flow)
    labelled = panel[panel["gw"] <= last_gw].dropna(subset=["own_pct_prev"]).copy()
    labelled["y"] = (labelled["elite_net"] >= ELITE_BUY_THRESHOLD).astype(int)
    upcoming = panel[panel["gw"] == next_gw].copy()
    print(f"  panel {len(panel)} rows; {len(labelled)} labelled (GW3-{last_gw}), {len(upcoming)} for GW{next_gw}")

    # With the live window open, use this week's transfers; otherwise (predicting a gameweek whose
    # window has closed) fall back to the model without them, or every player reads as zero inflow.
    feats = FEATURES if live_flow else FEATURES_NO_LIVE
    print(f"  model: {'with' if live_flow else 'without'} this week's transfers")
    params = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1)
    # Honest holdout: last HOLDOUT_WEEKS labelled gameweeks.
    cut = last_gw - HOLDOUT_WEEKS
    tr, te = labelled[labelled["gw"] <= cut], labelled[labelled["gw"] > cut]
    holdout = {}
    if len(te) and te["y"].nunique() == 2:
        clf = lgb.LGBMClassifier(**params).fit(tr[feats], tr["y"])
        te = te.assign(p=clf.predict_proba(te[feats])[:, 1])
        top10 = te.sort_values("p", ascending=False).groupby("gw").head(10)
        reg = te[(te["mins_last3"] >= 180) & (te["next5_weeks"] >= 3)]
        rho = lambda col: float(reg.groupby("gw").apply(lambda g: g[col].rank().corr(g["next5_pts"].rank()), include_groups=False).mean())
        holdout = {"weeks": f"GW{cut + 1}-{last_gw}", "auc": round(float(roc_auc_score(te["y"], te["p"])), 3), "top10_precision": round(float(top10["y"].mean()), 2),
                   "rho_next5_interest": round(rho("p"), 3), "rho_next5_points_model": round(rho("model_5gw"), 3)}
        print(f"  holdout {holdout}")
    clf = lgb.LGBMClassifier(**params).fit(labelled[feats], labelled["y"])
    imp = pd.Series(clf.booster_.feature_importance(importance_type="gain"), index=feats)
    imp = (100 * imp / imp.sum()).round(1).sort_values(ascending=False)
    upcoming["elite_interest"] = clf.predict_proba(upcoming[feats])[:, 1] if len(upcoming) else []
    upcoming["first_wave"] = ((upcoming["own_pct_prev"] < FIRST_WAVE["own_pct_max"]) & (upcoming["xgi_last3"] >= FIRST_WAVE["xgi_last3_min"])
                              & (upcoming["bps_last3"] >= FIRST_WAVE["bps_last3_min"]) & (upcoming["mins_last3"] >= FIRST_WAVE["mins_last3_min"])
                              & (upcoming["flow_prev_pct"] > 0))
    upcoming["team_name"] = upcoming["id"].map(lambda i: elements[i]["team_name"])
    # League position, shown next to each candidate (not used in the score): hot streaks at
    # bottom-third clubs faded in 2024-25 (first-wave lift +0.05 vs +0.91 elsewhere) but not in 2025-26
    # (+0.34 both), and as a points-model feature club strength added nothing (ablation_club_features.py).
    from elite_model_upgrade import club_table
    ct = club_table(fixtures, list({e["team"] for e in boot["elements"]}))
    upcoming["club_rank"] = upcoming["id"].map(lambda i: ct.get((elements[i]["team"], next_gw), {}).get("team_ppg_rank"))
    out_cols = ["id", "web_name", "team_name", "position", "price", "own_pct_prev", "own_change_prev", "flow_prev_pct", "pts_last3", "xgi_last3", "bps_last3",
                "ict_last3", "mins_last3", "fdr_next3", "model_5gw", "model_rank_in_pos", "elite_interest", "club_rank", "first_wave"]
    result = upcoming.sort_values("elite_interest", ascending=False)[out_cols].round(3)
    result.to_csv(OUTPUT_CSV, index=False)
    attach(next_gw, result)
    top = result.head(15)
    wave = result[result["first_wave"]].sort_values("xgi_last3", ascending=False).head(12)
    summary = {"generated_at": datetime.now(timezone.utc).isoformat(), "event": next_gw, "managers": len(managers), "labelled_rows": int(len(labelled)),
               "holdout": holdout, "feature_importance_pct": imp.head(10).to_dict(), "first_wave_rule": FIRST_WAVE,
               "top": top.to_dict("records"), "first_wave": wave.to_dict("records")}
    with open(OUTPUT_JSON, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nELITE INTEREST for GW{next_gw} -- chance the top tiers buy this week (top 15)")
    print(top[["web_name", "team_name", "position", "price", "own_pct_prev", "flow_prev_pct", "pts_last3", "xgi_last3", "bps_last3", "model_rank_in_pos", "elite_interest"]].to_string(index=False))
    print(f"\nFIRST WAVE -- under {FIRST_WAVE['own_pct_max']:.0f}% owned, xGI >= {FIRST_WAVE['xgi_last3_min']}, BPS >= {FIRST_WAVE['bps_last3_min']} over three, 180+ mins, money already arriving")
    print(wave[["web_name", "team_name", "position", "price", "own_pct_prev", "own_change_prev", "pts_last3", "xgi_last3", "bps_last3", "model_rank_in_pos", "elite_interest"]].to_string(index=False) if len(wave) else "  none this week")
    print(f"\nSaved {OUTPUT_CSV}, {OUTPUT_JSON}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
