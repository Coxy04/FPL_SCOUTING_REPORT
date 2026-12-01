"""Does transfer flow (what managers are buying) help the points model on the five-week horizon?

breakout_rules_history.py found the week's top-1% transfer inflow out-scored same-position regulars
by about a point a week over the next five, in both 2024-25 and 2025-26. The old test
(market_signals_predict_price_not_points) only checked single-week points. This is the five-week
test, same harness as ablation_ppg_features.py: train on 2024-25 + 2025-26 GW<=N, forecast N+1..N+5.

Flow features, all from the PREVIOUS gameweek's transfer window (lagged one week beyond what the
live run could see, so nothing here leaks):
  flow_prev_pct   net transfers in, % of all managers
  own_prev_pct    ownership, % of all managers
  own_change_prev change in ownership over the week before, pp
Arms: base (production feature set used by the replay) and flow (base + the three).
"""
import io
import json

import numpy as np
import pandas as pd
import requests

from ablation_ppg_features import (CUTOFFS, DROP_FEATURES, FIXTURE_LEVEL, HORIZON, REGULAR_MINUTES, fit, mean_of, predict,
                                   score_five_week)
from backtest_model import build_archive_rows, cross_position_metrics
from fpl_ml_model import ARCHIVE_BASE_URL, POSITION_FEATURES, POSITION_MAP, ensure_utf8_stdout, load_prior_season_archive

OUTPUT_FILE = "fpl_ml_flow_ablation.json"
PRIOR, CURRENT = ("2024-25", "2024"), ("2025-26", "2025")
FLOW = ["flow_prev_pct", "own_prev_pct", "own_change_prev"]
BASE = [f for f in POSITION_FEATURES if f not in DROP_FEATURES]
ARMS = {"base": BASE, "flow": BASE + FLOW}


def flow_table(season):
    gw = load_prior_season_archive(season)[0]
    for c in ("selected", "transfers_balance"):
        gw[c] = pd.to_numeric(gw[c], errors="coerce").fillna(0)
    raw = pd.read_csv(io.StringIO(requests.get(f"{ARCHIVE_BASE_URL}/{season}/players_raw.csv", timeout=60).text))
    last = gw[gw["GW"] == gw["GW"].max()].groupby("element")["selected"].max()
    raw = raw[raw["selected_by_percent"] > 5].set_index("id")
    n = float((last.reindex(raw.index) / (raw["selected_by_percent"] / 100)).dropna().median())
    t = gw.groupby(["element", "GW"]).agg(selected=("selected", "max"), flow=("transfers_balance", "sum")).reset_index().sort_values(["element", "GW"])
    t["own"] = 100 * t["selected"] / n
    t["flow_pct"] = 100 * t["flow"] / n
    t["own_prev_pct"] = t.groupby("element")["own"].shift(1)
    t["flow_prev_pct"] = t.groupby("element")["flow_pct"].shift(1)
    t["own_change_prev"] = t["own_prev_pct"] - t.groupby("element")["own"].shift(2)
    return t.rename(columns={"element": "current_id", "GW": "gw"})[["current_id", "gw"] + FLOW]


def with_flow(rows, season):
    rows = rows.merge(flow_table(season), on=["current_id", "gw"], how="left")
    rows[FLOW] = rows[FLOW].fillna(0)
    return rows


def horizon_rows(current, cutoff):
    window = current[(current["gw"] > cutoff) & (current["gw"] <= cutoff + HORIZON)].copy()
    first = window.sort_values("gw").groupby("current_id").head(1).set_index("current_id")
    first = first[first["gw"] == cutoff + 1]
    window = window[window["current_id"].isin(first.index)]
    player_level = [c for c in POSITION_FEATURES + FLOW if c not in FIXTURE_LEVEL]
    return window[["current_id", "gw", "total_points", "position"] + FIXTURE_LEVEL].merge(first[player_level], left_on="current_id", right_index=True, how="left")


def five_week(train_all, current, cutoff):
    rows = horizon_rows(current, cutoff)
    out = []
    for position in POSITION_MAP.values():
        pos_rows, train = rows[rows["position"] == position], train_all[train_all["position"] == position]
        if len(train) < 50 or pos_rows.empty:
            continue
        per = pos_rows.groupby("current_id").agg(actual=("total_points", "sum"), minutes=("minutes", "first"), flow_prev_pct=("flow_prev_pct", "first"))
        for arm, feats in ARMS.items():
            model = fit(train, position, feats)
            pos_rows = pos_rows.assign(**{f"pred_{arm}": predict(model, pos_rows, position, feats)})
            per[f"pred_{arm}"] = pos_rows.groupby("current_id")[f"pred_{arm}"].sum()
        per["position"] = position
        out.append(per.reset_index())
    return pd.concat(out, ignore_index=True)


def next_week(train_all, current, cutoff):
    test_all = current[(current["gw"] > cutoff) & (current["gw"] <= cutoff + HORIZON) & (current["actual_minutes"] > 0)]
    res = {}
    for arm, feats in ARMS.items():
        frames = []
        for position in POSITION_MAP.values():
            train, test = train_all[train_all["position"] == position], test_all[test_all["position"] == position]
            if len(train) < 50 or len(test) < 5:
                continue
            frames.append(pd.DataFrame({"gw": test["gw"].to_numpy(), "position": position, "pred": predict(fit(train, position, feats), test, position, feats),
                                        "actual": test["total_points"].to_numpy()}))
        res[arm] = cross_position_metrics(frames)
    return res


def main():
    print("Building archive rows with flow features...")
    prior = with_flow(build_archive_rows(*PRIOR, include_unplayed=True), PRIOR[0])
    current = with_flow(build_archive_rows(*CURRENT, include_unplayed=True), CURRENT[0])
    print("  flow non-zero share: " + ", ".join(f"{c} {(current[c] != 0).mean():.0%}" for c in FLOW))
    nw, fw = {a: [] for a in ARMS}, {k: [] for k in list(ARMS) + ["flow_prev_pct"]}
    for cutoff in CUTOFFS:
        train_all = pd.concat([prior[prior["actual_minutes"] > 0], current[(current["gw"] <= cutoff) & (current["actual_minutes"] > 0)]], ignore_index=True)
        n = next_week(train_all, current, cutoff)
        f = five_week(train_all, current, cutoff)
        for a in ARMS:
            nw[a].append(n[a]); fw[a].append(score_five_week(f, f"pred_{a}"))
        fw["flow_prev_pct"].append(score_five_week(f, "flow_prev_pct"))
        print(f"N={cutoff:<2} next-week rho base {n['base']['spearman_pool']:.3f} flow {n['flow']['spearman_pool']:.3f} | 5-wk rho base {fw['base'][-1]['rho_cross']:.3f} "
              f"flow {fw['flow'][-1]['rho_cross']:.3f} (flow alone {fw['flow_prev_pct'][-1]['rho_cross']:.3f}) | top-15 {fw['base'][-1]['top15_actual_cross']:.1f} vs {fw['flow'][-1]['top15_actual_cross']:.1f}")
    summary = {"next_week": {a: {"rho": mean_of(r["spearman_pool"] for r in nw[a]), "top10": mean_of(r["top10_actual_mean"] for r in nw[a])} for a in ARMS},
               "five_week": {k: {"rho": mean_of(r["rho_cross"] for r in v), "top15": mean_of(r["top15_actual_cross"] for r in v),
                                 "by_position": {p: mean_of(r["by_position"][p]["rho"] for r in v if p in r["by_position"]) for p in ("GK", "DEF", "MID", "FWD")}}
                             for k, v in fw.items()}}
    print("\nMEAN OVER CUTOFFS")
    for a in ARMS:
        s = summary
        print(f"  {a:<5} next-week rho {s['next_week'][a]['rho']}  top-10 {s['next_week'][a]['top10']} | five-week rho {s['five_week'][a]['rho']}  "
              f"top-15 {s['five_week'][a]['top15']}  by position {s['five_week'][a]['by_position']}")
    print(f"  flow alone, five-week rho {summary['five_week']['flow_prev_pct']['rho']}  top-15 {summary['five_week']['flow_prev_pct']['top15']}")
    with open(OUTPUT_FILE, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
