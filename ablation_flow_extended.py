"""Beyond one week of transfer flow: trend, relative momentum, price change, and the current week.

The production model now carries last week's net transfers, ownership and ownership change
(FLOW_FEATURES, ablation_flow_features.py). Candidates tested here, same replay harness:
  flow_3wk_pct      net transfers over the last three windows (g-1..g-3), % of managers
  flow_rel_own      last window's net transfers / ownership before it (momentum relative to size)
  price_change_3gw  price change over the last three gameweeks (GBP m)
  flow_now_pct      net transfers in the window BEFORE this gameweek's deadline (lag 0). Known at the
                    deadline; live it is the partial count so far (bootstrap transfers_in_event -
                    transfers_out_event), so this arm is an upper bound on what the live run can get.
Arms: shipped (production features incl. FLOW), +momentum (first three), +now, +all.
"""
import io
import json

import numpy as np
import pandas as pd
import requests

from ablation_flow_features import horizon_rows as _unused  # noqa: F401  (same harness family)
from ablation_ppg_features import CUTOFFS, DROP_FEATURES, FIXTURE_LEVEL, HORIZON, fit, mean_of, predict, score_five_week
from backtest_model import build_archive_rows, cross_position_metrics
from fpl_ml_model import POSITION_FEATURES, POSITION_MAP, ensure_utf8_stdout, load_prior_season_archive

OUTPUT_FILE = "fpl_ml_flow_extended_ablation.json"
PRIOR, CURRENT = ("2024-25", "2024"), ("2025-26", "2025")
MOMENTUM = ["flow_3wk_pct", "flow_rel_own", "price_change_3gw"]
NOW = ["flow_now_pct"]
SHIPPED = [f for f in POSITION_FEATURES if f not in DROP_FEATURES]
ARMS = {"shipped": SHIPPED, "+momentum": SHIPPED + MOMENTUM, "+now": SHIPPED + NOW, "+all": SHIPPED + MOMENTUM + NOW}
EXTRA = MOMENTUM + NOW


def extra_table(season):
    gw = load_prior_season_archive(season)[0]
    for c in ("selected", "transfers_balance", "value"):
        gw[c] = pd.to_numeric(gw[c], errors="coerce").fillna(0)
    t = gw.groupby(["element", "GW"]).agg(selected=("selected", "max"), flow=("transfers_balance", "sum"), value=("value", "max")).reset_index()
    n = t.groupby("GW")["selected"].sum() / 15.0
    t["n"] = t["GW"].map(n)
    t["own"] = 100 * t["selected"] / t["n"]
    t["flowp"] = 100 * t["flow"] / t["n"]
    t = t.sort_values(["element", "GW"])
    g = t.groupby("element")
    t["flow_now_pct"] = t["flowp"]
    t["flow_3wk_pct"] = g["flowp"].shift(1).fillna(0) + g["flowp"].shift(2).fillna(0) + g["flowp"].shift(3).fillna(0)
    t["flow_rel_own"] = g["flowp"].shift(1) / g["own"].shift(2).clip(lower=0.5)
    t["price_change_3gw"] = (g["value"].shift(1) - g["value"].shift(4)) / 10
    t[EXTRA] = t[EXTRA].fillna(0)
    return t.rename(columns={"element": "current_id", "GW": "gw"})[["current_id", "gw"] + EXTRA]


def with_extra(rows, season):
    rows = rows.merge(extra_table(season), on=["current_id", "gw"], how="left")
    rows[EXTRA] = rows[EXTRA].fillna(0)
    return rows


def horizon_rows(current, cutoff):
    window = current[(current["gw"] > cutoff) & (current["gw"] <= cutoff + HORIZON)].copy()
    first = window.sort_values("gw").groupby("current_id").head(1).set_index("current_id")
    first = first[first["gw"] == cutoff + 1]
    window = window[window["current_id"].isin(first.index)]
    player_level = [c for c in POSITION_FEATURES + EXTRA if c not in FIXTURE_LEVEL]
    return window[["current_id", "gw", "total_points", "position"] + FIXTURE_LEVEL].merge(first[player_level], left_on="current_id", right_index=True, how="left")


def run(prior, current):
    nw, fw = {a: [] for a in ARMS}, {a: [] for a in ARMS}
    for cutoff in CUTOFFS:
        train_all = pd.concat([prior[prior["actual_minutes"] > 0], current[(current["gw"] <= cutoff) & (current["actual_minutes"] > 0)]], ignore_index=True)
        test_all = current[(current["gw"] > cutoff) & (current["gw"] <= cutoff + HORIZON) & (current["actual_minutes"] > 0)]
        hrows = horizon_rows(current, cutoff)
        five = {}
        line = f"N={cutoff:<2}"
        for arm, feats in ARMS.items():
            frames, per_list = [], []
            for position in POSITION_MAP.values():
                train = train_all[train_all["position"] == position]
                if len(train) < 50:
                    continue
                model = fit(train, position, feats)
                test = test_all[test_all["position"] == position]
                if len(test) >= 5:
                    frames.append(pd.DataFrame({"gw": test["gw"].to_numpy(), "position": position, "pred": predict(model, test, position, feats), "actual": test["total_points"].to_numpy()}))
                pr = hrows[hrows["position"] == position]
                if len(pr):
                    pr = pr.assign(pred=predict(model, pr, position, feats))
                    per = pr.groupby("current_id").agg(actual=("total_points", "sum"), minutes=("minutes", "first"), pred=("pred", "sum"))
                    per["position"] = position
                    per_list.append(per.reset_index())
            nw[arm].append(cross_position_metrics(frames))
            f5 = score_five_week(pd.concat(per_list, ignore_index=True), "pred")
            fw[arm].append(f5)
            line += f" | {arm} {nw[arm][-1]['spearman_pool']:.3f}/{f5['rho_cross']:.3f}"
        print(line)
    summary = {arm: {"next_week_rho": mean_of(r["spearman_pool"] for r in nw[arm]), "next_week_top10": mean_of(r["top10_actual_mean"] for r in nw[arm]),
                     "five_week_rho": mean_of(r["rho_cross"] for r in fw[arm]), "five_week_top15": mean_of(r["top15_actual_cross"] for r in fw[arm]),
                     "five_week_by_position": {p: mean_of(r["by_position"][p]["rho"] for r in fw[arm] if p in r["by_position"]) for p in ("GK", "DEF", "MID", "FWD")},
                     "beats_shipped_next_week": sum(1 for a, b in zip(nw[arm], nw["shipped"]) if (a["spearman_pool"] or 0) > (b["spearman_pool"] or 0)),
                     "beats_shipped_five_week": sum(1 for a, b in zip(fw[arm], fw["shipped"]) if a["rho_cross"] > b["rho_cross"])} for arm in ARMS}
    return summary


def main():
    print("Building archive rows...")
    prior = with_extra(build_archive_rows(*PRIOR, include_unplayed=True), PRIOR[0])
    current = with_extra(build_archive_rows(*CURRENT, include_unplayed=True), CURRENT[0])
    print("  cells: next-week rho / five-week rho per arm")
    summary = run(prior, current)
    print("\nMEAN OVER 8 CUTOFFS")
    for arm, s in summary.items():
        print(f"  {arm:<10} next-week {s['next_week_rho']} (top-10 {s['next_week_top10']}, beats shipped {s['beats_shipped_next_week']}/8) | "
              f"five-week {s['five_week_rho']} (top-15 {s['five_week_top15']}, beats shipped {s['beats_shipped_five_week']}/8) | {s['five_week_by_position']}")
    with open(OUTPUT_FILE, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
