"""Which captain rule scores the most points? Nathan, 2026-12-01: "our captain rule is silly. we
want to outscore the average not go with them".

Framing: the field's captain points do not depend on whose armband you pick, so maximising your
EXPECTED captain points is the same as maximising your expected margin over the average. Fading
the crowd only changes variance. The question is therefore purely which estimator picks the
highest-scoring captain.

Replay, two seasons out of sample (2024-25 trained on 2023-24 + 2024-25 GW<g; 2025-26 trained on
2024-25 + 2025-26 GW<g), every gameweek from GW4. The captain pool each week is what a real squad
can captain: outfield players owned by 10%+ of managers (where nearly all armbands go) plus the
model's top ten, players who did not play kept in with 0. Rules:
  model        highest model prediction
  template     most-owned player
  margin_1.5   model only if it beats the template by 1.5 (the current production rule)
  ppg          best season points-per-game so far
  price        most expensive
  flow         biggest net transfer inflow last window
  blend        average percentile rank of model and ownership
  model+own_k  model prediction + k * log(ownership %), k in {0.5, 1, 2}: ownership as a prior
Points = the pick's actual points that gameweek (x1; double it for the armband).
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from backtest_model import build_archive_rows
from fpl_ml_model import (NON_LGB_PARAM_KEYS, POSITION_FEATURES, POSITION_MAP, compute_sample_weights, ensure_utf8_stdout,
                          get_half_life_days, get_playing_time_denominator, get_position_params)

OUTPUT_FILE = "fpl_ml_captain_rules.json"
DROP = ["clearances_blocks_interceptions", "recoveries", "tackles", "defensive_contribution"]
FEATURES = [f for f in POSITION_FEATURES if f not in DROP]
TESTS = [(("2023-24", "2023"), ("2024-25", "2024")), (("2024-25", "2024"), ("2025-26", "2025"))]
FIRST_GW = 4
OWN_POOL = 10.0
KS = [0.5, 1.0, 2.0]


def fit_predict(train, test, position):
    tr = train[(train["position"] == position) & (train["actual_minutes"] > 0)]
    params = {k: v for k, v in get_position_params(position).items() if k not in NON_LGB_PARAM_KEYS}
    m = lgb.LGBMRegressor(objective="regression", random_state=42, verbosity=-1, **params)
    w = compute_sample_weights(tr["date"], half_life_days=get_half_life_days(position), as_of=pd.Timestamp(tr["date"].max(), tz="UTC"))
    m.fit(tr[FEATURES], tr["total_points"], sample_weight=w)
    return np.clip(m.predict(test[FEATURES]) * np.minimum(1.0, test["minutes"].to_numpy() / get_playing_time_denominator(position)), 0, 15)


def season(prior_spec, current_spec):
    prior = build_archive_rows(*prior_spec, include_unplayed=True)
    cur = build_archive_rows(*current_spec, include_unplayed=True)
    cur["selected"] = pd.to_numeric(cur.get("selected"), errors="coerce").fillna(0)
    managers = cur.groupby("gw")["selected"].sum() / 15.0
    picks = []
    for gw in range(FIRST_GW, int(cur["gw"].max()) + 1):
        train = pd.concat([prior, cur[cur["gw"] < gw]], ignore_index=True)
        week = cur[(cur["gw"] == gw) & (cur["position"] != "GK")].copy()
        if week.empty:
            continue
        week["pred"] = 0.0
        for pos in ("DEF", "MID", "FWD"):
            mask = week["position"] == pos
            if mask.any():
                week.loc[mask, "pred"] = fit_predict(train, week[mask], pos)
        p = week.groupby("current_id").agg(pred=("pred", "sum"), actual=("total_points", "sum"), selected=("selected", "max"),
                                            price=("now_cost", "max"), flow=("flow_prev_pct", "max")).reset_index()
        p["own"] = 100 * p["selected"] / managers.get(gw, np.nan)
        hist = cur[(cur["gw"] < gw) & (cur["actual_minutes"] > 0)].groupby("current_id")["total_points"].agg(["sum", "count"])
        p["ppg"] = p["current_id"].map(hist["sum"] / hist["count"]).fillna(0)
        pool = p[(p["own"] >= OWN_POOL) | p["current_id"].isin(p.nlargest(10, "pred")["current_id"])].copy()
        if len(pool) < 3:
            continue
        pool["blend"] = pool["pred"].rank(pct=True) + pool["own"].rank(pct=True)
        for k in KS:
            pool[f"own_k{k}"] = pool["pred"] + k * np.log(pool["own"].clip(lower=0.5))
        pick = lambda col: pool.loc[pool[col].idxmax()]
        model, template = pick("pred"), pick("own")
        row = {"gw": gw, "model": int(model["actual"]), "template": int(template["actual"]),
               "margin_1.5": int(model["actual"] if model["pred"] - template["pred"] >= 1.5 else template["actual"]),
               "ppg": int(pick("ppg")["actual"]), "price": int(pick("price")["actual"]), "flow": int(pick("flow")["actual"]),
               "blend": int(pick("blend")["actual"]), "best_in_pool": int(pool["actual"].max()), "pool": int(len(pool))}
        for k in KS:
            row[f"model+own_k{k}"] = int(pick(f"own_k{k}")["actual"])
        picks.append(row)
    return pd.DataFrame(picks)


def main():
    results = {}
    rules = ["model", "template", "margin_1.5", "ppg", "price", "flow", "blend"] + [f"model+own_k{k}" for k in KS]
    for prior_spec, current_spec in TESTS:
        name = current_spec[0]
        print(f"Replaying {name}...")
        df = season(prior_spec, current_spec)
        results[name] = {r: int(df[r].sum()) for r in rules + ["best_in_pool"]}
        results[name]["weeks"] = int(len(df))
        results[name]["beats_template_weeks"] = {r: int((df[r] > df["template"]).sum()) for r in rules}
        results[name]["loses_to_template_weeks"] = {r: int((df[r] < df["template"]).sum()) for r in rules}
    print("\nCaptain points (x1) over the season, by rule")
    table = pd.DataFrame({s: {r: v[r] for r in rules + ["best_in_pool"]} for s, v in results.items()})
    table["total"] = table.sum(axis=1)
    table["per_week_vs_template"] = (table["total"] - table.loc["template", "total"]) / sum(v["weeks"] for v in results.values())
    print(table.sort_values("total", ascending=False).round(2).to_string())
    for s, v in results.items():
        print(f"  {s}: {v['weeks']} weeks; vs template, weeks won/lost: " + ", ".join(f"{r} {v['beats_template_weeks'][r]}/{v['loses_to_template_weeks'][r]}" for r in rules if r != "template"))
    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
