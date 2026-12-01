"""How much should the squad optimiser value the bench?

pick_team.py and fetch_my_team.py count bench predicted points at BENCH_WEIGHT = 0.001 of a
starter's, so every squad is built with floor-price bench fodder and all the money in the XI.
bench_strategy.py (2026-27) found the elite carry cheap-but-playing benches (2.5 outfield bench
players play per week vs 1.7 for Nathan; 23% of elite bench slots don't play vs 48%).

Replay, 2024-25 (trained on 2023-24 + GW<=N) and 2025-26 (trained on 2024-25 + GW<=N), several
cutoffs each: build the best 15 on GBP 100m from the model's 5-week forecasts with the outfield
bench weighted w (bench keeper fixed at 0.001), then PLAY it for real over the next five gameweeks:
best XI by forecast, a starter who played 0 minutes is auto-subbed by the first bench player who
played and keeps the formation legal (GK for GK), captain = top forecast starter, vice if he did not
play. Weights compared on actual points. Output fpl_ml_bench_weight.json.
"""
import json

import numpy as np
import pandas as pd
import pulp

from ablation_ppg_features import FIXTURE_LEVEL, fit, predict
from backtest_model import build_archive_rows
from fpl_ml_model import POSITION_FEATURES, POSITION_MAP, ensure_utf8_stdout

OUTPUT_FILE = "fpl_ml_bench_weight.json"
DROP = ["clearances_blocks_interceptions", "recoveries", "tackles", "defensive_contribution"]
FEATURES = [f for f in POSITION_FEATURES if f not in DROP]
SEASONS = [(("2023-24", "2023"), ("2024-25", "2024")), (("2024-25", "2024"), ("2025-26", "2025"))]
CUTOFFS = [5, 9, 13, 17, 21, 25, 29, 33]
WEIGHTS = [0.001, 0.05, 0.1, 0.2, 0.3, 0.5]
QUOTA = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
XI_MIN = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}
XI_MAX = {"GK": 1, "DEF": 5, "MID": 5, "FWD": 3}


def forecasts(train_all, current, cutoff):
    window = current[(current["gw"] > cutoff) & (current["gw"] <= cutoff + 5)].copy()
    first = window.sort_values("gw").groupby("current_id").head(1).set_index("current_id")
    first = first[first["gw"] == cutoff + 1]
    window = window[window["current_id"].isin(first.index)]
    player_level = [c for c in POSITION_FEATURES if c not in FIXTURE_LEVEL]
    rows = window[["current_id", "gw", "total_points", "actual_minutes", "position", "now_cost", "team_name"] + FIXTURE_LEVEL].merge(
        first[player_level], left_on="current_id", right_index=True, how="left", suffixes=("", "_f"))
    rows["pred"] = 0.0
    for pos in POSITION_MAP.values():
        train = train_all[train_all["position"] == pos]
        m = rows["position"] == pos
        if m.any() and len(train) >= 50:
            rows.loc[m, "pred"] = predict(fit(train, pos, FEATURES), rows[m], pos, FEATURES)
    players = rows.groupby("current_id").agg(position=("position", "first"), cost=("now_cost", "first"), team=("team_name", "first"), pred=("pred", "sum")).reset_index()
    weekly = rows.groupby(["current_id", "gw"]).agg(pts=("total_points", "sum"), mins=("actual_minutes", "sum")).reset_index()
    return players, weekly


def pick(players, w):
    prob = pulp.LpProblem("squad", pulp.LpMaximize)
    ids = players["current_id"].tolist()
    P = players.set_index("current_id")
    sq = {i: pulp.LpVariable(f"s{i}", cat="Binary") for i in ids}
    st = {i: pulp.LpVariable(f"x{i}", cat="Binary") for i in ids}
    cp = {i: pulp.LpVariable(f"c{i}", cat="Binary") for i in ids}
    bench_w = {i: (0.001 if P.loc[i, "position"] == "GK" else w) for i in ids}
    prob += pulp.lpSum((st[i] + cp[i]) * P.loc[i, "pred"] + bench_w[i] * (sq[i] - st[i]) * P.loc[i, "pred"] for i in ids)
    prob += pulp.lpSum(sq.values()) == 15
    prob += pulp.lpSum(st.values()) == 11
    prob += pulp.lpSum(cp.values()) == 1
    prob += pulp.lpSum(P.loc[i, "cost"] * sq[i] for i in ids) <= 1000
    for i in ids:
        prob += st[i] <= sq[i]
        prob += cp[i] <= st[i]
    for pos, q in QUOTA.items():
        members = [i for i in ids if P.loc[i, "position"] == pos]
        prob += pulp.lpSum(sq[i] for i in members) == q
        prob += pulp.lpSum(st[i] for i in members) >= XI_MIN[pos]
        prob += pulp.lpSum(st[i] for i in members) <= XI_MAX[pos]
    for team in P["team"].unique():
        prob += pulp.lpSum(sq[i] for i in ids if P.loc[i, "team"] == team) <= 3
    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=60))
    chosen = [i for i in ids if sq[i].value() > 0.5]
    return P.loc[chosen].assign(start=[st[i].value() > 0.5 for i in chosen])


def play(squad, weekly):
    total, bench_used, dead = 0, 0, 0
    sq = squad.sort_values("pred", ascending=False)
    for gw, wk in weekly[weekly["current_id"].isin(sq.index)].groupby("gw"):
        pts = wk.set_index("current_id")["pts"].to_dict(); mins = wk.set_index("current_id")["mins"].to_dict()
        xi = list(sq[sq["start"]].index)
        bench = [i for i in sq[~sq["start"]].index]
        bench = [b for b in bench if sq.loc[b, "position"] == "GK"] + [b for b in bench if sq.loc[b, "position"] != "GK"]
        for i in list(xi):
            if mins.get(i, 0) > 0:
                continue
            for b in bench:
                if mins.get(b, 0) == 0 or b in xi:
                    continue
                trial = [x for x in xi if x != i] + [b]
                counts = sq.loc[trial, "position"].value_counts()
                if all(XI_MIN[p] <= counts.get(p, 0) <= XI_MAX[p] for p in XI_MIN):
                    xi = trial; bench.remove(b); bench_used += 1
                    break
        dead += sum(1 for b in sq[~sq["start"]].index if mins.get(b, 0) == 0)
        starters = sq[sq["start"]].sort_values("pred", ascending=False).index.tolist()
        cap = next((c for c in starters[:2] if mins.get(c, 0) > 0), None)
        total += sum(pts.get(i, 0) for i in xi) + (pts.get(cap, 0) if cap else 0)
    return total, bench_used, dead


def main():
    results = {w: {"points": 0, "bench_used": 0, "dead_bench_weeks": 0, "bench_cost": [], "per_cutoff": []} for w in WEIGHTS}
    for prior_spec, current_spec in SEASONS:
        prior = build_archive_rows(*prior_spec, include_unplayed=True)
        cur = build_archive_rows(*current_spec, include_unplayed=True)
        for cutoff in CUTOFFS:
            if cutoff + 5 > cur["gw"].max():
                continue
            train = pd.concat([prior[prior["actual_minutes"] > 0], cur[(cur["gw"] <= cutoff) & (cur["actual_minutes"] > 0)]], ignore_index=True)
            players, weekly = forecasts(train, cur, cutoff)
            line = f"{current_spec[0]} N={cutoff:<2}"
            for w in WEIGHTS:
                squad = pick(players, w)
                pts, used, dead = play(squad, weekly)
                r = results[w]
                r["points"] += pts; r["bench_used"] += used; r["dead_bench_weeks"] += dead
                r["bench_cost"].append(float(squad.loc[~squad["start"], "cost"].sum()) / 10)
                r["per_cutoff"].append(pts)
                line += f" | w{w}: {pts}"
            print(line)
    base = results[0.001]["per_cutoff"]
    print("\nWEIGHT   total pts   vs 0.001   windows won/lost   bench autosubs   non-playing bench slots   bench cost")
    summary = {}
    for w, r in results.items():
        diff = np.array(r["per_cutoff"]) - np.array(base)
        summary[w] = {"points": r["points"], "vs_base": int(diff.sum()), "won": int((diff > 0).sum()), "lost": int((diff < 0).sum()),
                      "bench_autosubs": r["bench_used"], "dead_bench_slot_weeks": r["dead_bench_weeks"], "bench_cost_mean": round(float(np.mean(r["bench_cost"])), 1),
                      "windows": len(r["per_cutoff"])}
        s = summary[w]
        print(f"  {w:<6} {s['points']:>9}   {s['vs_base']:>+8}   {s['won']:>2}/{s['lost']:<2} of {s['windows']}      {s['bench_autosubs']:>5}            {s['dead_bench_slot_weeks']:>5}              GBP {s['bench_cost_mean']}m")
    with open(OUTPUT_FILE, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
