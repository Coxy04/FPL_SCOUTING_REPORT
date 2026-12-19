"""Should a squad spend more on forwards? Nathan, 2026-12-19, after elite_study_deep.py showed the
top-100k tier spends ~GBP 28.5m on forwards (Nathan ~19.6m) and plays 3-4-3 in 40-46% of weeks.

Same replay as bench_weight_replay.py (2024-25 and 2025-26, 16 five-week windows, squads played for
real with auto-subs and the vice-captain, outfield bench weight 0.1 as in production). The only
change between arms is a floor on what the three forwards cost together. "free" is the optimiser
left alone; the floors force money up front even where the model would put it elsewhere.
A rule earns its place only if it beats "free" on actual points across both seasons.
"""
import json

import numpy as np
import pandas as pd
import pulp

from backtest_model import build_archive_rows
from bench_weight_replay import CUTOFFS, QUOTA, SEASONS, XI_MAX, XI_MIN, forecasts, play
from fpl_ml_model import ensure_utf8_stdout

OUTPUT_FILE = "fpl_ml_fwd_spend.json"
FLOORS = [None, 200, 230, 260, 290]  # tenths of a GBP m, for the three forwards together
BENCH_W = 0.1


def pick(players, fwd_floor):
    prob = pulp.LpProblem("squad", pulp.LpMaximize)
    ids = players["current_id"].tolist()
    P = players.set_index("current_id")
    sq = {i: pulp.LpVariable(f"s{i}", cat="Binary") for i in ids}
    st = {i: pulp.LpVariable(f"x{i}", cat="Binary") for i in ids}
    cp = {i: pulp.LpVariable(f"c{i}", cat="Binary") for i in ids}
    bw = {i: (0.001 if P.loc[i, "position"] == "GK" else BENCH_W) for i in ids}
    prob += pulp.lpSum((st[i] + cp[i]) * P.loc[i, "pred"] + bw[i] * (sq[i] - st[i]) * P.loc[i, "pred"] for i in ids)
    prob += pulp.lpSum(sq.values()) == 15
    prob += pulp.lpSum(st.values()) == 11
    prob += pulp.lpSum(cp.values()) == 1
    prob += pulp.lpSum(P.loc[i, "cost"] * sq[i] for i in ids) <= 1000
    if fwd_floor:
        prob += pulp.lpSum(P.loc[i, "cost"] * sq[i] for i in ids if P.loc[i, "position"] == "FWD") >= fwd_floor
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
    if pulp.LpStatus[prob.status] != "Optimal":
        return None
    chosen = [i for i in ids if sq[i].value() > 0.5]
    return P.loc[chosen].assign(start=[st[i].value() > 0.5 for i in chosen])


def main():
    res = {str(f): {"points": 0, "per_window": [], "fwd_spend": [], "fwd_starters": []} for f in FLOORS}
    for prior_spec, cur_spec in SEASONS:
        prior = build_archive_rows(*prior_spec, include_unplayed=True)
        cur = build_archive_rows(*cur_spec, include_unplayed=True)
        for c in CUTOFFS:
            if c + 5 > cur["gw"].max():
                continue
            train = pd.concat([prior[prior["actual_minutes"] > 0], cur[(cur["gw"] <= c) & (cur["actual_minutes"] > 0)]], ignore_index=True)
            players, weekly = forecasts(train, cur, c)
            line = f"{cur_spec[0]} N={c:<2}"
            for f in FLOORS:
                squad = pick(players, f)
                r = res[str(f)]
                if squad is None:
                    r["per_window"].append(np.nan); line += f" | {f}: infeasible"; continue
                pts, _, _ = play(squad, weekly)
                r["points"] += pts; r["per_window"].append(pts)
                r["fwd_spend"].append(float(squad.loc[squad["position"] == "FWD", "cost"].sum()) / 10)
                r["fwd_starters"].append(int(((squad["position"] == "FWD") & squad["start"]).sum()))
                line += f" | {f or 'free'}: {pts}"
            print(line)
    base = np.array(res["None"]["per_window"])
    print("\nFWD floor    total   vs free   windows won/lost   avg FWD spend   avg FWD starters")
    out = {}
    for f, r in res.items():
        arr = np.array(r["per_window"]); diff = arr - base
        out[f] = {"points": int(np.nansum(arr)), "vs_free": int(np.nansum(diff)), "won": int((diff > 0).sum()), "lost": int((diff < 0).sum()),
                  "fwd_spend": round(float(np.mean(r["fwd_spend"])), 1), "fwd_starters": round(float(np.mean(r["fwd_starters"])), 2)}
        o = out[f]
        label = "free" if f == "None" else f"GBP {int(f) / 10:.0f}m+"
        print(f"  {label:<10} {o['points']:>6}   {o['vs_free']:>+6}   {o['won']:>2}/{o['lost']:<2}            GBP {o['fwd_spend']}m          {o['fwd_starters']}")
    with open(OUTPUT_FILE, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
