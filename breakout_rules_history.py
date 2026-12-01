"""Out-of-sample test of the breakout rules found by elite_breakout_profile.py (2026-12-01).

Those rules came from 59 elite buys this season, so they need checking on data they were not
found on. The 2024-25 and 2025-26 archives carry every player's per-gameweek ownership count,
transfer balance, price, xGI, threat, minutes and points, which is everything the rules use.

For every outfield player x gameweek GW4..33, features from the THREE gameweeks before (nothing
from the gameweek itself) and the outcome: points per gameweek over the next five (GW g..g+4).
Groups tested, each against regulars (180+ minutes over the last three) of the same position:
  first_wave_current  under 15% owned, xGI >= 1.0 and BPS >= 60 over three, 180+ mins, flow > 0
  first_wave_tight    first_wave_current + price <= 6.5 + xGI ahead of goals+assists + ownership rising
  cheap_underperformer  regular, price <= 6.5, xGI ahead of goals+assists by 0.3+, flow > 0
  spike_warning       regular, threat up 30+ on the 3 GWs before, scoring 0.5+ ahead of xGI, 8+ pts last GW
  crowd_chase         top 1% of the week's transfer flow (what the crowd buys) -- the comparison
Reported per season: n, points per week next 5, lift over same-position regulars, share averaging
5+/week (a hit), and the share of weeks the group beat its regulars. Output fpl_ml_breakout_rules.json.
"""
import io
import json

import numpy as np
import pandas as pd
import requests

from fpl_ml_model import ARCHIVE_BASE_URL, ensure_utf8_stdout, load_prior_season_archive

SEASONS = ["2024-25", "2025-26"]
OUTPUT_FILE = "fpl_ml_breakout_rules.json"
HIT_PPW = 5.0


def total_managers(season, gw):
    """Managers in the game, from the season-end players_raw.csv: selected count / selected_by_percent."""
    raw = pd.read_csv(io.StringIO(requests.get(f"{ARCHIVE_BASE_URL}/{season}/players_raw.csv", timeout=60).text))
    last = gw[gw["GW"] == gw["GW"].max()].groupby("element")["selected"].max()
    raw = raw[raw["selected_by_percent"] > 5].set_index("id")
    est = (last.reindex(raw.index) / (raw["selected_by_percent"] / 100)).dropna()
    return float(est.median())


def build(season):
    gw = load_prior_season_archive(season)[0].copy()
    gw = gw[gw["position"].isin(["DEF", "MID", "FWD"])]
    for c in ("expected_goal_involvements", "threat", "bps", "minutes", "total_points", "goals_scored", "assists", "selected", "transfers_balance", "value"):
        gw[c] = pd.to_numeric(gw[c], errors="coerce").fillna(0)
    n_managers = total_managers(season, gw)
    per = gw.groupby(["element", "GW"]).agg(position=("position", "first"), xgi=("expected_goal_involvements", "sum"), threat=("threat", "sum"),
                                              bps=("bps", "sum"), mins=("minutes", "sum"), pts=("total_points", "sum"), ret=("goals_scored", "sum"),
                                              ast=("assists", "sum"), selected=("selected", "max"), flow=("transfers_balance", "sum"), value=("value", "max")).reset_index()
    rows = []
    for el, f in per.groupby("element"):
        f = f.set_index("GW").sort_index()
        for g in range(4, 34):
            prev = f[f.index < g]
            if len(prev) < 3 or prev.index[-1] != g - 1:
                continue
            a = prev.tail(3)
            b = prev.iloc[-6:-3] if len(prev) >= 6 else prev.iloc[:-3]
            fut = f[(f.index >= g) & (f.index <= g + 4)]
            if len(fut) < 3:
                continue
            own_now = 100 * prev["selected"].iloc[-1] / n_managers
            own_before = 100 * prev["selected"].iloc[-2] / n_managers
            rows.append({
                "season": season, "element": el, "gw": g, "position": f["position"].iloc[0],
                "mins3": a["mins"].sum(), "xgi3": a["xgi"].sum(), "bps3": a["bps"].sum(), "returns3": a["ret"].sum() + a["ast"].sum(),
                "threat_trend": a["threat"].sum() - (b["threat"].sum() if len(b) else 0), "pts_last1": a["pts"].iloc[-1],
                "price": prev["value"].iloc[-1] / 10, "own": own_now, "own_change": own_now - own_before,
                "flow_pct": 100 * prev["flow"].iloc[-1] / n_managers, "flow": prev["flow"].iloc[-1],
                "ppw_next": fut["pts"].sum() / len(fut),
            })
    df = pd.DataFrame(rows)
    df["xgi_minus_returns"] = df["xgi3"] - df["returns3"]
    df["regular"] = df["mins3"] >= 180
    df["flow_top1"] = df.groupby("gw")["flow"].rank(pct=True, ascending=True) >= 0.99
    print(f"{season}: ~{n_managers / 1e6:.1f}M managers, {len(df)} player-gameweeks")
    return df


def rules(df):
    fw = df["regular"] & (df["own"] < 15) & (df["xgi3"] >= 1.0) & (df["bps3"] >= 60) & (df["flow_pct"] > 0)
    return {
        "first_wave_current": fw,
        "first_wave_tight": fw & (df["price"] <= 6.5) & (df["xgi_minus_returns"] > 0) & (df["own_change"] > 0),
        "cheap_underperformer": df["regular"] & (df["price"] <= 6.5) & (df["xgi_minus_returns"] >= 0.3) & (df["flow_pct"] > 0),
        "spike_warning": df["regular"] & (df["threat_trend"] >= 30) & (df["xgi_minus_returns"] <= -0.5) & (df["pts_last1"] >= 8),
        "crowd_chase": df["flow_top1"],
    }


def evaluate(df):
    base = df[df["regular"]].groupby(["gw", "position"])["ppw_next"].mean().rename("base_ppw")
    df = df.join(base, on=["gw", "position"])
    out = {}
    for name, mask in rules(df).items():
        g = df[mask & df["base_ppw"].notna()]
        if g.empty:
            out[name] = {"n": 0}
            continue
        lift = g["ppw_next"] - g["base_ppw"]
        weekly = g.groupby("gw").apply(lambda d: (d["ppw_next"] - d["base_ppw"]).mean(), include_groups=False)
        out[name] = {"n": int(len(g)), "ppw": round(float(g["ppw_next"].mean()), 2), "lift_vs_regulars": round(float(lift.mean()), 2),
                     "lift_se": round(float(lift.std(ddof=1) / np.sqrt(len(lift))), 2) if len(lift) > 1 else None,
                     "hit_rate": round(float((g["ppw_next"] >= HIT_PPW).mean()), 2), "weeks_beating_regulars": f"{int((weekly > 0).sum())}/{len(weekly)}"}
    reg = df[df["regular"]]
    out["_regulars"] = {"n": int(len(reg)), "ppw": round(float(reg["ppw_next"].mean()), 2), "hit_rate": round(float((reg["ppw_next"] >= HIT_PPW).mean()), 2)}
    return out


def main():
    results = {}
    for season in SEASONS:
        df = build(season)
        results[season] = evaluate(df)
    print("\nPoints per week over the next five, by rule (lift = vs regulars of the same position, same week; +/- = one standard error)")
    for season, res in results.items():
        r = res["_regulars"]
        print(f"\n{season}: all regulars {r['ppw']} pts/wk, {100 * r['hit_rate']:.0f}% average 5+")
        for name, v in res.items():
            if name.startswith("_") or not v.get("n"):
                continue
            print(f"  {name:<22} n={v['n']:<5} {v['ppw']:>5} pts/wk  lift {v['lift_vs_regulars']:+.2f} ±{v['lift_se']}  hit {100 * v['hit_rate']:.0f}%  beat regulars {v['weeks_beating_regulars']} weeks")
    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
