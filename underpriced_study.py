"""Are cheap regulars at big clubs under-priced? Nathan, 2026-12-01: "look at low priced players at
big clubs - clearly under priced ... Gross this year ... Thiago last year, Mahrez the year that
leicester won the league ... because the price goes up rapidly it adds to team value."

Three seasons (2023-24, 2024-25, 2025-26), every regular (180+ minutes over the last three) from
GW5, features only from earlier gameweeks:
  cheap      price at or under the position line: GK 4.5, DEF 5.0, MID 6.5, FWD 6.5
  big club   top six by points per game so far that season
Groups: cheap at a big club, cheap elsewhere, not cheap at a big club, not cheap elsewhere.
Outcomes over the next five gameweeks: points per week, the lift over same-position regulars that
week, points per GBP m, and the price change (team value). Also: does the edge come from players
the crowd has not found yet (owned under 10%)?
"""
import io
import json

import numpy as np
import pandas as pd
import requests

from fpl_ml_model import ensure_utf8_stdout, load_prior_season_archive

SEASONS = ["2023-24", "2024-25", "2025-26"]
CHEAP = {"GK": 45, "DEF": 50, "MID": 65, "FWD": 65}
OUTPUT_FILE = "fpl_ml_underpriced.json"


def build(season):
    gw = load_prior_season_archive(season)[0].copy()
    gw = gw[gw["position"].isin(["GK", "DEF", "MID", "FWD"])]
    for c in ("minutes", "total_points", "value", "selected", "team_h_score", "team_a_score", "expected_goal_involvements"):
        gw[c] = pd.to_numeric(gw[c], errors="coerce")
    g = gw.drop_duplicates(["team", "fixture"])[["team", "GW", "was_home", "team_h_score", "team_a_score"]].dropna().copy()
    g["gf"] = np.where(g["was_home"], g["team_h_score"], g["team_a_score"])
    g["ga"] = np.where(g["was_home"], g["team_a_score"], g["team_h_score"])
    g["pts"] = np.select([g["gf"] > g["ga"], g["gf"] == g["ga"]], [3, 1], 0)
    rank = {}
    for week in range(2, 40):
        t = g[g["GW"] < week].groupby("team")["pts"].mean().rank(ascending=False, method="first")
        for team, r in t.items():
            rank[(team, week)] = r
    per = gw.groupby(["element", "GW"]).agg(name=("name", "first"), team=("team", "first"), position=("position", "first"), mins=("minutes", "sum"),
                                              pts=("total_points", "sum"), value=("value", "max"), selected=("selected", "max"), xgi=("expected_goal_involvements", "sum")).reset_index()
    managers = per.groupby("GW")["selected"].sum() / 15.0
    rows = []
    for el, f in per.groupby("element"):
        f = f.set_index("GW").sort_index()
        for w in range(5, 34):
            prev = f[f.index < w]
            if len(prev) < 3 or prev.index[-1] != w - 1 or prev.tail(3)["mins"].sum() < 180:
                continue
            fut = f[(f.index >= w) & (f.index <= w + 4)]
            if len(fut) < 3:
                continue
            price = prev["value"].iloc[-1]
            rows.append({"season": season, "element": el, "name": f["name"].iloc[0], "gw": w, "position": f["position"].iloc[0], "team": f["team"].iloc[-1],
                         "price": price / 10, "cheap": price <= CHEAP[f["position"].iloc[0]], "big": rank.get((f["team"].iloc[-1], w), 20) <= 6,
                         "own": 100 * prev["selected"].iloc[-1] / managers.get(w - 1, np.nan), "pts3": prev.tail(3)["pts"].sum(), "xgi3": prev.tail(3)["xgi"].sum(),
                         "ppw_next": fut["pts"].sum() / len(fut), "price_change_next": (fut["value"].iloc[-1] - price) / 10})
    df = pd.DataFrame(rows)
    df["base"] = df.groupby(["gw", "position"])["ppw_next"].transform("mean")
    df["lift"] = df["ppw_next"] - df["base"]
    df["pts_per_m"] = df["ppw_next"] * 5 / df["price"]
    return df


def summarise(df):
    out = {}
    for (cheap, big), g in df.groupby(["cheap", "big"]):
        name = f"{'cheap' if cheap else 'not cheap'} at {'big' if big else 'other'} club"
        out[name] = {"n": int(len(g)), "ppw": round(float(g["ppw_next"].mean()), 2), "lift": round(float(g["lift"].mean()), 2),
                     "se": round(float(g["lift"].std() / np.sqrt(len(g))), 2), "pts_per_m_5gw": round(float(g["pts_per_m"].mean()), 2),
                     "price_change_5gw": round(float(g["price_change_next"].mean()), 2), "hit5": round(float((g["ppw_next"] >= 5).mean()), 2)}
    cb = df[df["cheap"] & df["big"]]
    co = df[df["cheap"] & ~df["big"]]
    for label, frame, m in (("cheap big, owned <10%", cb, cb["own"] < 10), ("cheap big, owned 10%+", cb, cb["own"] >= 10),
                            ("cheap big, producing (15+ pts or xGI 1.0+ in 3)", cb, (cb["pts3"] >= 15) | (cb["xgi3"] >= 1.0)),
                            ("cheap other, producing (15+ pts or xGI 1.0+ in 3)", co, (co["pts3"] >= 15) | (co["xgi3"] >= 1.0))):
        g = frame[m]
        out[label] = {"n": int(len(g)), "ppw": round(float(g["ppw_next"].mean()), 2), "lift": round(float(g["lift"].mean()), 2),
                      "se": round(float(g["lift"].std() / np.sqrt(max(len(g), 1))), 2), "pts_per_m_5gw": round(float(g["pts_per_m"].mean()), 2),
                      "price_change_5gw": round(float(g["price_change_next"].mean()), 2), "hit5": round(float((g["ppw_next"] >= 5).mean()), 2)}
    return out


def main():
    allres = {}
    for season in SEASONS:
        df = build(season)
        res = summarise(df)
        allres[season] = res
        print(f"\n{season} (regulars, next five GWs; lift = vs same-position regulars that week)")
        for k, v in res.items():
            print(f"  {k:<28} n={v['n']:<5} {v['ppw']:>5} pts/wk  lift {v['lift']:+.2f} ±{v['se']}  {v['pts_per_m_5gw']:>5} pts per £m  price {v['price_change_5gw']:+.2f}m  5+/wk {100 * v['hit5']:.0f}%")
        cb = df[df["cheap"] & df["big"]].groupby(["name", "team", "position"]).agg(weeks=("gw", "count"), first_gw=("gw", "min"), price=("price", "min"), lift=("lift", "mean")).reset_index()
        print("  top examples (weeks qualifying, first GW, price, mean lift): " + ", ".join(f"{r['name']} ({r['team']}, {r['position']}, £{r['price']}, GW{r['first_gw']}, {r['lift']:+.1f})" for _, r in cb[cb["weeks"] >= 5].nlargest(6, "lift").iterrows()))
    with open(OUTPUT_FILE, "w") as f:
        json.dump(allres, f, indent=2)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
