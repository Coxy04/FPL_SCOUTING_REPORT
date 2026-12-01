"""The reverse of the buy signal: what predicts that a player people OWN is about to fall away?

Nathan, 2026-12-01: "can the same rule work in reverse with selling players? Surely thats as
important". His own sells went on to score 18 over five weeks against 8-10 for the elite's
(elite_study_deep.py), and 45% of them followed a run of under 6 points in three games.

History test, 2024-25 and 2025-26: for every outfield player owned by 5%+ of managers at GW g
(features from the three gameweeks before), points per week over the next five versus every other
5%+-owned player of the same position that week. A good SELL signal has a NEGATIVE lift.
  heavy_outflow        the week's biggest net sales (bottom 2% of transfer balance)
  minutes_drop         minutes over the last three under 75% of the three before
  outflow_minutes      net outflow AND a minutes drop
  xgi_fall             regular, chances (xGI) over the last three under 60% of the three before
  blank_run            regular, under 6 points over the last three (Nathan's usual trigger)
  outflow_blank        net outflow AND a blank run
  overperformer        regular, goals+assists ahead of xGI by 1.0+ over three (running hot)
  price_falling        price down over the last two gameweeks
Also this season's elite sells (5+ of the 150 elite managers net-selling in one week), from the
elite panel: what those players scored next versus other owned players.
"""
import json

import numpy as np
import pandas as pd

from fpl_ml_model import ensure_utf8_stdout, load_prior_season_archive

SEASONS = ["2024-25", "2025-26"]
OUTPUT_FILE = "fpl_ml_sell_rules.json"
OWNED = 5.0


def build(season):
    gw = load_prior_season_archive(season)[0].copy()
    gw = gw[gw["position"].isin(["DEF", "MID", "FWD"])]
    for c in ("expected_goal_involvements", "minutes", "total_points", "goals_scored", "assists", "selected", "transfers_balance", "value"):
        gw[c] = pd.to_numeric(gw[c], errors="coerce").fillna(0)
    per = gw.groupby(["element", "GW"]).agg(position=("position", "first"), xgi=("expected_goal_involvements", "sum"), mins=("minutes", "sum"),
                                              pts=("total_points", "sum"), ret=("goals_scored", "sum"), ast=("assists", "sum"),
                                              selected=("selected", "max"), flow=("transfers_balance", "sum"), value=("value", "max")).reset_index()
    managers = per.groupby("GW")["selected"].sum() / 15.0
    rows = []
    for el, f in per.groupby("element"):
        f = f.set_index("GW").sort_index()
        for g in range(7, 34):
            prev = f[f.index < g]
            if len(prev) < 6 or prev.index[-1] != g - 1:
                continue
            a, b = prev.tail(3), prev.iloc[-6:-3]
            fut = f[(f.index >= g) & (f.index <= g + 4)]
            if len(fut) < 3:
                continue
            n = managers.get(g - 1, np.nan)
            rows.append({"season": season, "element": el, "gw": g, "position": f["position"].iloc[0],
                         "own": 100 * prev["selected"].iloc[-1] / n, "flow_pct": 100 * prev["flow"].iloc[-1] / n,
                         "mins3": a["mins"].sum(), "mins_prev3": b["mins"].sum(), "xgi3": a["xgi"].sum(), "xgi_prev3": b["xgi"].sum(),
                         "pts3": a["pts"].sum(), "returns3": a["ret"].sum() + a["ast"].sum(),
                         "price_change_2gw": (prev["value"].iloc[-1] - prev["value"].iloc[-3]) / 10,
                         "ppw_next": fut["pts"].sum() / len(fut)})
    df = pd.DataFrame(rows)
    return df[df["own"] >= OWNED].copy()


def rules(df):
    regular = df["mins3"] >= 180
    outflow = df["flow_pct"] < 0
    heavy = df["flow_pct"] <= df.groupby("gw")["flow_pct"].transform(lambda s: s.quantile(0.02))
    mdrop = (df["mins_prev3"] >= 180) & (df["mins3"] < 0.75 * df["mins_prev3"])
    blank = regular & (df["pts3"] < 6)
    return {
        "heavy_outflow": heavy,
        "minutes_drop": mdrop,
        "outflow_minutes": outflow & mdrop,
        "xgi_fall": regular & (df["xgi_prev3"] >= 0.6) & (df["xgi3"] < 0.6 * df["xgi_prev3"]),
        "blank_run": blank,
        "outflow_blank": outflow & blank,
        "overperformer": regular & (df["returns3"] - df["xgi3"] >= 1.0),
        "price_falling": df["price_change_2gw"] < 0,
    }


def evaluate(df):
    base = df.groupby(["gw", "position"])["ppw_next"].mean().rename("base")
    df = df.join(base, on=["gw", "position"])
    out = {"_owned": {"n": int(len(df)), "ppw": round(float(df["ppw_next"].mean()), 2)}}
    for name, mask in rules(df).items():
        g = df[mask]
        if len(g) < 10:
            out[name] = {"n": int(len(g))}
            continue
        lift = g["ppw_next"] - g["base"]
        weekly = g.groupby("gw").apply(lambda d: (d["ppw_next"] - d["base"]).mean(), include_groups=False)
        out[name] = {"n": int(len(g)), "ppw": round(float(g["ppw_next"].mean()), 2), "lift": round(float(lift.mean()), 2),
                     "se": round(float(lift.std(ddof=1) / np.sqrt(len(lift))), 2), "weeks_below_owned": f"{int((weekly < 0).sum())}/{len(weekly)}"}
    return out


def elite_sells_this_season():
    """Elite net sells (5+) this season and what the players scored next, vs other 5%+ owned."""
    try:
        from collections import defaultdict
        import requests
        from elite_interest import ELITE_TIERS, build_panel
        from elite_study import TIERS, load_manager, load_snapshots, sample_tier
        from fpl_ml_model import fetch_all_histories, get_json
    except Exception as exc:
        return {"error": str(exc)}
    s = requests.Session(); s.headers.update({"User-Agent": "Mozilla/5.0"})
    boot = get_json(s, "bootstrap-static/")
    teams = {t["id"]: t["name"] for t in boot["teams"]}
    for e in boot["elements"]:
        e["team_name"] = teams[e["team"]]
    last_gw = max(e["id"] for e in boot["events"] if e["finished"])
    net = defaultdict(lambda: defaultdict(int))
    for tier in ELITE_TIERS:
        for entry_id, _, _ in sample_tier(s, TIERS[tier], False):
            m = load_manager(s, entry_id, last_gw, False)
            chip_gws = {c["event"] for c in m["history"].get("chips", []) if c["name"] in ("wildcard", "freehit")}
            for t in m["transfers"]:
                if t["event"] not in chip_gws:
                    net[t["element_in"]][t["event"]] += 1
                    net[t["element_out"]][t["event"]] -= 1
    histories = fetch_all_histories(boot["elements"], s)
    snaps = load_snapshots()
    for gw, f in snaps.items():
        f["rank_in_pos"] = f.groupby("position")["predicted_points_5gw"].rank(ascending=False)
    panel = build_panel(boot, histories, get_json(s, "fixtures/"), net, snaps, list(range(3, last_gw - 1)), boot["total_players"], last_gw)
    panel = panel[panel["own_pct_prev"] >= OWNED].copy()
    panel["ppw"] = panel["next5_pts"] / panel["next5_weeks"].clip(lower=1)
    panel["base"] = panel.groupby(["gw", "position"])["ppw"].transform("mean")
    sold = panel[panel["elite_net"] <= -5]
    return {"n": int(len(sold)), "ppw": round(float(sold["ppw"].mean()), 2), "lift": round(float((sold["ppw"] - sold["base"]).mean()), 2),
            "profile_sold": sold[["pts_last3", "xgi_last3", "mins_last3", "own_change_prev", "flow_prev_pct", "model_rank_in_pos"]].median().round(2).to_dict(),
            "profile_owned": panel[panel["elite_net"] > -5][["pts_last3", "xgi_last3", "mins_last3", "own_change_prev", "flow_prev_pct", "model_rank_in_pos"]].median().round(2).to_dict(),
            "examples": sold.sort_values("elite_net")[["gw", "web_name", "elite_net", "pts_last3", "ppw"]].head(12).round(2).to_dict("records")}


def main():
    res = {s: evaluate(build(s)) for s in SEASONS}
    print("Next-5 points per week vs other 5%+-owned players of the same position (NEGATIVE = good sell signal)")
    for s, r in res.items():
        print(f"\n{s}: owned players average {r['_owned']['ppw']} pts/wk")
        for name, v in r.items():
            if name.startswith("_") or "lift" not in v:
                continue
            print(f"  {name:<16} n={v['n']:<5} {v['ppw']:>5} pts/wk  lift {v['lift']:+.2f} ±{v['se']}  below owned average {v['weeks_below_owned']} weeks")
    print("\nThis season's elite sells (5+ of 150 net-selling in a week):")
    es = elite_sells_this_season()
    print(json.dumps(es, indent=1, default=str))
    res["elite_sells_2026_27"] = es
    with open(OUTPUT_FILE, "w") as f:
        json.dump(res, f, indent=2, default=str)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
