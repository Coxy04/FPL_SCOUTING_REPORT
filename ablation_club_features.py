"""Club strength in the points model, and as a first-wave screen filter. Nathan, 2026-12-01:
"can we incorporate this into the model?" after elite_model_upgrade.py showed hot streaks at
bottom-third clubs fade (next-5 lift -0.06/+0.22) while top-third clubs keep going (+1.07/+0.54).

The model already sees recent team xG form (6 matches). Candidates add the table itself, as of the
gameweek: points per game, goals for and against per game, and league-position rank, all from
matches finished before it. Same replay harness and arms as the other ablations.
Part 2 tests the first-wave screen with bottom-third clubs removed, on both archived seasons.
"""
import json

import numpy as np
import pandas as pd

from ablation_ppg_features import CUTOFFS, DROP_FEATURES, FIXTURE_LEVEL, HORIZON, fit, mean_of, predict, score_five_week
from backtest_model import build_archive_rows, cross_position_metrics
from breakout_rules_history import build as build_rules_rows
from fpl_ml_model import POSITION_FEATURES, POSITION_MAP, ensure_utf8_stdout, load_prior_season_archive

OUTPUT_FILE = "fpl_ml_club_ablation.json"
PRIOR, CURRENT = ("2024-25", "2024"), ("2025-26", "2025")
CLUB = ["club_ppg", "club_gf_pg", "club_ga_pg", "club_rank"]
BASE = [f for f in POSITION_FEATURES if f not in DROP_FEATURES]
ARMS = {"base": BASE, "+club": BASE + CLUB}


def club_table(season):
    gw = load_prior_season_archive(season)[0]
    for c in ("team_h_score", "team_a_score"):
        gw[c] = pd.to_numeric(gw[c], errors="coerce")
    g = gw.drop_duplicates(["team", "fixture"])[["team", "GW", "was_home", "team_h_score", "team_a_score"]].dropna().copy()
    g["gf"] = np.where(g["was_home"], g["team_h_score"], g["team_a_score"])
    g["ga"] = np.where(g["was_home"], g["team_a_score"], g["team_h_score"])
    g["pts"] = np.select([g["gf"] > g["ga"], g["gf"] == g["ga"]], [3, 1], 0)
    rows = []
    for week in range(1, 40):
        past = g[g["GW"] < week].groupby("team").agg(ppg=("pts", "mean"), gf=("gf", "mean"), ga=("ga", "mean"))
        if past.empty:
            continue
        past["rank"] = past["ppg"].rank(ascending=False)
        for team, r in past.iterrows():
            rows.append({"team_name": team, "gw": week, "club_ppg": r["ppg"], "club_gf_pg": r["gf"], "club_ga_pg": r["ga"], "club_rank": r["rank"]})
    return pd.DataFrame(rows)


def with_club(rows, season):
    rows = rows.merge(club_table(season), on=["team_name", "gw"], how="left")
    rows["club_ppg"] = rows["club_ppg"].fillna(1.4); rows["club_gf_pg"] = rows["club_gf_pg"].fillna(1.4)
    rows["club_ga_pg"] = rows["club_ga_pg"].fillna(1.4); rows["club_rank"] = rows["club_rank"].fillna(10.5)
    return rows


def horizon_rows(current, cutoff):
    window = current[(current["gw"] > cutoff) & (current["gw"] <= cutoff + HORIZON)].copy()
    first = window.sort_values("gw").groupby("current_id").head(1).set_index("current_id")
    first = first[first["gw"] == cutoff + 1]
    window = window[window["current_id"].isin(first.index)]
    player_level = [c for c in POSITION_FEATURES + CLUB if c not in FIXTURE_LEVEL]
    return window[["current_id", "gw", "total_points", "position"] + FIXTURE_LEVEL].merge(first[player_level], left_on="current_id", right_index=True, how="left")


def replay(prior, current):
    nw, fw = {a: [] for a in ARMS}, {a: [] for a in ARMS}
    for cutoff in CUTOFFS:
        train_all = pd.concat([prior[prior["actual_minutes"] > 0], current[(current["gw"] <= cutoff) & (current["actual_minutes"] > 0)]], ignore_index=True)
        test_all = current[(current["gw"] > cutoff) & (current["gw"] <= cutoff + HORIZON) & (current["actual_minutes"] > 0)]
        hrows = horizon_rows(current, cutoff)
        line = f"N={cutoff:<2}"
        for arm, feats in ARMS.items():
            frames, per_list = [], []
            for pos in POSITION_MAP.values():
                train = train_all[train_all["position"] == pos]
                if len(train) < 50:
                    continue
                model = fit(train, pos, feats)
                test = test_all[test_all["position"] == pos]
                if len(test) >= 5:
                    frames.append(pd.DataFrame({"gw": test["gw"].to_numpy(), "position": pos, "pred": predict(model, test, pos, feats), "actual": test["total_points"].to_numpy()}))
                pr = hrows[hrows["position"] == pos]
                if len(pr):
                    pr = pr.assign(pred=predict(model, pr, pos, feats))
                    per = pr.groupby("current_id").agg(actual=("total_points", "sum"), minutes=("minutes", "first"), pred=("pred", "sum"))
                    per["position"] = pos
                    per_list.append(per.reset_index())
            nw[arm].append(cross_position_metrics(frames))
            fw[arm].append(score_five_week(pd.concat(per_list, ignore_index=True), "pred"))
            line += f" | {arm} {nw[arm][-1]['spearman_pool']:.3f}/{fw[arm][-1]['rho_cross']:.3f}"
        print(line)
    return {arm: {"next_week_rho": mean_of(r["spearman_pool"] for r in nw[arm]), "next_week_top10": mean_of(r["top10_actual_mean"] for r in nw[arm]),
                  "five_week_rho": mean_of(r["rho_cross"] for r in fw[arm]), "five_week_top15": mean_of(r["top15_actual_cross"] for r in fw[arm]),
                  "beats_base_next": sum(1 for a, b in zip(nw[arm], nw["base"]) if (a["spearman_pool"] or 0) > (b["spearman_pool"] or 0)),
                  "beats_base_five": sum(1 for a, b in zip(fw[arm], fw["base"]) if a["rho_cross"] > b["rho_cross"])} for arm in ARMS}


def screen_test():
    out = {}
    for season in ("2024-25", "2025-26"):
        df = build_rules_rows(season)
        clubs = club_table(season)
        gw = load_prior_season_archive(season)[0][["element", "GW", "team"]].drop_duplicates(["element", "GW"]).rename(columns={"GW": "gw", "team": "team_name"})
        df = df.merge(gw, on=["element", "gw"], how="left").merge(clubs, on=["team_name", "gw"], how="left")
        df["base"] = df[df["regular"]].groupby(["gw", "position"])["ppw_next"].transform("mean")
        df["base"] = df.groupby(["gw", "position"])["base"].transform("max")
        fw = df["regular"] & (df["own"] < 15) & (df["xgi3"] >= 1.0) & (df["bps3"] >= 60) & (df["flow_pct"] > 0)
        bottom = df["club_rank"] > 13.5
        res = {}
        for name, m in (("first_wave", fw), ("first_wave_excl_bottom_third", fw & ~bottom), ("first_wave_bottom_third_only", fw & bottom)):
            g = df[m & df["base"].notna()]
            lift = g["ppw_next"] - g["base"]
            res[name] = {"n": int(len(g)), "ppw": round(float(g["ppw_next"].mean()), 2), "lift": round(float(lift.mean()), 2), "se": round(float(lift.std() / np.sqrt(len(g))), 2), "hit": round(float((g["ppw_next"] >= 5).mean()), 2)}
        out[season] = res
        print(f"  {season}: " + "  ".join(f"{k}: n={v['n']} lift {v['lift']:+.2f} ±{v['se']} hit {100 * v['hit']:.0f}%" for k, v in res.items()))
    return out


def main():
    print("Building archive rows with club table...")
    prior = with_club(build_archive_rows(*PRIOR, include_unplayed=True), PRIOR[0])
    current = with_club(build_archive_rows(*CURRENT, include_unplayed=True), CURRENT[0])
    print("Part 1, points model (cells: next-week rho / five-week rho)")
    model = replay(prior, current)
    for arm, s in model.items():
        print(f"  {arm:<6} next-week {s['next_week_rho']} (top-10 {s['next_week_top10']}, beats base {s['beats_base_next']}/8) | five-week {s['five_week_rho']} (top-15 {s['five_week_top15']}, beats base {s['beats_base_five']}/8)")
    print("\nPart 2, first-wave screen with and without bottom-third clubs")
    screen = screen_test()
    with open(OUTPUT_FILE, "w") as f:
        json.dump({"model": model, "screen": screen}, f, indent=2)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
