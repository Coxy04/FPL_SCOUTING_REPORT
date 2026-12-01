"""When an established starter comes back, how often and how fast does his stand-in lose the place?
Nathan, 2026-12-01: "saliba will come back in for konsa at some point. How do we predict moves like that?"

Three seasons (2023-24 to 2025-26), per club and position, from every player's minutes each GW:
  established starter S  60+ minutes in 4 of his 5 played gameweeks before an absence
  absence                2+ consecutive gameweeks with 0 minutes while his club played
  return                 S's first gameweek back with any minutes
  stand-in R             same club and position, 60+ minutes in 2+ of the absence gameweeks, and NOT a
                         regular before it (60+ in at most 1 of the 5 gameweeks before the absence)
Reported: how many weeks after S's first minutes he is starting again (60+); whether R keeps
starting over the 4 gameweeks from S's return; and whether that depends on R's form while S was out
(points per game in the absence) or on S's price relative to R's.
"""
import json

import numpy as np
import pandas as pd

from fpl_ml_model import ensure_utf8_stdout, load_prior_season_archive

SEASONS = ["2023-24", "2024-25", "2025-26"]
OUTPUT_FILE = "fpl_ml_displacement.json"


def cases(season):
    gw = load_prior_season_archive(season)[0].copy()
    for c in ("minutes", "total_points", "value"):
        gw[c] = pd.to_numeric(gw[c], errors="coerce").fillna(0)
    per = gw.groupby(["element", "GW"]).agg(name=("name", "first"), team=("team", "first"), position=("position", "first"),
                                              mins=("minutes", "sum"), pts=("total_points", "sum"), value=("value", "max")).reset_index()
    team_gws = per.groupby("team")["GW"].apply(lambda s: sorted(set(s))).to_dict()
    out = []
    for (team, pos), grp in per.groupby(["team", "position"]):
        mins = grp.pivot_table(index="GW", columns="element", values="mins", aggfunc="sum").reindex(team_gws[team]).fillna(0)
        pts = grp.pivot_table(index="GW", columns="element", values="pts", aggfunc="sum").reindex(team_gws[team]).fillna(0)
        price = grp.pivot_table(index="GW", columns="element", values="value", aggfunc="max").reindex(team_gws[team]).ffill()
        names = grp.drop_duplicates("element").set_index("element")["name"].to_dict()
        weeks = list(mins.index)
        for s in mins.columns:
            col = mins[s]
            i = 5
            while i < len(weeks) - 4:
                before = col.iloc[i - 5:i]
                if (before >= 60).sum() >= 4 and col.iloc[i] == 0 and col.iloc[i + 1] == 0:
                    j = i
                    while j < len(weeks) and col.iloc[j] == 0:
                        j += 1
                    if j >= len(weeks) - 4:
                        break
                    absence = list(range(i, j))
                    for r in mins.columns:
                        if r == s:
                            continue
                        rcol = mins[r]
                        if (rcol.iloc[i - 5:i] >= 60).sum() <= 1 and (rcol.iloc[absence] >= 60).sum() >= 2:
                            after = range(j, min(j + 4, len(weeks)))
                            s_start = next((k - j for k in range(j, min(j + 8, len(weeks))) if col.iloc[k] >= 60), None)
                            out.append({"season": season, "team": team, "position": pos, "starter": names[s], "stand_in": names[r],
                                        "absence_weeks": len(absence), "return_gw": int(weeks[j]),
                                        "starter_first_back_mins": int(col.iloc[j]),
                                        "weeks_until_starter_starts": s_start,
                                        "stand_in_starts_after": int((rcol.iloc[list(after)] >= 60).sum()), "after_weeks": len(after),
                                        "stand_in_ppg_absence": float(pts[r].iloc[absence][rcol.iloc[absence] > 0].mean()),
                                        "price_gap": float((price[s].iloc[i - 1] - price[r].iloc[j - 1]) / 10)})
                    i = j
                else:
                    i += 1
    return pd.DataFrame(out)


def main():
    df = pd.concat([cases(s) for s in SEASONS], ignore_index=True)
    df = df[df["position"] != "GK"].copy()
    df["kept_place"] = df["stand_in_starts_after"] >= 3
    df["lost_place"] = df["stand_in_starts_after"] <= 1
    print(f"{len(df)} outfield cases over three seasons (an established starter back after 2+ weeks out, with a stand-in who took the place)")
    print(f"\nStand-in over the 4 gameweeks from the starter's return: kept his place (3-4 starts) {df['kept_place'].mean():.0%}, "
          f"lost it (0-1 starts) {df['lost_place'].mean():.0%}, shared {1 - df['kept_place'].mean() - df['lost_place'].mean():.0%}")
    wk = df["weeks_until_starter_starts"]
    print(f"Starter's first 60+ start after his first minutes back: same week {(wk == 0).mean():.0%}, 1 week later {(wk == 1).mean():.0%}, "
          f"2-3 weeks {wk.isin([2, 3]).mean():.0%}, 4+ or not within 8 weeks {(wk.isna() | (wk >= 4)).mean():.0%}")
    sub_first = df["starter_first_back_mins"] < 60
    print(f"When the starter's first game back is off the bench ({sub_first.mean():.0%} of cases): stand-in lost his place {df.loc[sub_first, 'lost_place'].mean():.0%}; "
          f"when he goes straight back into the XI: {df.loc[~sub_first, 'lost_place'].mean():.0%}")
    df["form"] = pd.cut(df["stand_in_ppg_absence"], [-10, 3, 5, 100], labels=["under 3 ppg", "3-5 ppg", "5+ ppg"])
    print("\nBy the stand-in's form while the starter was out:")
    print(df.groupby("form", observed=True).agg(cases=("kept_place", "size"), kept=("kept_place", "mean"), lost=("lost_place", "mean")).round(2).to_string())
    df["gap"] = pd.cut(df["price_gap"], [-10, 0, 1.0, 100], labels=["starter cheaper/equal", "starter up to £1m dearer", "starter £1m+ dearer"])
    print("\nBy price gap (the club's and FPL's view of who is first choice):")
    print(df.groupby("gap", observed=True).agg(cases=("kept_place", "size"), kept=("kept_place", "mean"), lost=("lost_place", "mean")).round(2).to_string())
    print("\nBy position:")
    print(df.groupby("position").agg(cases=("kept_place", "size"), kept=("kept_place", "mean"), lost=("lost_place", "mean")).round(2).to_string())
    with open(OUTPUT_FILE, "w") as f:
        json.dump({"cases": int(len(df)), "kept": round(float(df["kept_place"].mean()), 3), "lost": round(float(df["lost_place"].mean()), 3),
                   "by_form": df.groupby("form", observed=True)["lost_place"].mean().round(3).to_dict(),
                   "by_gap": df.groupby("gap", observed=True)["lost_place"].mean().round(3).to_dict(),
                   "sub_first_lost": round(float(df.loc[sub_first, "lost_place"].mean()), 3), "xi_first_lost": round(float(df.loc[~sub_first, "lost_place"].mean()), 3)},
                  f, indent=2, default=str)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
