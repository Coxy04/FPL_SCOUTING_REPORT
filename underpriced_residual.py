"""Does the model already price in 'cheap, producing, big club'? (underpriced_study.py showed the
group beat same-position regulars in 2023-24, 2024-25 and 2025-26.) If the model's five-week
forecast already rates them correctly there is nothing to add.

Replay (bench_weight_replay.forecasts: trained on the prior season + this season to the cutoff,
5-week forecast per player) at eight cutoffs in 2024-25 and 2025-26. For regulars at each cutoff:
actual points over the next five minus the forecast, by group. A group the model under-rates shows a
positive residual consistently; then (and only then) a ranking adjustment is worth testing.
"""
import numpy as np
import pandas as pd

from backtest_model import build_archive_rows
from bench_weight_replay import forecasts
from fpl_ml_model import ensure_utf8_stdout
from underpriced_study import CHEAP, build as build_flags

SEASONS = [(("2023-24", "2023"), ("2024-25", "2024")), (("2024-25", "2024"), ("2025-26", "2025"))]
CUTOFFS = [5, 9, 13, 17, 21, 25, 29]


def main():
    for prior_spec, cur_spec in SEASONS:
        prior = build_archive_rows(*prior_spec, include_unplayed=True)
        cur = build_archive_rows(*cur_spec, include_unplayed=True)
        flags = build_flags(cur_spec[0])
        out = []
        for c in CUTOFFS:
            train = pd.concat([prior[prior["actual_minutes"] > 0], cur[(cur["gw"] <= c) & (cur["actual_minutes"] > 0)]], ignore_index=True)
            players, weekly = forecasts(train, cur, c)
            actual = weekly.groupby("current_id")["pts"].sum()
            weeks = weekly.groupby("current_id")["gw"].nunique()
            players["actual"] = players["current_id"].map(actual)
            players["weeks"] = players["current_id"].map(weeks)
            f = flags[flags["gw"] == c + 1][["element", "cheap", "big", "pts3", "xgi3"]].rename(columns={"element": "current_id"})
            m = players.merge(f, on="current_id")
            m = m[m["weeks"] >= 3]
            m["resid_pw"] = (m["actual"] - m["pred"]) / m["weeks"]
            m["producing"] = (m["pts3"] >= 15) | (m["xgi3"] >= 1.0)
            out.append(m)
        df = pd.concat(out, ignore_index=True)
        print(f"\n{cur_spec[0]}: actual minus model forecast, points per week, regulars over 7 cutoffs")
        for label, mask in (("all regulars", df["current_id"] == df["current_id"]),
                            ("cheap, big club, producing", df["cheap"] & df["big"] & df["producing"]),
                            ("cheap, other club, producing", df["cheap"] & ~df["big"] & df["producing"]),
                            ("cheap, big club, not producing", df["cheap"] & df["big"] & ~df["producing"]),
                            ("not cheap, big club, producing", ~df["cheap"] & df["big"] & df["producing"])):
            g = df[mask]
            print(f"  {label:<32} n={len(g):<5} residual {g['resid_pw'].mean():+.2f} ±{g['resid_pw'].std() / np.sqrt(max(len(g), 1)):.2f} per week")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
