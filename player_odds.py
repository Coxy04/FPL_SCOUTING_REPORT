"""Player-level bookmaker odds for the next gameweek: anytime goalscorer, anytime assist and shots
on target, from The Odds API (US bookmakers), turned into per-player market expectations.

Why: every commercial expected-points service is built on these prices plus a minutes model; the
GW12 codebase review named them the biggest data gap. Our earlier odds test (ablation_odds.py)
used MATCH odds, which carry no player information, and found nothing.

What this produces, per player with a priced fixture in the target gameweek:
  p_goal_raw      1 / median anytime-scorer price across bookmakers (includes the bookmaker margin)
  xg_market       expected goals after removing the margin: lambda_i = -ln(1 - p_goal_raw), scaled
                  per team so the team's lambdas, weighted by each player's playing-time multiplier,
                  sum to its expected goals from match_model.py (fpl_ml_match_predictions.json); if
                  the match model has no line, scaled to the league-average 1.45 goals per team
  p_goal          1 - exp(-xg_market)
  xa_market       same treatment for the anytime-assist (Over 0.5) price, scaled to 0.75 x team xG
                  (FPL credits about three assists for every four goals)
  xsot_market     expected shots on target, sum of P(SOT >= k) over the quoted Over lines
  xpts_attack_market  FPL attacking points the market implies: goal points by position x
                  xg_market + 3 x xa_market. Not a full expected-points number (no appearance,
                  clean-sheet or bonus points), but the part a captaincy decision turns on.

Validation path (nothing here feeds the model yet): the snapshot goes into prediction_history/
and backtest_model.py's live scorecard ranks it against the model and the most-owned captain each
week. Four scored gameweeks before anything is adopted.

Usage: python player_odds.py            fetch (needs ODDS_API_KEY in the environment) and process
       python player_odds.py --cached   process the raw files already cached for the target GW
Raw responses are cached under odds_cache/player_props/gwNN/, one file per fixture, so re-running
never spends credits twice. Cost: 3 credits per fixture (one per market), 30 per gameweek.
"""
import difflib
import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd
import requests

from fpl_ml_model import make_session, PREDICTION_HISTORY_DIR, POSITION_MAP, ensure_utf8_stdout, get_json

API = "https://api.the-odds-api.com/v4/sports/soccer_epl"
MARKETS = "player_goal_scorer_anytime,player_assists,player_shots_on_target"
RAW_DIR = Path("odds_cache/player_props")
RAW_MAX_AGE_HOURS = 12
# Match odds (result + over/under 2.5) per fixture, for each side's expected goals and so its
# clean-sheet chance: P(clean sheet) = P(opponent scores 0) = exp(-opponent lambda) under the same
# Poisson fit odds_features.fit_lambdas uses on historic odds. UK books (Pinnacle, the exchanges
# and the high-street books), 2 credits a fixture. Nathan, 2026-12-12: "we can get odds on a clean sheet?"
MATCH_DIR = Path("odds_cache/match_odds")
CS_POINTS = {"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}
MATCH_PREDICTIONS_FILE = "fpl_ml_match_predictions.json"
LEAGUE_AVG_TEAM_GOALS = 1.45
ASSISTS_PER_GOAL = 0.75
GOAL_POINTS = {"GK": 10, "DEF": 6, "MID": 5, "FWD": 4}
TEAM_MAP = {
    "Arsenal": "Arsenal", "Aston Villa": "Aston Villa", "Bournemouth": "Bournemouth", "Brentford": "Brentford",
    "Brighton and Hove Albion": "Brighton", "Chelsea": "Chelsea", "Coventry City": "Coventry City",
    "Crystal Palace": "Crystal Palace", "Everton": "Everton", "Fulham": "Fulham", "Hull City": "Hull City",
    "Ipswich Town": "Ipswich Town", "Leeds United": "Leeds", "Liverpool": "Liverpool", "Manchester City": "Man City",
    "Manchester United": "Man Utd", "Newcastle United": "Newcastle", "Nottingham Forest": "Nott'm Forest",
    "Tottenham Hotspur": "Spurs", "Sunderland": "Sunderland",
}


def normalise(name):
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z ]", "", name.lower()).strip()


def target_gameweek(session):
    """The next gameweek, its deadline, and the deadline of the one after it. A fixture belongs to
    the gameweek if it kicks off between the two. Without the lower bound, a run made while the
    previous gameweek was still being played also picked up its unplayed fixtures (1 Dec 2026:
    GW13 games filed under GW14, giving players two sets of odds and duplicated prediction rows)."""
    events = get_json(session, "bootstrap-static/")["events"]
    nxt = next(e for e in events if e["is_next"])
    following = next((e for e in events if e["id"] == nxt["id"] + 1), None)
    return nxt["id"], nxt["deadline_time"], (following or nxt)["deadline_time"]


def fetch_raw(gw, start, cutoff, key):
    out = RAW_DIR / f"gw{gw:02d}"
    out.mkdir(parents=True, exist_ok=True)
    events = requests.get(f"{API}/events", params={"apiKey": key}, timeout=30).json()
    events = [e for e in events if start <= e["commence_time"] < cutoff]
    fetched = 0
    for e in events:
        path = out / f"{e['id']}.json"
        # Prices move all week; a file older than RAW_MAX_AGE_HOURS is fetched again so the snapshot
        # reflects the market close to the deadline (3 credits a fixture each time).
        if path.exists() and (pd.Timestamp.now().timestamp() - path.stat().st_mtime) < 3600 * RAW_MAX_AGE_HOURS:
            continue
        r = requests.get(f"{API}/events/{e['id']}/odds", params={"apiKey": key, "regions": "us", "markets": MARKETS, "oddsFormat": "decimal"}, timeout=30)
        r.raise_for_status()
        d = r.json()
        d["fetched_at"] = pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        path.write_text(json.dumps(d), encoding="utf-8")
        fetched += 1
        print(f"  {e['home_team']} v {e['away_team']}: {len(d.get('bookmakers', []))} bookmakers (credits remaining {r.headers.get('x-requests-remaining')})")
    print(f"GW{gw}: {len(events)} fixtures, {fetched} newly fetched, raw files in {out}")
    return out


def fetch_match_odds(gw, start, cutoff, key):
    out = MATCH_DIR / f"gw{gw:02d}"
    out.mkdir(parents=True, exist_ok=True)
    events = requests.get(f"{API}/events", params={"apiKey": key}, timeout=30).json()
    events = [e for e in events if start <= e["commence_time"] < cutoff]
    for e in events:
        path = out / f"{e['id']}.json"
        if path.exists() and (pd.Timestamp.now().timestamp() - path.stat().st_mtime) < 3600 * RAW_MAX_AGE_HOURS:
            continue
        r = requests.get(f"{API}/events/{e['id']}/odds", params={"apiKey": key, "regions": "uk", "markets": "h2h,totals", "oddsFormat": "decimal"}, timeout=30)
        r.raise_for_status()
        path.write_text(json.dumps(r.json()), encoding="utf-8")
    print(f"  match odds: {len(events)} fixtures for GW{gw} in {out}")


def market_team_goals(gw, start=None, cutoff=None):
    """{(home, away) in FPL names: (home lambda, away lambda, bookmakers)} from cached match odds."""
    from odds_features import fit_lambdas
    out = {}
    for path in sorted((MATCH_DIR / f"gw{gw:02d}").glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if start and cutoff and not (start <= d.get("commence_time", start) < cutoff):
            continue
        home, away = d["home_team"], d["away_team"]
        h2h = {home: [], away: [], "Draw": []}
        over, under = [], []
        for b in d.get("bookmakers", []):
            for m in b["markets"]:
                if m["key"] == "h2h":
                    for o in m["outcomes"]:
                        if o["name"] in h2h:
                            h2h[o["name"]].append(o["price"])
                elif m["key"] == "totals":
                    for o in m["outcomes"]:
                        if o.get("point") == 2.5:
                            (over if o["name"] == "Over" else under).append(o["price"])
        if not all(h2h.values()) or not over or not under:
            continue
        inv = np.array([1 / median(h2h[home]), 1 / median(h2h["Draw"]), 1 / median(h2h[away])])
        ph, pd_, pa = inv / inv.sum()
        o, u = 1 / median(over), 1 / median(under)
        lh, la = fit_lambdas(ph, pd_, pa, o / (o + u))
        if np.isnan(lh):
            continue
        out[(TEAM_MAP.get(home, home), TEAM_MAP.get(away, away))] = (lh, la, len(h2h[home]))
    return out


def aggregate(raw_dir, start=None, cutoff=None):
    """Median price per (fixture, team, player, market, line) across bookmakers -> rows."""
    rows = []
    for path in sorted(raw_dir.glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if start and cutoff and not (start <= d.get("commence_time", start) < cutoff):
            continue
        home, away = TEAM_MAP.get(d["home_team"], d["home_team"]), TEAM_MAP.get(d["away_team"], d["away_team"])
        prices = {}
        for b in d.get("bookmakers", []):
            for m in b["markets"]:
                for o in m["outcomes"]:
                    if o.get("name") not in ("Yes", "Over"):
                        continue
                    prices.setdefault((o["description"], m["key"], o.get("point")), []).append(o["price"])
        for (player, market, point), ps in prices.items():
            rows.append({"fixture": path.stem, "home": home, "away": away, "kickoff": d["commence_time"], "player": player,
                         "market": market, "point": point, "price": median(ps), "books": len(ps)})
    return pd.DataFrame(rows)


def match_players(frame, elements, teams):
    """Bookmaker names -> FPL ids, searched within the two clubs of the fixture."""
    by_team = {}
    for e in elements:
        team = teams[e["team"]]
        by_team.setdefault(team, []).append(e)
    cache, unmatched = {}, set()

    def find(player, home, away):
        key = (player, home, away)
        if key in cache:
            return cache[key]
        target = normalise(player)
        best, best_score = None, 0.0
        for team in (home, away):
            for e in by_team.get(team, []):
                full = normalise(f"{e['first_name']} {e['second_name']}")
                web = normalise(e["web_name"])
                score = max(difflib.SequenceMatcher(None, target, full).ratio(),
                            1.0 if target == full else 0.0,
                            0.9 if target.split()[-1] == web and len(target.split()) > 1 else 0.0,
                            0.88 if web in target and len(web) > 4 else 0.0)
                if score > best_score:
                    best, best_score = e, score
        result = (best["id"], best["team"]) if best is not None and best_score >= 0.8 else (None, None)
        if result[0] is None:
            unmatched.add(player)
        cache[key] = result
        return result

    ids = frame.apply(lambda r: find(r["player"], r["home"], r["away"]), axis=1)
    frame = frame.assign(id=[i for i, _ in ids], team_id=[t for _, t in ids])
    return frame, sorted(unmatched)


def build_snapshot(gw, raw_dir, session, start=None, cutoff=None):
    boot = get_json(session, "bootstrap-static/")
    teams = {t["id"]: t["name"] for t in boot["teams"]}
    elements = boot["elements"]
    by_id = {e["id"]: e for e in elements}
    agg = aggregate(raw_dir, start, cutoff)
    if agg.empty:
        raise SystemExit("no priced outcomes found")
    agg, unmatched = match_players(agg, elements, teams)
    if unmatched:
        print(f"  unmatched bookmaker names ({len(unmatched)}): {', '.join(unmatched[:12])}{' ...' if len(unmatched) > 12 else ''}")
    agg = agg[agg["id"].notna()].copy()
    agg["id"] = agg["id"].astype(int)
    agg["team_name"] = agg["team_id"].map(teams)
    agg["was_home"] = agg["team_name"] == agg["home"]
    agg["opponent_name"] = np.where(agg["was_home"], agg["away"], agg["home"])
    agg["p"] = 1.0 / agg["price"]

    team_xg = {}
    if os.path.exists(MATCH_PREDICTIONS_FILE):
        for f in json.load(open(MATCH_PREDICTIONS_FILE))["fixtures"]:
            if f.get("event") == gw:
                team_xg[(f["home"], f["away"])] = (f["xg_home"], f["xg_away"])
    # The bookmakers' own expected goals, from match odds, replace the match model's where available:
    # they are both the scale for the scorer prices and the source of the clean-sheet chance.
    market_goals = market_team_goals(gw, start, cutoff)
    for key, (lh, la, _) in market_goals.items():
        team_xg[key] = (lh, la)
    cs_by_team = {}
    for (home, away), (lh, la) in team_xg.items():
        cs_by_team[home] = (float(np.exp(-la)), away, True)
        cs_by_team[away] = (float(np.exp(-lh)), home, False)

    # Bookmakers price every squad member, and forty 16/1 fringe prices add up to more than a
    # starter's worth of goals. Scaling the raw lambdas to the team's expected goals without
    # weighting by who actually plays crushed Haaland to 0.28 at home to Leeds. Weight each
    # player's lambda by his playing-time multiplier from the predictions file (recency-weighted
    # minutes, capped at 1) when matching the team total, exactly the "allowing for who usually
    # plays" step the public odds-based models describe.
    weights = {}
    if os.path.exists("fpl_ml_predictions.csv"):
        preds = pd.read_csv("fpl_ml_predictions.csv")
        preds = preds[preds["weeks_ahead"] == 1].drop_duplicates("id")
        if "playing_time_multiplier" in preds.columns:
            weights = preds.set_index("id")["playing_time_multiplier"].clip(0, 1).to_dict()

    out = []
    for (fixture, team), g in agg.groupby(["fixture", "team_name"]):
        home, away = g["home"].iloc[0], g["away"].iloc[0]
        xg_h, xg_a = team_xg.get((home, away), (LEAGUE_AVG_TEAM_GOALS, LEAGUE_AVG_TEAM_GOALS))
        goals_target = xg_h if team == home else xg_a
        goal = g[g["market"] == "player_goal_scorer_anytime"].drop_duplicates("id").set_index("id")
        assist = g[(g["market"] == "player_assists") & (g["point"] == 0.5)].drop_duplicates("id").set_index("id")
        sot = g[g["market"] == "player_shots_on_target"]
        lam = -np.log(1 - goal["p"].clip(upper=0.97))
        w = pd.Series({pid: weights.get(pid, 0.5) for pid in lam.index})
        weighted = float((lam * w).sum())
        k_goal = goals_target / weighted if weighted > 0 else 1.0
        lam_a = -np.log(1 - assist["p"].clip(upper=0.97)) if not assist.empty else pd.Series(dtype=float)
        w_a = pd.Series({pid: weights.get(pid, 0.5) for pid in lam_a.index}) if not assist.empty else pd.Series(dtype=float)
        weighted_a = float((lam_a * w_a).sum()) if not assist.empty else 0.0
        k_assist = (ASSISTS_PER_GOAL * goals_target) / weighted_a if weighted_a > 0 else 1.0
        xsot = sot.groupby("id")["p"].sum() if not sot.empty else pd.Series(dtype=float)
        for pid in set(goal.index) | set(assist.index) | set(xsot.index):
            e = by_id[pid]
            pos = POSITION_MAP[e["element_type"]]
            xg = float(lam.get(pid, 0.0) * k_goal)
            xa = float(lam_a.get(pid, 0.0) * k_assist) if pid in lam_a.index else 0.0
            p_cs = cs_by_team.get(team, (np.nan,))[0]
            attack = GOAL_POINTS[pos] * xg + 3 * xa
            out.append({
                "p_cs_team": round(p_cs, 3) if p_cs == p_cs else np.nan,
                "xpts_market": round(attack + CS_POINTS[pos] * (p_cs if p_cs == p_cs else 0) * weights.get(pid, 0.5), 3),
                "event": gw, "id": pid, "web_name": e["web_name"], "team_name": team, "position": pos,
                "opponent_name": g["opponent_name"].iloc[0], "was_home": bool(g["was_home"].iloc[0]),
                "p_goal_raw": round(float(goal["p"].get(pid, np.nan)), 4) if pid in goal.index else np.nan,
                "xg_market": round(xg, 3), "p_goal": round(1 - np.exp(-xg), 3),
                "p_assist_raw": round(float(assist["p"].get(pid, np.nan)), 4) if pid in assist.index else np.nan,
                "xa_market": round(xa, 3),
                "xsot_market": round(float(xsot.get(pid, np.nan)), 3) if pid in xsot.index else np.nan,
                "xpts_attack_market": round(GOAL_POINTS[pos] * xg + 3 * xa, 3),
                "books": int(goal["books"].get(pid, 0)) if pid in goal.index else 0,
                "team_goals_target": round(goals_target, 2), "margin_scale_goal": round(k_goal, 3),
            })
    # Keepers and defenders the scorer markets never price still have a clean-sheet value.
    priced = {r["id"] for r in out}
    for e in elements:
        pos = POSITION_MAP.get(e["element_type"])
        team = teams[e["team"]]
        if e["id"] in priced or pos not in ("GK", "DEF") or team not in cs_by_team or weights.get(e["id"], 0) < 0.5:
            continue
        p_cs, opp, home = cs_by_team[team]
        out.append({"p_cs_team": round(p_cs, 3), "xpts_market": round(CS_POINTS[pos] * p_cs * weights.get(e["id"], 0.5), 3),
                    "event": gw, "id": e["id"], "web_name": e["web_name"], "team_name": team, "position": pos, "opponent_name": opp,
                    "was_home": home, "p_goal_raw": np.nan, "xg_market": 0.0, "p_goal": 0.0, "p_assist_raw": np.nan, "xa_market": 0.0,
                    "xsot_market": np.nan, "xpts_attack_market": 0.0, "books": 0, "team_goals_target": np.nan, "margin_scale_goal": np.nan})
    snap = pd.DataFrame(out).sort_values(["books", "xpts_attack_market"], ascending=False).drop_duplicates("id")
    snap = snap.sort_values(["event", "xpts_attack_market"], ascending=[True, False])
    return snap


def snapshot_path(gw):
    return PREDICTION_HISTORY_DIR / f"odds_gw{gw:02d}.csv"


MARKET_COLUMNS = ["p_goal_market", "xg_market", "xa_market", "xpts_attack_market", "p_cs_market", "xpts_market"]


def attach(gw, snap):
    """Write the market columns onto this gameweek's rows in fpl_ml_predictions.csv and the archived
    prediction snapshot, so the dashboard, the team tool and the live scorecard all see them. Rows
    for other weeks (and unpriced players) get NaN; nothing downstream requires the columns."""
    cols = snap[["id", "p_goal", "xg_market", "xa_market", "xpts_attack_market", "p_cs_team", "xpts_market"]].rename(
        columns={"p_goal": "p_goal_market", "p_cs_team": "p_cs_market"}).drop_duplicates("id")
    for path, compression in ((Path("fpl_ml_predictions.csv"), None), (PREDICTION_HISTORY_DIR / f"gw{gw:02d}.csv.gz", "gzip")):
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame = frame.drop(columns=[c for c in MARKET_COLUMNS if c in frame.columns])
        merged = frame.merge(cols, on="id", how="left")
        mask = merged["event"] != gw
        merged.loc[mask, MARKET_COLUMNS] = np.nan
        merged.to_csv(path, index=False, compression=compression)
        print(f"  attached market columns to {path} ({int((~mask & merged['xg_market'].notna()).sum())} priced rows)")


def main():
    session = make_session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    gw, start, cutoff = target_gameweek(session)
    raw_dir = RAW_DIR / f"gw{gw:02d}"
    key = os.environ.get("ODDS_API_KEY")
    if "--cached" not in sys.argv:
        if not key:
            print("ODDS_API_KEY not set -- skipping the fetch" + (", processing cached files" if raw_dir.exists() else "; nothing to do"))
        else:
            fetch_raw(gw, start, cutoff, key)
            fetch_match_odds(gw, start, cutoff, key)
    if not raw_dir.exists() or not any(raw_dir.glob("*.json")):
        print(f"No raw player odds for GW{gw}; nothing written.")
        return
    snap = build_snapshot(gw, raw_dir, session, start, cutoff)
    PREDICTION_HISTORY_DIR.mkdir(exist_ok=True)
    snap.to_csv(snapshot_path(gw), index=False)
    print(f"GW{gw}: {len(snap)} players priced from {snap['books'].max()} bookmakers; saved {snapshot_path(gw)}")
    attach(gw, snap)
    top = snap.sort_values("xpts_market", ascending=False).head(12)[["web_name", "team_name", "position", "opponent_name", "p_goal", "p_cs_team", "xpts_market", "books"]]
    print(top.to_string(index=False))
    cs = snap.drop_duplicates("team_name").sort_values("p_cs_team", ascending=False)[["team_name", "opponent_name", "p_cs_team"]]
    print("Clean-sheet chance by team (bookmakers): " + ", ".join(f"{r.team_name} {r.p_cs_team:.0%}" for r in cs.itertuples() if r.p_cs_team == r.p_cs_team))


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
