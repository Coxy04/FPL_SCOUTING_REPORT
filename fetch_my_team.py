"""Pulls Nathan's real FPL squad (not the model's own auto-picked tracking team -- see
pick_team.py/fpl_ml_team_history.jsonl for that) via FPL's public entry API, rates it as a
percentage of the model's own best-possible squad for the same budget, and searches for the best
combination of 1 and 2 transfers within his actual bank.

The transfer search is a proper joint MILP (same PuLP/CBC approach as pick_squad), not an ad-hoc
check of a handful of hand-picked candidates -- an earlier manual check of Anderson vs. Gomez as a
Tzolis replacement missed Gomez entirely because the price range searched by hand was too narrow.
Searching the full affordable player pool at once removes that whole class of mistake.

Runs server-side during the manual refresh. FPL's API sends no CORS headers, so this couldn't run
as browser JS on the GitHub Pages site directly -- that's a separate, deferred piece of work for
letting other people check their own team; this script only ever looks up Nathan's own team ID.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pulp
import requests

from fpl_ml_model import LEGACY_SEASON, make_session, POSITION_MAP, ensure_utf8_stdout, season_of
from pick_team import (
    BASE_URL,
    BENCH_WEIGHT,
    bench_weight,
    DISPLAY_COLUMNS,
    MAX_PER_CLUB,
    SQUAD_QUOTAS,
    STARTER_MAX,
    STARTER_MIN,
    load_nearest_players,
    pick_squad,
)

MY_TEAM_ID = 4340534
PREDICTIONS_FILE = Path("fpl_ml_predictions.csv")
OUTPUT_FILE = Path("my_fpl_team.json")
TOP_N_OPTIONS = 5
# Wildcard options specifically get a WIDER search than TOP_N_OPTIONS (which Nathan set for
# transfer scenarios). Justified by what building this turned up: the top wildcard squads are
# often within a few TENTHS of a point of each other (not the couple of points typical between
# transfer options), so a same-size search misses real, near-identical alternatives that use a
# different marquee player -- caught when a search of 5 surfaced Haaland in only 1, but widening
# to 15 found the true picture (2 of 15, best one only 0.11 pts back, effectively a coin flip).
WILDCARD_TOP_N_OPTIONS = 8
# This is a multi-week planning decision (use transfers now vs. bank them), not a single-gameweek
# call -- 5 gameweeks is deliberately the outlook here (wider than "My Team"'s own rating, which
# stayed at 3): long enough to judge whether a transfer's benefit holds up, short enough that the
# fixtures being weighed haven't drifted into guesswork.
HORIZON_GAMEWEEKS = 5
# Picking a starting XI and bench order is a THIS WEEK decision -- you set it again next gameweek,
# so a 5-gameweek total is the wrong number to plan a bench on. The best XI over five weeks and
# the best XI for the next match are genuinely different teams when fixtures diverge.
HORIZON_LINEUP = 1
# Tie-break only, same role as pick_squad's BENCH_WEIGHT -- makes the solver prefer fewer changes
# when two squads predict equally well, instead of recommending a pointless swap on a coin flip.
TRANSFER_PENALTY = 0.001
# The real cost of a transfer beyond your free allowance -- FPL's own rule, not a modeling choice.
HIT_COST_PER_TRANSFER = 4
# Predicted transfer gains are systematically too optimistic and must be discounted before being
# weighed against a hit. Two structural reasons, neither about football: pick_with_transfers takes
# the max over ~700 players, so it selects for players whose predictions are noisily HIGH, while
# the incumbents it sells are a fixed 15 with no such selection applied; and a hit costs -4 once
# while the gain is summed over the whole horizon, so any per-week bias gets multiplied.
#
# calibrate_transfer_gains.py measures the size of that gap by replaying the decision on last
# season's archive: 288 scenarios, incumbent squads at 84.7% of optimal (matching a real managed
# squad), predicted +19.72 -> realised +12.97. Re-run it to refresh this number; without it the
# tool recommended a -12 hit as its BEST option, which is what prompted measuring this at all.
TRANSFER_GAIN_SHRINKAGE = 0.66
# Shrinkage varies a lot by position, and the flat rate above is known wrong in both directions.
# Measured (90% CI): GK 0.55 [-0.13, 1.30], DEF 0.89 [0.66, 1.12], MID 0.57 [0.35, 0.82],
# FWD 0.08 [-0.33, 0.48]. DEF and FWD don't overlap at all -- defender swaps deliver roughly what
# the model predicts, forward swaps essentially don't (51% of them gained anything, a coin flip).
# Plausible reading: defender points lean on clean sheets, which are a team-level property the
# model's team-form features genuinely capture, while the gap between two decent forwards is
# mostly finishing variance the model can't see.
#
# These are PARTIALLY POOLED 50/50 with the overall rate rather than used raw: n<100 per position
# and a ratio-of-means estimate, so the extremes (especially FWD's 0.08) are not worth taking at
# face value yet. As live snapshots accumulate and the samples grow, the pooling weight should
# move toward the per-position numbers. GK stays effectively at the pooled rate -- its interval is
# too wide to say anything, though GK gains are so small it rarely changes a decision.
_MEASURED_BY_POSITION = {"GK": 0.55, "DEF": 0.89, "MID": 0.57, "FWD": 0.08}
POSITION_POOLING_WEIGHT = 0.5
TRANSFER_GAIN_SHRINKAGE_BY_POSITION = {
    position: round(
        POSITION_POOLING_WEIGHT * measured + (1 - POSITION_POOLING_WEIGHT) * TRANSFER_GAIN_SHRINKAGE, 3
    )
    for position, measured in _MEASURED_BY_POSITION.items()
}
# A hit has to beat the best hit-free option by this margin before it's worth recommending.
# The calibration's own sub-slices disagree by roughly this much: on a live example the 3-transfer
# option came out at +13.2 using the overall 0.66, +12.4 using per-transfer-count shrinkages, and
# +14.2 using per-gain-size ones -- while the 2-transfer (free) option sat at +11.7 to +12.9. Those
# slices are noisy (n=96 each, non-monotonic, and gain-size is confounded with transfer count), so
# a sub-3-point edge for a hit is not a real edge. A hit is also irreversible and spends a transfer
# that would otherwise bank, so ties should break towards not taking it.
HIT_DECISION_MARGIN = 3.0
FREE_TRANSFER_CAP = 5
FIRST_TRANSFER_EVENT = 2  # GW1 is the initial squad -- no transfers possible, nothing to bank yet
ROLLOVER_CHIPS = {"wildcard", "freehit"}
# FPL 2026/27 gives two sets of four chips; the first set (wildcard, freehit, bboost, 3xc) is lost
# at the GW19 deadline. elite_study.py showed the top-100k tier had spent most of theirs by GW10.
# Nathan still held Bench Boost and Free Hit on 2026-12-01 with no blank or double before GW19,
# so the question is "which single ordinary week", decided week by week as the horizon rolls.
FIRST_CHIP_SET_LAST_EVENT = 19
FIRST_SET_CHIPS = {"wildcard": "Wildcard", "freehit": "Free Hit", "bboost": "Bench Boost", "3xc": "Triple Captain"}
# "Play now" only when this week beats the next-best visible week by at least this much. Week-to-
# week chip values move by a point or two from prediction noise alone (GW13: Free Hit 19.2 vs 17.9
# the week after), and a shrinking window should not fire a chip on a coin-flip. Judgement, same
# scale as CHURN_MARGIN; once GW19 is visible the comparison is complete and the margin is dropped.
FIRST_SET_PLAY_NOW_MARGIN = 1.5

# Flag the most- and least-backed decile of THIS week's players, rather than an absolute
# net-transfer rate. See compute_price_pressure for why the absolute version had to be abandoned.
PRICE_PRESSURE_DECILE = 0.10
PRICE_MIN_OWNERS = 1000

# How many weeks of banking to evaluate. Capped at 2 because it leans on predictions further out,
# and the horizon stops at 5 precisely because they stop being trustworthy past that.
MAX_BANK_WEEKS = 2
# EXTRA discount on a deferred gain, on top of the per-position shrinkage every move already gets.
# A banked move carries the same optimiser's curse as an immediate one PLUS an assumption an
# immediate move never makes: that today's view of next week survives to next week.
#
# calibrate_hold_value.py measured it on 440 paired scenarios where both arms spend the SAME number
# of transfers over the SAME weeks and end with none banked, so only the timing differs. Deferred
# gains realised 0.53 of their projection against 0.71 for immediate ones -- a relative 0.75.
#
# But the headline is not the number to ship, because the calibration mostly measures a regime this
# tool is rarely in. Its mean raw gain is +19.6 and only 17% of pairs sit below +11, while a typical
# live week here offers +5 to +11. In that low-gain slice the relative rate is far harsher (0.35,
# n=76) and banking actually LOST by 1.4 pts. So this is partially pooled 50/50 between the two,
# exactly as TRANSFER_GAIN_SHRINKAGE_BY_POSITION is, rather than trusting either a noisy 76-scenario
# slice or a headline measured somewhere else: 0.5*0.35 + 0.5*0.75 = 0.55.
HOLD_GAIN_SHRINKAGE = 0.55
# Banking must clear the best act-now option by this margin before it is recommended. The measured
# hold edge is +0.70 pts with a 90% CI of [-0.99, +2.24] -- i.e. statistically indistinguishable
# from zero, and holding won only 49% of pairs. A sub-2-point edge for banking is therefore not an
# edge at all, it is the width of the measurement. Same reasoning as HIT_DECISION_MARGIN.
HOLD_DECISION_MARGIN = 2.0

# Stability rules. Measured on the archived snapshots (SEASON_REVIEW_GW1-6.md, "why the algorithm
# changes"): the model's view of the SAME gameweek moves ~0.65 pts per startable player between two
# weekly runs, rank correlation among startable players is only ~0.5 run-to-run, and 7 of the top 20
# change every week. The optimiser then turns 0.1-pt differences into discrete "sell X" calls. So:
# - a new recommended move must beat LAST run's recommended move (if still available) by
#   CHURN_MARGIN net points before the recommendation changes. 1.5 is half the ~3-pt noise on a
#   discounted 5-GW transfer gain; a design constant in the same spirit as HIT_DECISION_MARGIN, not
#   yet calibrated by replay.
# - players bought within the last RECENT_BUY_WEEKS gameweeks are not offered for sale unless FPL
#   has flagged them (status not 'a', or chance of playing below 100). Flip-flopping on a recent buy
#   costs a transfer each way for a gain the model can't resolve; an injury is a different matter.
CHURN_MARGIN = 1.5
RECENT_BUY_WEEKS = 3
HISTORY_FILE = Path("my_fpl_team_history.jsonl")
# Set per run in main() to the owned ids protected by the recent-buy rule; pick_with_transfers reads
# it. Module-level so every search path (transfer scenarios, bank plans) honours it without threading
# a parameter through each call. Only ever applied to ids in the CURRENT squad, so from-scratch
# wildcard/free-hit searches (current_ids empty) are unaffected.
LOCKED_IDS = set()
# Selling price per owned player id (FPL's sell-at-half-the-rise rule), set in main. The transfer
# MILP must charge a KEPT player what he would refund if sold, not his listed price: the budget's
# right-hand side is bank + selling value, so charging listed prices on the left understated the
# budget by the whole selling shortfall (£1.3m in GW12) and rejected affordable moves.
SELLING_PRICES = {}
# --target NAME [NAME ...]: players the transfer search must bring in (or keep, if owned). Pairs with
# --keep: "what is the best way to get Isak in, keeping my three defenders" is one run, not a guess.
TARGET_IDS = set()

# Rolling window (in weeks) used to judge Wildcard timing -- see evaluate_chip_timing. Set equal
# to the model's own horizon: a wildcard's whole case rests on a gap that persists across the
# window the model can actually see, and there is no visibility to judge a longer one anyway.
WILDCARD_WINDOW = HORIZON_GAMEWEEKS

# Nathan's mini-league, for gauging how contested a transfer target is among the managers he's
# actually competing with -- see fetch_league_ownership. Same convention as MY_TEAM_ID: a personal
# account fact, hardcoded rather than passed around, since this tool only ever runs for Nathan.
MY_LEAGUE_ID = 1026520
# None = every rival in the league (his is 11 entries, small enough that "top 5" was an arbitrary
# cut with no reason behind it -- caught when he pointed out the league has more members than that).
# The cap exists only as a safety net against hammering the API with picks requests for a genuinely
# huge public league, not as a considered choice of how many rivals matter.
LEAGUE_TOP_N = None
LEAGUE_MAX_RIVALS = 20


def fetch_current_squad(session, team_id):
    entry = session.get(f"{BASE_URL}/entry/{team_id}/", timeout=30).json()
    event = entry["current_event"]
    picks_data = session.get(f"{BASE_URL}/entry/{team_id}/event/{event}/picks/", timeout=30).json()
    return entry, event, picks_data


def compute_selling_prices(session, team_id, picks, elements_by_id):
    """What each owned player would ACTUALLY sell for, which is not their listed price.

    FPL returns the purchase price plus half of any subsequent rise, rounded down to 0.1m; a price
    fall is absorbed in full. Valuing a squad at listed prices therefore overstates the budget and
    lets the optimiser propose transfers that don't actually fit -- the failure this was added to
    fix, after a recommended move turned out to be unaffordable in the app.

    `selling_price` exists only on FPL's authenticated /my-team/ endpoint, but it's derivable from
    public data: cost_change_start gives the move since the season began, so a player never
    transferred in was bought at now_cost - cost_change_start, and /entry/{id}/transfers/ carries
    element_in_cost for anyone bought since (latest purchase wins if bought more than once)."""
    transfers = session.get(f"{BASE_URL}/entry/{team_id}/transfers/", timeout=30).json()
    purchase_by_element = {}
    for transfer in sorted(transfers, key=lambda t: t.get("event", 0)):
        purchase_by_element[transfer["element_in"]] = transfer["element_in_cost"]

    selling = {}
    for pick in picks:
        element_id = pick["element"]
        element = elements_by_id.get(element_id)
        if element is None:
            continue
        now_cost = element["now_cost"]
        purchase = purchase_by_element.get(element_id, now_cost - element.get("cost_change_start", 0))
        profit = max(0, now_cost - purchase)
        # The min() is the loss half of the rule and is not redundant: a player whose price has
        # FALLEN has zero profit, so `purchase + 0` would hand back the original (higher) price and
        # invent money. Le Fee, bought at 6.0 and now 5.9, sells at 5.9.
        selling[element_id] = min(now_cost, purchase + profit // 2)
    return selling


def compute_price_pressure(bootstrap):
    """Flags who the market is about to reprice, so a transfer can be timed rather than just chosen.

    FPL moves a player's price off net transfers, so net transfer flow LEADS the price. Measured on
    the 2025-26 archive (ablation_price_trajectory.py), rate = transfers_balance / selected predicts
    the NEXT gameweek's price move with correlation 0.31 and a cleanly monotonic decile curve.

    Ranks within the current gameweek rather than against an absolute rate, which is not a detail.
    An absolute cut was tried first and had to be thrown out: transfer churn collapses as a season
    settles, so the same +/-0.06 threshold that flags a sane 8% of players as falling in GW20 flags
    68% of them in GW3. A flag that fires on two thirds of the league says nothing. Ranking within
    the week is self-normalising, and the predictive power survives it in every block of the season:

        top decile of the week    -> 12-16% rise next GW vs a ~2% base rate, 0.4% fall
        bottom decile of the week -> 15-26% fall next GW vs a 2.5-11.5% base rate, 0.3% rise

    Wrong-direction rates under 0.5% are what make this worth surfacing: the flag is rarely
    backwards, it just won't catch every real move.

    Emphatically NOT a points signal. The same ablation found price momentum worth +0.1% MAE --
    i.e. nothing -- as a model feature, and a plain ownership control beat both trajectory variants.
    The market predicts its own prices, not the football, so this belongs on the timing of a move
    that was already chosen on merit, never on the choice itself.

    Two caveats. (1) transfers_*_event is the CURRENT window still filling up, while the calibration
    used complete windows; ranking makes this far less damaging than it would be for an absolute cut,
    since every player is equally under-counted, but the ordering can still be rough right after a
    deadline. (2) FPL reprices daily, so a weekly-resolution rate is a proxy for a faster process."""
    total_managers = bootstrap["total_players"]
    rates = {}
    for element in bootstrap["elements"]:
        owners = (float(element["selected_by_percent"]) / 100) * total_managers
        if owners < PRICE_MIN_OWNERS:
            # A near-unowned player's ratio is dominated by its tiny denominator -- the calibration
            # excluded these for the same reason rather than emitting confident noise.
            continue
        rates[element["id"]] = (element["transfers_in_event"] - element["transfers_out_event"]) / owners

    ordered = sorted(rates.values())
    if ordered:
        rise_cut = ordered[int(len(ordered) * (1 - PRICE_PRESSURE_DECILE))]
        fall_cut = ordered[int(len(ordered) * PRICE_PRESSURE_DECILE)]
    else:
        rise_cut = fall_cut = 0.0

    pressure = {}
    for element in bootstrap["elements"]:
        rate = rates.get(element["id"])
        direction = None
        if rate is not None:
            if rate >= rise_cut:
                direction = "rising"
            elif rate <= fall_cut:
                direction = "falling"
        pressure[element["id"]] = {
            "rate": round(rate, 4) if rate is not None else None,
            "direction": direction,
            "change_this_gw": element["cost_change_event"],
        }
    return pressure


def fetch_league_ownership(session, league_id, my_team_id, event, top_n=LEAGUE_TOP_N):
    """What fraction of the managers actually being competed against already own each player.

    `top_n=None` (the default) means every rival in the league, capped only at LEAGUE_MAX_RIVALS
    as a safety net against a genuinely huge public league, not as a considered "top N" cutoff --
    a small private league has no natural reason to look at only some of its rivals.

    Deliberately excludes Nathan's own entry -- the question this answers is about rivals, and
    including yourself would trivially show 100% on anything you already own, which tells you
    nothing about how contested a transfer target is.

    `event` should be the SAME locked gameweek already resolved for Nathan's own squad
    (fetch_current_squad's `event`) -- everyone in a league shares one deadline clock, so there's
    no need to re-resolve it per rival, and picks for that event exist the moment it locks, not
    only once it's been played.

    Both endpoints (league standings, another entry's picks) are public with no auth needed, same
    as Nathan's own team fetch -- confirmed against this actual league before building this.

    Returns None on any failure (bad league id, FPL API hiccup, an unexpected response shape)
    rather than raising -- an external league lookup going wrong should never take down the whole
    refresh over what is, after all, a nice-to-have."""
    try:
        standings = session.get(
            f"{BASE_URL}/leagues-classic/{league_id}/standings/", timeout=30
        ).json()
        league_name = standings.get("league", {}).get("name", "your league")
        rivals = [r for r in standings["standings"]["results"] if r["entry"] != my_team_id]
        rivals = rivals[:top_n or LEAGUE_MAX_RIVALS]
        if not rivals:
            return None

        counts = {}
        managers = []
        for rival in rivals:
            picks = session.get(
                f"{BASE_URL}/entry/{rival['entry']}/event/{event}/picks/", timeout=30
            ).json()["picks"]
            managers.append({"entry_name": rival["entry_name"], "rank": rival["rank"]})
            for pick in picks:
                counts[pick["element"]] = counts.get(pick["element"], 0) + 1

        n = len(rivals)
        ownership_pct = {pid: round(100 * count / n, 0) for pid, count in counts.items()}
        return {"league_name": league_name, "top_n": n, "managers": managers,
                "ownership_pct": ownership_pct}
    except (requests.RequestException, KeyError, ValueError) as exc:
        print(f"Warning: couldn't fetch league ownership for league {league_id} ({exc}); "
              f"skipping league ownership context.")
        return None


def compute_free_transfers(session, team_id, current_event):
    """Free transfers available going into `current_event`. FPL's public API has no field for
    this directly -- confirmed by checking /entry/{id}/ and /entry/{id}/history/, neither exposes
    it -- only the raw per-gameweek transfer counts this reconstructs it from. FPL's own rule: +1
    free transfer each gameweek, rolling over up to a cap of 5 (so you can bank up to 4 beyond the
    1 you'd get anyway); a gameweek played under Wildcard or Free Hit doesn't touch the running
    count at all, since those chips give unlimited free transfers for that week only."""
    history = session.get(f"{BASE_URL}/entry/{team_id}/history/", timeout=30).json()
    chip_events = {c["event"] for c in history.get("chips", []) if c.get("name") in ROLLOVER_CHIPS}

    free_transfers = 1
    for gw in sorted(history["current"], key=lambda e: e["event"]):
        event = gw["event"]
        if event < FIRST_TRANSFER_EVENT or event >= current_event or event in chip_events:
            continue
        remaining = max(0, free_transfers - gw["event_transfers"])
        free_transfers = min(FREE_TRANSFER_CAP, remaining + 1)
    return free_transfers


def pick_best_lineup(players):
    """Given a FIXED set of players (not choosing which 15 -- just which 11 start and who
    captains), finds the FPL-legal starting XI that maximizes predicted points."""
    prob = pulp.LpProblem("fpl_lineup", pulp.LpMaximize)
    starter = {p["id"]: pulp.LpVariable(f"start_{p['id']}", cat="Binary") for p in players}
    captain = {p["id"]: pulp.LpVariable(f"cap_{p['id']}", cat="Binary") for p in players}
    by_id = {p["id"]: p for p in players}

    # Captain term in the objective, same reasoning as pick_squad: the armband doubles a starter's
    # points, so a lineup that fields a 7-pt player over a 5-pt one is worth +4 not +2.
    prob += pulp.lpSum((starter[i] + captain[i]) * by_id[i]["predicted_points"] for i in starter)
    prob += pulp.lpSum(starter.values()) == 11
    prob += pulp.lpSum(captain.values()) == 1
    for i in starter:
        prob += captain[i] <= starter[i]
    for position in SQUAD_QUOTAS:
        starters_in_pos = pulp.lpSum(starter[i] for i in starter if by_id[i]["position"] == position)
        prob += starters_in_pos >= STARTER_MIN[position]
        prob += starters_in_pos <= STARTER_MAX[position]

    status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"Lineup optimization failed: {pulp.LpStatus[status]}")

    starter_ids = {i for i in starter if starter[i].value() == 1}
    captain_id = max(starter_ids, key=lambda i: by_id[i]["predicted_points"])
    return [{**by_id[i], "is_starter": i in starter_ids, "is_captain": i == captain_id} for i in by_id]


def pick_with_transfers(current_ids, current_value, bank, all_players, max_transfers, exclude_combos=()):
    """Same MILP family as pick_squad, plus one extra piece: at most `max_transfers` players in
    the new squad may be ones not already owned. Budget is bank + current squad value (selling any
    owned player refunds its current listed price) rather than a flat budget, so keeping a player
    costs nothing and swapping X for Y costs exactly Y's price minus X's against the bank -- this
    is what correctly prices "free to keep, real cost only on genuine changes."

    exclude_combos: previously-found sets of newly-bought player ids -- each one gets a cutting-
    plane constraint ("don't buy ALL of these same new players again") so a repeated call is
    forced to surface a genuinely different combination instead of re-finding the same optimum,
    which is how pick_top_transfer_scenarios below builds a ranked list of distinct options."""
    prob = pulp.LpProblem("fpl_transfers", pulp.LpMaximize)
    squad = {p["id"]: pulp.LpVariable(f"squad_{p['id']}", cat="Binary") for p in all_players}
    starter = {p["id"]: pulp.LpVariable(f"start_{p['id']}", cat="Binary") for p in all_players}
    captain = {p["id"]: pulp.LpVariable(f"cap_{p['id']}", cat="Binary") for p in all_players}
    by_id = {p["id"]: p for p in all_players}

    new_players_in = pulp.lpSum(squad[i] for i in squad if i not in current_ids)
    # Captain term -- see pick_squad for why. Without it a transfer search values a premium at 1x
    # and will happily sell the one player the armband keeps landing on.
    prob += (
        pulp.lpSum(
            (starter[i] + captain[i]) * by_id[i]["predicted_points"] + bench_weight(by_id[i]["position"]) * (squad[i] - starter[i]) * by_id[i]["predicted_points"]
            for i in squad
        )
        - TRANSFER_PENALTY * new_players_in
    )

    prob += pulp.lpSum(squad.values()) == 15
    def price(i):
        return SELLING_PRICES.get(i, by_id[i]["now_cost"]) if i in current_ids else by_id[i]["now_cost"]
    prob += pulp.lpSum(price(i) * squad[i] for i in squad) <= bank + current_value
    prob += pulp.lpSum(starter.values()) == 11
    prob += pulp.lpSum(captain.values()) == 1
    for i in squad:
        prob += starter[i] <= squad[i]
        prob += captain[i] <= starter[i]

    for position, quota in SQUAD_QUOTAS.items():
        prob += pulp.lpSum(squad[i] for i in squad if by_id[i]["position"] == position) == quota
    for position in SQUAD_QUOTAS:
        starters_in_pos = pulp.lpSum(starter[i] for i in squad if by_id[i]["position"] == position)
        prob += starters_in_pos >= STARTER_MIN[position]
        prob += starters_in_pos <= STARTER_MAX[position]

    for team_name in {p["team_name"] for p in all_players}:
        prob += pulp.lpSum(squad[i] for i in squad if by_id[i]["team_name"] == team_name) <= MAX_PER_CLUB

    prob += new_players_in <= max_transfers
    for i in LOCKED_IDS & set(current_ids):
        if i in squad:
            prob += squad[i] == 1  # recent buy, fit: not for sale this week (see RECENT_BUY_WEEKS)
    for i in TARGET_IDS:
        if i in squad and current_ids:  # only in the real-squad search, never the unconstrained wildcard pick
            prob += squad[i] == 1  # --target: must end up in the squad
    # Each excluded combo is (incoming ids, outgoing ids). Excluding on the incoming set alone --
    # the original version -- hid every alternative SALE for the same purchase: "Konsa -> De Cuyper"
    # was listed, "Ajayi -> De Cuyper" (identical value, different player kept) never was. Nathan
    # asked why Konsa, and the honest answer was a tie the listing had made invisible.
    for incoming, outgoing in exclude_combos:
        prob += (pulp.lpSum(squad[i] for i in incoming) + pulp.lpSum(1 - squad[i] for i in outgoing)
                 <= len(incoming) + len(outgoing) - 1)

    status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if pulp.LpStatus[status] != "Optimal":
        return None

    squad_ids = [i for i in squad if squad[i].value() == 1]
    starter_ids = {i for i in starter if starter[i].value() == 1}
    captain_id = max(starter_ids, key=lambda i: by_id[i]["predicted_points"])
    return [{**by_id[i], "is_starter": i in starter_ids, "is_captain": i == captain_id} for i in squad_ids]


def pick_top_transfer_scenarios(current_ids, current_value, bank, all_players, max_transfers, current_total, top_n=3):
    """The single best combination of transfers only shows you one option -- this repeats the
    search, excluding each previously-found combination of new players, to surface up to `top_n`
    genuinely distinct alternatives ranked by predicted gain. Stops early (rather than padding
    with weaker filler) once a candidate no longer actually beats the current squad, or once no
    further distinct feasible combination exists at all."""
    scenarios = []
    exclude_combos = []
    for _ in range(top_n):
        squad = pick_with_transfers(current_ids, current_value, bank, all_players, max_transfers, exclude_combos)
        if squad is None:
            break
        total = starting_total(squad)
        if total <= current_total:
            break
        new_ids = frozenset(p["id"] for p in squad if p["id"] not in current_ids)
        if not new_ids:
            break
        squad_ids = {p["id"] for p in squad}
        out_ids = frozenset(i for i in current_ids if i not in squad_ids)
        scenarios.append(squad)
        exclude_combos.append((new_ids, out_ids))
    return scenarios


def build_per_week_predictions(horizon=HORIZON_GAMEWEEKS):
    """{week: {player_id: predicted_points}} straight from the raw predictions file -- one real
    gameweek's own view, not the 5-week SUM `load_all_players()` hands everything else."""
    raw = pd.read_csv(PREDICTIONS_FILE)
    return {
        week: raw[raw["weeks_ahead"] == week].set_index("id")["predicted_points"].to_dict()
        for week in range(1, horizon + 1)
    }


def true_weekly_optimal_value(squad, per_week):
    """What a fixed 15-man squad is REALLY worth over the window: pick a FRESH best XI and
    captain from each week's own predictions, then sum the 5 weekly totals.

    starting_total's own shortcut -- one captain, chosen by highest 5-week SUM, doubling that
    whole sum once -- is what every squad-ranking search in this file actually optimises against,
    since a MILP needs a linear objective and "pick the best captain each of 5 weeks" isn't one.
    That shortcut is exact only when the SAME player happens to be the best starter in every
    single week. It understates a squad's true value whenever that varies -- caught when Nathan
    asked whether weekly re-captaining was accounted for, and measured directly: recomputing 8
    wildcard candidates this way moved each by +0.47 to +4.79 pts, NOT a constant, meaning the
    shortcut had already picked the wrong "best" squad. The two squads containing Haaland gained
    LEAST from the correction (+0.47, +1.85) versus the squads built around Fernandes/Gibbs-
    White/Saka/Palmer (+2.5 to +4.8) -- the more varied-fixture midfield quartet had more
    week-to-week captaincy value hiding in it than the shortcut could see, not less.

    Deliberately NOT used inside the search MILPs themselves (pick_squad, pick_with_transfers) --
    only as a post-hoc re-ranking of the handful of candidates they already found, which is cheap
    (a few pick_best_lineup calls per candidate) precisely because it skips re-solving the MILP
    with a genuinely non-linear per-week-captain objective. Confirmed separately that this barely
    matters for TRANSFER comparisons specifically (13-14 shared players between before/after, so
    the correction applies near-equally to both sides and mostly cancels in the net gain, ~0.5-0.6
    pts on live numbers) -- it is a full squad-vs-squad rebuild, like a wildcard, where most of the
    squad differs and the bias does not cancel."""
    total = 0.0
    for week, preds in per_week.items():
        week_squad = [{**p, "predicted_points": preds.get(p["id"], 0.0)} for p in squad]
        total += starting_total(pick_best_lineup(week_squad))
    return round(total, 2)


def pick_top_wildcard_squads(players, budget, top_n=WILDCARD_TOP_N_OPTIONS, per_week=None):
    """Top distinct from-scratch (wildcard) squads -- NOT pick_top_transfer_scenarios, even though
    a from-scratch build is technically "0 owned, up to 15 transfers". That function's cutting
    plane forces variety by excluding the full 15-man "new player" set, which is fine when
    transfers are genuinely being weighed against a real incumbent squad, but wrong here: from an
    empty squad, the marginal 15th pick is almost always an interchangeable ~0-point 4th-choice
    bench keeper, so the very first thing it tried excluding was that keeper alone -- five
    "distinct" options came back with an IDENTICAL starting XI and only the throwaway bench GK
    changed, which is not a choice a manager can actually act on. Caught by reading the output
    before shipping it, not by reasoning about the MILP in the abstract.

    Cuts on the STARTING XI (11 ids) instead: the constraint forces at least one previous starter
    out of the 15-man squad ENTIRELY, which necessarily changes who plays, not just who's benched.

    `per_week`, if given, re-ranks the found candidates by true_weekly_optimal_value instead of
    the search's own fixed-captain proxy -- see that function for why the proxy is not just
    slightly-off noise but can pick the wrong squad outright."""
    scenarios = []
    exclude_combos = []
    for _ in range(top_n):
        squad = pick_with_transfers(set(), 0, budget, players, 15, exclude_combos)
        if squad is None:
            break
        scenarios.append({"squad": squad, "total": starting_total(squad)})
        # Same (incoming, outgoing) shape as pick_with_transfers expects; a from-scratch build has no outgoing side.
        exclude_combos.append((frozenset(p["id"] for p in squad if p["is_starter"]), frozenset()))
    if per_week:
        for scenario in scenarios:
            scenario["true_total"] = true_weekly_optimal_value(scenario["squad"], per_week)
        scenarios.sort(key=lambda s: -s["true_total"])
    return scenarios


def starting_total(squad):
    return round(sum(p["predicted_points"] * (2 if p["is_captain"] else 1) for p in squad if p["is_starter"]), 2)


# How far the model's captain pick must beat the most-owned player in the XI before the
# recommendation follows the model rather than the crowd. The GW1-6 review measured the model's
# ranking skill among startable players at Spearman 0.05-0.15, and the model's own top pick earned
# 23 captain pts over GW2-5 against 37 for simply captaining Haaland, the game's most-captained
# player every week. A weak ranking signal should only override the crowd when it disagrees by
# more than its own noise. Calibrated by calibrate_captaincy.py on the archive (expanding-window
# replay of 2025-26, 35 decisions: model argmax vs highest-ownership captain vs this rule at each
# margin). Measured 2026-10-16: always-model 196 captain pts, always-template 204, rule at margin
# 0.75 -> 221, 1.0 -> 240, 1.5 -> 242, 2.0 -> 232, 3.0 -> 218. The curve clearly beats both pure
# strategies between 1 and 2 and peaks at 1.5, following the model in 11 of 35 weeks. One season
# is a small sample for a captain-points total, so the shape (a clear hump) is the evidence, not
# the second decimal. Re-run the script when the model changes materially.
CAPTAIN_TEMPLATE_MARGIN = 1.5


def recommend_captain(starters, all_players=None):
    """The captain decision for a fixed XI.

    The template captain is the single most-owned player IN THE GAME this week (passed in via
    all_players) -- that is exactly what calibrate_captaincy.py replayed, where "template" was each
    week's highest `selected` player (a Haaland/Salah-type asset the crowd actually captains). If
    that player is in the XI, the model only overrides him when it clears CAPTAIN_TEMPLATE_MARGIN.
    If he is NOT in the XI there is no calibrated crowd pick to defer to, and the recommendation is
    simply the model's top starter. A first version fell back to "most-owned player in your own XI",
    which is not what was calibrated and produced a captain ranked 9th of 11 in the XI because he
    happened to be popular -- Nathan called it out, correctly."""
    if not starters:
        return None
    model_pick = max(starters, key=lambda p: p["predicted_points"])
    pool = all_players if all_players else starters
    game_template = max(pool, key=lambda p: (p.get("ownership_pct") or 0.0))
    template_pick = next((p for p in starters if p["id"] == game_template["id"]), None)

    def brief(p):
        return {"id": p["id"], "web_name": p["web_name"], "predicted_points": round(p["predicted_points"], 2),
                "haul_prob": round(p.get("haul_prob") or 0.0, 3), "ownership_pct": p.get("ownership_pct")}

    edge = None
    if template_pick is None:
        chosen = model_pick
        reason = (f"The game's template captain this week is {game_template['web_name']} "
                  f"({game_template.get('ownership_pct', 0):.0f}% owned, predicted "
                  f"{game_template['predicted_points']:.1f}) and he is not in your XI, so there is no crowd "
                  f"pick to defer to -- the recommendation is the model's top starter, {model_pick['web_name']}.")
    elif model_pick["id"] == template_pick["id"]:
        chosen = model_pick
        edge = 0.0
        reason = (f"{model_pick['web_name']} is both the model's top pick and the game's template captain "
                  f"-- no conflict to resolve.")
    else:
        edge = model_pick["predicted_points"] - template_pick["predicted_points"]
        if edge >= CAPTAIN_TEMPLATE_MARGIN:
            chosen = model_pick
            reason = (f"The model's pick {model_pick['web_name']} beats the template captain "
                      f"{template_pick['web_name']} by {edge:.1f} pts, above the {CAPTAIN_TEMPLATE_MARGIN:.1f}-pt "
                      f"margin its ranking skill was measured to justify -- follow the model.")
        else:
            chosen = template_pick
            reason = (f"The model prefers {model_pick['web_name']} but only by {edge:.1f} pts, inside the "
                      f"{CAPTAIN_TEMPLATE_MARGIN:.1f}-pt margin its ranking skill can resolve -- so the "
                      f"recommendation stays with the template captain, {template_pick['web_name']} "
                      f"({template_pick.get('ownership_pct', 0):.0f}% owned). On the archive replay that rule "
                      f"beat always-model (196) and always-template (204) with 242 captain points.")
    return {
        "chosen_id": chosen["id"],
        "chosen_name": chosen["web_name"],
        "model_pick": brief(model_pick),
        "template_pick": brief(template_pick) if template_pick else None,
        "game_template": brief(game_template),
        "edge": round(edge, 2) if edge is not None else None,
        "margin": CAPTAIN_TEMPLATE_MARGIN,
        "reason": reason,
    }


def evaluate_chip_timing(current_ids, selling_prices, bank_raw):
    """When a Free Hit or Wildcard would be worth most, within the horizon the model can currently
    see (weeks_ahead 1-5 -- there is no visibility past that, so a gap that opens up later, e.g. a
    Christmas blank, will not show here until it enters the window).

    The two chips are fundamentally different shapes of decision, and conflating them would answer
    neither question honestly:

    FREE HIT reverts after one gameweek, so its whole value is a SINGLE-WEEK spike: is there a week
    where an unconstrained squad clears your saved squad by a lot more than usual? That is exactly
    what a blank (your players have no fixture) or a double (an alternative squad's players have
    two) looks like. Measured per week in isolation -- summing it into a multi-week total would
    mean nothing, since the whole point is the squad is thrown away again after one week.

    WILDCARD is permanent, so it needs its own squad, held fixed across every week it covers --
    NOT one squad re-optimized fresh per week, which is what a series of Free Hits would be, and
    would overstate a wildcard's true value by handing it a advantage no wildcard actually has. So
    each candidate wildcard week gets ONE squad chosen to maximise the SUM of predicted points
    from that week to the end of the visible horizon (same method as the headline rating_pct
    already on this dashboard -- wildcarding today is exactly that number, top_total minus
    current_total, and this just re-runs it from later possible starts to see whether the gap
    driving it is real and persistent or already fading by the time it would resolve).

    The window necessarily SHRINKS as the candidate start moves later (5 weeks visible from now,
    4 from next week, ...), so raw point totals are not comparable across starts -- a smaller gap
    later could just mean less remaining time to accumulate one, not a smaller problem. Comparing
    gap PER REMAINING WEEK is what actually answers "is this getting better or worse", and even
    that is on a shrinking, noisier sample as the window narrows.

    Both chips compare against the SAME reachable optimum: pick_squad on your real budget (selling
    value plus bank), not a flat GBP100m -- a wildcard or free hit resets you to what you actually
    have, not a round number."""
    budget = sum(selling_prices.values()) + bank_raw
    predictions = pd.read_csv(PREDICTIONS_FILE)
    event_by_week = predictions.drop_duplicates("weeks_ahead").set_index("weeks_ahead")["event"].to_dict()
    per_week = build_per_week_predictions()

    free_hit = []
    free_hit_squads = {}
    for week in range(1, HORIZON_GAMEWEEKS + 1):
        players = load_all_players(horizon=week, start_week=week)
        by_id = {p["id"]: p for p in players}
        ids = {pid for pid in current_ids if pid in by_id}
        if len(ids) < len(current_ids):
            continue
        current_lineup = pick_best_lineup([by_id[pid] for pid in ids])
        current = starting_total(current_lineup)
        optimal_squad = pick_squad(players, budget=budget)
        optimal = starting_total(pick_best_lineup(optimal_squad))
        # Bench Boost is worth exactly the bench's points that week; Triple Captain adds one more
        # multiple of the captain. Both are single-week chips like the Free Hit, so they are scored
        # per week in isolation here and compared across the visible window by first_set_chip_advice.
        bench_points = sum(p["predicted_points"] for p in current_lineup if not p["is_starter"])
        captain = max((p for p in current_lineup if p["is_starter"]), key=lambda p: p["predicted_points"], default=None)
        free_hit.append({"weeks_ahead": week, "event": int(event_by_week.get(week, 0)),
                         "current": round(current, 2), "optimal": round(optimal, 2),
                         "gap": round(optimal - current, 2),
                         "bench_boost": round(bench_points, 2),
                         "triple_captain": round(captain["predicted_points"], 2) if captain else 0.0,
                         "triple_captain_name": captain["web_name"] if captain else None})
        # Kept for every week, not just the best one -- if that week's gap is too small to be
        # worth a Free Hit, seeing the alternative squad explains WHY (it barely differs from
        # your own), which a bare number can't.
        free_hit_squads[week] = pick_best_lineup(optimal_squad)
    if not free_hit:
        return {"free_hit": [], "wildcard": [], "best_free_hit_week": None, "best_wildcard_week": None}

    free_hit_ranked = sorted(free_hit, key=lambda w: -w["gap"])
    best_fh = free_hit_ranked[0]
    best_fh_squad = free_hit_squads.get(best_fh["weeks_ahead"])

    wildcard = []
    wildcard_now_squad = None
    wildcard_now_options = []
    for start in range(1, HORIZON_GAMEWEEKS + 1):
        players = load_all_players(horizon=HORIZON_GAMEWEEKS, start_week=start)
        by_id = {p["id"]: p for p in players}
        ids = {pid for pid in current_ids if pid in by_id}
        if len(ids) < len(current_ids):
            continue
        window_per_week = {w: per_week[w] for w in range(start, HORIZON_GAMEWEEKS + 1)}
        current_squad_players = [by_id[pid] for pid in ids]
        # true_weekly_optimal_value, not starting_total, for BOTH sides -- this is a full
        # squad-vs-squad rebuild (most of the 15 differs), so the fixed-single-captain shortcut's
        # understatement does not cancel out the way it mostly does for a small transfer where
        # 13-14 players are shared. See true_weekly_optimal_value for the measured proof.
        current = true_weekly_optimal_value(current_squad_players, window_per_week)
        wildcard_options = pick_top_wildcard_squads(
            players, budget, WILDCARD_TOP_N_OPTIONS, per_week=window_per_week
        )
        optimal_squad = wildcard_options[0]["squad"] if wildcard_options else pick_squad(players, budget=budget)
        optimal = wildcard_options[0]["true_total"] if wildcard_options else starting_total(optimal_squad)
        weeks_remaining = HORIZON_GAMEWEEKS - start + 1
        gap = optimal - current
        wildcard.append({
            "weeks_ahead": start, "event": int(event_by_week.get(start, 0)),
            "weeks_remaining": weeks_remaining, "current": round(current, 2),
            "optimal": round(optimal, 2), "gap": round(gap, 2),
            "gap_per_week": round(gap / weeks_remaining, 2),
        })
        if start == 1:
            # "Wildcard now" is the only one worth browsing in full -- later candidate starts exist
            # to judge whether the CURRENT gap persists, not to pick alternative squads for a
            # decision that (if taken) would be made with next week's information anyway.
            #
            # Multiple DISTINCT options, not just the single top squad -- the top few are usually
            # within a point or two of each other (one or two marginal picks apart), and which is
            # actually "best" depends on things with no view in the model at all, like wanting a
            # differential from a mini-league. Already re-ranked by true_weekly_optimal_value above.
            wildcard_now_options = wildcard_options
            wildcard_now_squad = optimal_squad
    now = wildcard[0] if wildcard else None
    later = wildcard[-1] if len(wildcard) > 1 else None
    fading = bool(now and later and later["gap_per_week"] < 0.6 * now["gap_per_week"])

    return {
        "free_hit": free_hit_ranked,
        "wildcard": wildcard,
        "best_free_hit_week": best_fh,
        "best_free_hit_squad": best_fh_squad,
        "wildcard_now": now,
        "wildcard_now_squad": wildcard_now_squad,
        "wildcard_now_options": wildcard_now_options,
        "wildcard_gap_fading": fading,
        "horizon_weeks": len(free_hit),
        "budget": budget,
    }


def first_set_chip_advice(chip_timing, chips_used, upcoming_event):
    """When to play each UNUSED first-set chip before it expires at the GW19 deadline.

    There is no blank or double before GW19 this season, so none of these chips gets a spike; each
    is worth its single-week value in whichever ordinary week that value is highest. The model only
    sees HORIZON_GAMEWEEKS ahead, so the rule is the honest one for a rolling window: play the chip
    in the best visible week if that week is now, otherwise hold and re-check next week; once
    GW19 is inside the window the comparison is complete and the pick is final; at GW19 itself an
    unused chip is played regardless. Nathan asked on 2026-12-01 to be told when."""
    if upcoming_event > FIRST_CHIP_SET_LAST_EVENT:
        return []
    weeks = [w for w in chip_timing.get("free_hit", []) if w["event"] and w["event"] <= FIRST_CHIP_SET_LAST_EVENT]
    if not weeks:
        return []
    value_key = {"bboost": "bench_boost", "freehit": "gap", "3xc": "triple_captain"}
    advice = []
    for chip, label in FIRST_SET_CHIPS.items():
        if chip in chips_used or chip == "wildcard" and "wildcard" in chips_used:
            continue
        if chip == "wildcard":
            continue  # permanent chip, judged by the wildcard section, not a single-week value
        key = value_key[chip]
        best = max(weeks, key=lambda w: w[key])
        full_window = any(w["event"] == FIRST_CHIP_SET_LAST_EVENT for w in weeks)
        if upcoming_event >= FIRST_CHIP_SET_LAST_EVENT:
            action, reason = "PLAY NOW", "last gameweek before the chip expires"
        elif best["event"] == upcoming_event:
            runner_up = max((w[key] for w in weeks if w["event"] != upcoming_event), default=0.0)
            if full_window or best[key] - runner_up >= FIRST_SET_PLAY_NOW_MARGIN:
                action = "PLAY NOW"
                reason = ("best week of the whole remaining window" if full_window
                          else f"best of the {len(weeks)} weeks visible by {best[key] - runner_up:.1f} pts")
            else:
                action = "HOLD (re-check next week)"
                reason = (f"this week is the best visible but only by {best[key] - runner_up:.1f} pts, inside noise; "
                          f"a week later is worth nearly as much and the window keeps rolling")
        else:
            action = f"HOLD until GW{best['event']}"
            reason = ("the full window to GW19 is visible, so this is the final pick" if full_window
                      else "re-checked every week as the window rolls; must be played by GW19")
        advice.append({"chip": chip, "label": label, "action": action, "reason": reason,
                       "best_event": best["event"], "best_value": best[key],
                       "this_week_value": next((w[key] for w in weeks if w["event"] == upcoming_event), None),
                       "extra": best.get("triple_captain_name") if chip == "3xc" else None,
                       "weeks": [{"event": w["event"], "value": w[key]} for w in sorted(weeks, key=lambda w: w["event"])],
                       "full_window_visible": full_window})
    return advice


def evaluate_bank_plans(current_ids, selling_prices, bank_raw, free_transfers):
    """Every way of using transfers over the next few weeks, on ONE comparable scale.

    This exists because the tool previously scored holding at exactly zero, so it could say "hold,
    nothing is worth doing" but never "hold, next week is worth more" -- a move made now was
    credited with the full horizon while the same move made a week later was credited with nothing.
    Banking pays through two mechanisms that a zero can't represent: a week more information, and
    BUNDLING, since some moves need several simultaneous transfers to express at all (downgrade two
    players to fund a premium) and are unreachable with one free transfer at any price.

    The trick that makes the arms comparable is the window. A move deferred by w weeks is valued
    over weeks w+1..HORIZON only -- the weeks you would actually own the player. The weeks before
    that are identical under either choice (you field the same squad), so they cancel, and both
    numbers mean the same thing: extra points over the next HORIZON gameweeks versus doing nothing.
    That cancellation is why the earlier horizon asymmetry disappears rather than being patched
    over: waiting is now charged for the week of gain it actually costs."""
    plans = []
    for wait in range(MAX_BANK_WEEKS + 1):
        players = load_all_players(start_week=wait + 1, blend=True)
        by_id = {p["id"]: p for p in players}
        ids = {pid for pid in current_ids if pid in by_id}
        if len(ids) < len(current_ids):
            continue
        base = starting_total(pick_best_lineup([by_id[pid] for pid in ids]))
        value = sum(selling_prices.get(pid, by_id[pid]["now_cost"]) for pid in ids)
        free_then = min(FREE_TRANSFER_CAP, free_transfers + wait)
        for k in range(1, free_then + 2):
            # Top-N then re-rank by NET, not the single raw optimum. Taking the MILP's highest-raw
            # squad here silently biased the whole comparison: position shrinkage varies enough
            # (FWD 0.37 vs DEF 0.78) that the highest-raw move is routinely not the highest-net one,
            # and act-now was being under-reported at +2.35 against its true +3.60 -- an error
            # pointing squarely in favour of banking, the exact thing this function must not do.
            candidates = pick_top_transfer_scenarios(
                ids, value, bank_raw, players, k, base, TOP_N_OPTIONS
            )
            scored = []
            for squad in candidates:
                new_ids = {p["id"] for p in squad}
                incoming = sorted((p for p in squad if p["id"] not in ids), key=lambda p: p["position"])
                if not incoming:
                    continue
                outgoing = sorted((by_id[pid] for pid in ids if pid not in new_ids),
                                  key=lambda p: p["position"])
                raw_gain = starting_total(pick_best_lineup([by_id[p["id"]] for p in squad])) - base
                rates = [TRANSFER_GAIN_SHRINKAGE_BY_POSITION.get(p["position"], TRANSFER_GAIN_SHRINKAGE)
                         for p in incoming]
                shrink = sum(rates) / len(rates)
                scored.append((raw_gain * shrink, raw_gain, shrink, incoming, outgoing))
            if not scored:
                continue
            expected, raw_gain, shrink, incoming, outgoing = max(scored, key=lambda x: x[0])
            # A deferred gain gets a SECOND discount, because it rests on an assumption an
            # immediate move doesn't make: that today's view of next week survives to next week.
            # Until that is measured the plan is still shown, but flagged uncalibrated and kept out
            # of the recommendation.
            if wait:
                expected *= HOLD_GAIN_SHRINKAGE if HOLD_GAIN_SHRINKAGE is not None else 1.0
            hit_cost = max(0, k - free_then) * HIT_COST_PER_TRANSFER
            plans.append({
                "wait_weeks": wait,
                "transfers": len(incoming),
                "free_transfers_then": free_then,
                "raw_gain": round(raw_gain, 2),
                "shrinkage_applied": round(shrink, 3),
                "hold_shrinkage_applied": HOLD_GAIN_SHRINKAGE if wait else None,
                "expected_gain": round(expected, 2),
                "hit_cost": hit_cost,
                "net_gain": round(expected - hit_cost, 2),
                "calibrated": (not wait) or HOLD_GAIN_SHRINKAGE is not None,
                "transfers_in": [{"id": p["id"], "web_name": p["web_name"], "position": p["position"],
                                  "now_cost": p["now_cost"]} for p in incoming],
                "transfers_out": [{"id": p["id"], "web_name": p["web_name"], "position": p["position"],
                                   "now_cost": p["now_cost"]} for p in outgoing],
            })
    plans.sort(key=lambda p: p["net_gain"], reverse=True)
    return plans


# Transfer ranking = model 5-week forecast blended 50/50 (by rank, within position) with elite
# interest. Nathan's decision on 2026-12-01 after elite_blend_backtest.py (walk-forward GW7-12):
# ranking skill 0.30 vs 0.26 for the model alone, top-5-per-position actual 13.7 vs 13.3, a greedy
# XI 135 vs 129 pts, blend ahead 4 weeks of 6. Six weeks is thin evidence; set this False to revert,
# and rerun elite_blend_backtest.py as weeks accrue to check it is still ahead.
#
# The blend reorders players but keeps the points scale: within each position, the regulars' own
# model values are handed out again in blended order (rank-preserving quantile mapping). So the
# MILP, the position discounts and the -4 hit still work in points, and a player the elite are
# buying takes the slot of a model-equal player they are not. Only the transfer-search sum is
# blended; lineup, captain and chip values for a single week stay on the model.
ELITE_BLEND_TRANSFERS = True
ELITE_BLEND_MIN_MINUTES = 60


def apply_elite_blend(players, predictions):
    if "elite_interest" not in predictions.columns:
        return 0
    week1 = predictions[predictions["weeks_ahead"] == 1].drop_duplicates("id").set_index("id")
    minutes = week1["minutes"].to_dict() if "minutes" in week1.columns else {}
    changed = 0
    for position in ("DEF", "MID", "FWD"):
        pool = [p for p in players if p["position"] == position and p.get("elite_interest") == p.get("elite_interest")
                and p.get("elite_interest") is not None and (minutes.get(p["id"]) or 0) >= ELITE_BLEND_MIN_MINUTES]
        if len(pool) < 10:
            continue
        frame = pd.DataFrame({"i": range(len(pool)), "model": [p["predicted_points"] for p in pool], "elite": [p["elite_interest"] for p in pool]})
        frame["blend"] = frame["model"].rank(pct=True) + frame["elite"].rank(pct=True)
        values = sorted(frame["model"], reverse=True)
        for value, i in zip(values, frame.sort_values(["blend", "model"], ascending=False)["i"]):
            p = pool[i]
            p["model_points"] = p["predicted_points"]
            if abs(p["predicted_points"] - value) > 1e-9:
                changed += 1
            p["predicted_points"] = value
    return changed


# Sell signals, from sell_rules_history.py (2024-25 + 2025-26, owned 5%+, next-5 pts/week vs other
# owned players of the same position):
#   net outflow + minutes down to <75% of the 3 before   -0.59 / -0.62 per week, below 22-23 of 27 weeks
#   minutes drop alone                                    -0.46 / -0.48
#   price falling                                         -0.41 / -0.21
#   blank run (<6 pts in 3, still playing)                -0.11 / +0.04  -> NOT a reason to sell
#   running hot (goals+assists 1+ ahead of xGI)           +0.69 / +0.47  -> NOT a reason to sell
# This season's elite sells (5+ of 150 managers) then scored 0.40/week under other owned players.
def returning_rival(session, pid, fpl_elements, last_finished, mins3):
    """A dearer, fit teammate in the same position who has not been playing is back in contention.
    displacement_study.py (450 cases, 2023-24 to 2025-26): when an established starter returns, the
    stand-in lost his place within four gameweeks 47% of the time (56% if the returner is GBP 1m+
    dearer, 38% if the stand-in averaged 3-5 pts a game meanwhile); the returner started in the week of
    his first minutes back 49% of the time and within a week 75%. A warning, not a score change."""
    me = fpl_elements[pid]
    if POSITION_MAP.get(me["element_type"]) not in ("DEF", "MID", "FWD") or mins3 < 180:
        return None
    for t in fpl_elements.values():
        if (t["team"] != me["team"] or t["element_type"] != me["element_type"] or t["id"] == pid
                or t["now_cost"] < me["now_cost"] + 5 or t["status"] != "a"):
            continue
        summary = session.get(f"{BASE_URL}/element-summary/{t['id']}/", timeout=30).json()
        hist = [m for m in summary.get("history", []) if m.get("round", 0) <= last_finished]
        # Only an ESTABLISHED starter counts (the case the 450-case rate measures): a regular earlier
        # this season (60+ in 4 of 5 played gameweeks at some point) or 2,000+ minutes last season.
        played = [m.get("minutes", 0) for m in sorted(hist, key=lambda m: m["round"])]
        regular_this_season = any(sum(1 for x in played[k:k + 5] if x >= 60) >= 4 for k in range(max(0, len(played) - 4)))
        past = summary.get("history_past") or []
        regular_last_season = bool(past) and (past[-1].get("minutes") or 0) >= 2000
        if not (regular_this_season or regular_last_season):
            continue
        recent = [m for m in hist if m["round"] > last_finished - 3]
        t_mins3 = sum(m.get("minutes", 0) for m in recent)
        if t_mins3 >= 120:
            continue
        last_mins = sum(m.get("minutes", 0) for m in hist if m["round"] == last_finished)
        gap = (t["now_cost"] - me["now_cost"]) / 10
        when = (f"{t['web_name']} got his first minutes back last gameweek ({last_mins}); returning starters start that week or the next 75% of the time."
                if 0 < last_mins < 60 else f"{t['web_name']} is fit but has played {t_mins3} minutes in three; the risk starts when he gets his first minutes.")
        rate = "56%" if gap >= 1.0 else "47%"
        return (f"{me['web_name']}: {t['web_name']} (GBP {t['now_cost'] / 10:.1f}m, GBP {gap:.1f}m dearer) is back in contention. {when} "
                f"In 450 comparable cases the stand-in lost his place within four gameweeks {rate} of the time.")
    return None


def sell_signals(session, squad_ids, fpl_elements, total_players, last_finished):
    # Finished gameweeks only: mid-gameweek the API already returns 0-minute rows for unplayed
    # fixtures, which read as a minutes collapse for the whole squad.
    out = []
    for pid in squad_ids:
        history = [m for m in session.get(f"{BASE_URL}/element-summary/{pid}/", timeout=30).json().get("history", [])
                   if m.get("minutes") is not None and m.get("round", 0) <= last_finished]
        rounds = {}
        for m in history:
            r = rounds.setdefault(m["round"], {"mins": 0, "pts": 0, "xgi": 0.0, "ret": 0, "flow": 0})
            r["mins"] += m.get("minutes", 0); r["pts"] += m.get("total_points", 0)
            r["xgi"] += float(m.get("expected_goal_involvements") or 0); r["ret"] += m.get("goals_scored", 0) + m.get("assists", 0)
            r["flow"] += m.get("transfers_balance", 0)
        keys = sorted(rounds)
        if len(keys) < 6:
            continue
        last3, prev3 = [rounds[k] for k in keys[-3:]], [rounds[k] for k in keys[-6:-3]]
        mins3, mins_prev3 = sum(r["mins"] for r in last3), sum(r["mins"] for r in prev3)
        pts3 = sum(r["pts"] for r in last3)
        hot = sum(r["ret"] for r in last3) - sum(r["xgi"] for r in last3)
        flow_pct = 100 * rounds[keys[-1]]["flow"] / total_players if total_players else 0.0
        el = fpl_elements[pid]
        minutes_drop = mins_prev3 >= 180 and mins3 < 0.75 * mins_prev3
        flagged = el["status"] != "a"
        name = el["web_name"]
        rival = returning_rival(session, pid, fpl_elements, last_finished, mins3)
        if rival and not minutes_drop:
            out.append({"id": pid, "web_name": name, "level": "watch", "note": rival, "mins3": mins3, "mins_prev3": mins_prev3, "pts3": pts3, "flow_pct": round(flow_pct, 3)})
            continue
        if minutes_drop and flow_pct < 0:
            level, note = "sell", f"{name}: minutes down to {mins3} from {mins_prev3} over three games and managers are selling ({flow_pct:+.2f}%). Historically -0.6 pts/week against other owned players over the next five."
        elif minutes_drop or flagged:
            level, note = "watch", (f"{name}: minutes down to {mins3} from {mins_prev3} over three games." if minutes_drop else f"{name}: flagged ({el['status']}, {el.get('chance_of_playing_next_round')}% to play). {el.get('news') or ''}")
        elif mins3 >= 180 and pts3 < 6:
            level, note = "hold", f"{name}: {pts3} pts in three but still playing {mins3} minutes. A blank run on its own has not predicted a drop (two seasons tested) -- not a reason to sell."
        elif mins3 >= 180 and hot >= 1.0:
            level, note = "hold", f"{name}: scoring ahead of his chances (+{hot:.1f}). Players running hot have kept outscoring other owned players over the next five -- not a reason to sell."
        else:
            continue
        out.append({"id": pid, "web_name": name, "level": level, "note": note, "mins3": mins3, "mins_prev3": mins_prev3, "pts3": pts3, "flow_pct": round(flow_pct, 3)})
    order = {"sell": 0, "watch": 1, "hold": 2}
    return sorted(out, key=lambda x: order[x["level"]])


def load_all_players(horizon=HORIZON_GAMEWEEKS, start_week=1, blend=False):
    predictions = pd.read_csv(PREDICTIONS_FILE)
    nearest = load_nearest_players(predictions, horizon=horizon, start_week=start_week)
    columns = ["id", "web_name", "team_name", "position", "now_cost", "predicted_points"] + DISPLAY_COLUMNS
    players = nearest[columns].to_dict("records")
    for p in players:
        for key in ("team_code", "opponent_code"):
            p[key] = int(p[key]) if pd.notna(p[key]) else None
        for key in ("opponent_name", "opponent_short_name"):
            p[key] = p[key] if pd.notna(p[key]) else None
        p["was_home"] = bool(p["was_home"]) if pd.notna(p["was_home"]) else None
        p["difficulty"] = int(p["difficulty"]) if pd.notna(p["difficulty"]) else None
    if blend and ELITE_BLEND_TRANSFERS:
        changed = apply_elite_blend(players, predictions)
        print(f"  Transfer ranking: model blended with elite interest ({changed} regulars re-ordered within position).")
    return players


def main():
    session = make_session()
    entry, event, picks_data = fetch_current_squad(session, MY_TEAM_ID)
    bank_raw = picks_data["entry_history"]["bank"]
    team_value_raw = picks_data["entry_history"]["value"]

    all_players = load_all_players(blend=True)
    by_id = {p["id"]: p for p in all_players}

    # entry["current_event"] (used for `event` above) is Nathan's last-LOCKED squad snapshot --
    # it doesn't advance until a new gameweek's deadline actually passes, so right up until then
    # it still points at the gameweek that just finished. Free-transfer planning needs the next
    # gameweek transfers would actually apply to, which is exactly what predictions.csv's own
    # weeks_ahead==1 already resolves to (fpl_ml_model.py's own deadline-aware target event).
    raw_predictions = pd.read_csv(PREDICTIONS_FILE)
    upcoming_event = int(raw_predictions.loc[raw_predictions["weeks_ahead"] == 1, "event"].iloc[0])
    free_transfers = compute_free_transfers(session, MY_TEAM_ID, upcoming_event)
    next_week_free_transfers_if_hold = min(FREE_TRANSFER_CAP, free_transfers + 1)

    bootstrap = session.get(f"{BASE_URL}/bootstrap-static/", timeout=30).json()
    fpl_elements = {e["id"]: e for e in bootstrap["elements"]}
    price_pressure = compute_price_pressure(bootstrap)
    total_players = bootstrap.get("total_players") or 0

    # The picks endpoint only shows the last LOCKED squad. Transfers already confirmed for the
    # upcoming gameweek are in /transfers/ straight away, so apply them: otherwise a run made after
    # Nathan has pulled the trigger on a move re-recommends it, and the free-transfer count is wrong.
    transfers_log = session.get(f"{BASE_URL}/entry/{MY_TEAM_ID}/transfers/", timeout=30).json()
    # Only transfers for a gameweek whose squad has NOT locked yet are pending. If the predictions
    # file still targets the locked gameweek (a run between the deadline and the next refresh), the
    # picks already contain those transfers, and applying them again double-counts the money and
    # the free transfer: on 2026-12-01 it showed a GBP 12.8m bank and 0 free transfers when the
    # truth was GBP 6.5m and 1, because Haaland -> Isak was applied on top of a squad with Isak in it.
    pending = [t for t in transfers_log if t.get("event") == upcoming_event and upcoming_event > event]
    if upcoming_event <= event:
        print(f"WARNING: predictions target GW{upcoming_event} but the squad is already locked for GW{event} -- "
              f"re-run fpl_ml_model.py (or the refresh) for current advice.")
    picks = [dict(p) for p in picks_data["picks"]]
    for t in pending:
        for p in picks:
            if p["element"] == t["element_out"]:
                p["element"] = t["element_in"]
        bank_raw += t["element_out_cost"] - t["element_in_cost"]
    free_transfers = max(0, free_transfers - len(pending))
    if pending:
        print(f"Applied {len(pending)} transfer(s) already made for GW{upcoming_event}: "
              + ", ".join(f"{fpl_elements[t['element_out']]['web_name']} -> {fpl_elements[t['element_in']]['web_name']}" for t in pending))
    current_ids_raw = [pick["element"] for pick in picks]
    missing = [pid for pid in current_ids_raw if pid not in by_id]
    if missing:
        names = [fpl_elements[pid]["web_name"] for pid in missing if pid in fpl_elements]
        print(f"Warning: {len(missing)} owned player(s) have no current-gameweek prediction row "
              f"(likely a blank gameweek or unmatched fixture) -- excluded from optimization: {names}")
    current_ids = {pid for pid in current_ids_raw if pid in by_id}
    current_players = [by_id[pid] for pid in current_ids]

    # Recent-buy protection (see RECENT_BUY_WEEKS): fit players bought in the last few gameweeks
    # are locked into every transfer search this run.
    global LOCKED_IDS
    # A wildcard or free hit is a squad reset, not fifteen conviction buys -- without this
    # exclusion the GW4 wildcard locked ten players for three weeks.
    history_json = session.get(f"{BASE_URL}/entry/{MY_TEAM_ID}/history/", timeout=30).json()
    chips_log = history_json.get("chips", [])
    # Nathan's own season, week by week, against the game average: the scoreboard the dashboard
    # tracks from here (points minus average, rolling five weeks) instead of weekly rank swings.
    game_average = {e["id"]: e.get("average_entry_score") for e in bootstrap["events"]}
    my_history = [{"event": r["event"], "points": r["points"], "hit": r["event_transfers_cost"], "net": r["points"] - r["event_transfers_cost"],
                   "bench": r["points_on_bench"], "rank": r["overall_rank"], "total": r["total_points"], "average": game_average.get(r["event"])}
                  for r in history_json.get("current", [])]
    chip_events = {c["event"] for c in chips_log if c["name"] in ROLLOVER_CHIPS}
    first_set_used = {c["name"] for c in chips_log if c.get("event", 0) <= FIRST_CHIP_SET_LAST_EVENT}
    recent_in = {t["element_in"] for t in transfers_log
                 if t.get("event", 0) >= upcoming_event - RECENT_BUY_WEEKS and t.get("event") not in chip_events}
    LOCKED_IDS = {pid for pid in recent_in if pid in current_ids
                  and fpl_elements[pid]["status"] == "a"
                  and fpl_elements[pid].get("chance_of_playing_next_round") in (None, 100)}
    # --keep NAME [NAME ...]: players Nathan has decided to hold this week regardless of the model
    # (e.g. "Calafiori keeps getting clean sheets"). Locks them like a recent buy so the transfer
    # search has to find its best plan AROUND them -- that answers "what if I keep X" with the same
    # optimiser instead of a guess. Not persisted; it only shapes this run.
    if "--keep" in sys.argv:
        keep_names = {n.lower() for n in sys.argv[sys.argv.index("--keep") + 1:] if not n.startswith("--")}
        kept = {pid for pid in current_ids if fpl_elements[pid]["web_name"].lower() in keep_names}
        missing = keep_names - {fpl_elements[pid]["web_name"].lower() for pid in kept}
        if missing:
            print(f"  --keep: not in the squad, ignored: {sorted(missing)}")
        LOCKED_IDS |= kept
    # --unlock NAME [NAME ...]: lift recent-buy protection for a player so a sale can be costed
    # ("why not Haaland to Isak?" needs Haaland sellable to get a number, not a shrug).
    if "--unlock" in sys.argv:
        unlock_names = {n.lower() for n in sys.argv[sys.argv.index("--unlock") + 1:] if not n.startswith("--")}
        LOCKED_IDS = {pid for pid in LOCKED_IDS if fpl_elements[pid]["web_name"].lower() not in unlock_names}
    global TARGET_IDS
    if "--target" in sys.argv:
        target_names = {n.lower() for n in sys.argv[sys.argv.index("--target") + 1:] if not n.startswith("--")}
        TARGET_IDS = {pid for pid, e in fpl_elements.items() if e["web_name"].lower() in target_names}
        if TARGET_IDS:
            print(f"  --target: every plan must include {sorted(fpl_elements[pid]['web_name'] for pid in TARGET_IDS)}")
    protected_names = sorted(fpl_elements[pid]["web_name"] for pid in LOCKED_IDS)
    # Budget must be built from what these players would actually SELL for, not their listed
    # prices -- see compute_selling_prices. Using listed prices overstates the budget and lets the
    # optimiser propose transfers that don't fit in the app.
    selling_prices = compute_selling_prices(session, MY_TEAM_ID, picks, fpl_elements)
    current_value = sum(selling_prices.get(pid, by_id[pid]["now_cost"]) for pid in current_ids)
    global SELLING_PRICES
    SELLING_PRICES = dict(selling_prices)
    listed_value = sum(p["now_cost"] for p in current_players)
    selling_shortfall = listed_value - current_value

    current_lineup = pick_best_lineup(current_players)
    current_total = starting_total(current_lineup)

    # A second, separate lineup solved on NEXT GAMEWEEK ONLY -- this is what the pitch view shows,
    # because that's the decision it supports (who starts, who benches, who takes the armband this
    # week). The 5-GW numbers above stay as the basis for rating and transfer planning.
    # Playing-time discount notes. The multiplier is min(1, recency-weighted minutes / denominator)
    # and a single 0-minute match drags it for ~3 weeks even for a fit regular (Joao Pedro, GW7: raw
    # 6.61 shown as 4.78). start_probability.py tested replacing the rule with a start-probability
    # model and with "rescue the discounted regular" hybrids: none ranked better overall, because on
    # average a player who just missed a match does score less next time. So the rule stays, and
    # the specific case where Nathan should overrule it by hand is flagged instead: fit, unflagged,
    # played 60+ last match, still discounted.
    discount_notes = []
    for pid in current_ids:
        row = raw_predictions[(raw_predictions["weeks_ahead"] == 1) & (raw_predictions["id"] == pid)]
        if row.empty:
            continue
        mult = float(row["playing_time_multiplier"].iloc[0])
        element = fpl_elements[pid]
        if mult < 0.9 and element["status"] == "a" and element.get("chance_of_playing_next_round") in (None, 100):
            history = session.get(f"{BASE_URL}/element-summary/{pid}/", timeout=30).json().get("history", [])
            last_minutes = history[-1]["minutes"] if history else 0
            if last_minutes >= 60:
                raw = float(row["predicted_points"].iloc[0]) / max(mult, 1e-6)
                discount_notes.append({
                    "id": pid, "web_name": element["web_name"], "multiplier": round(mult, 2),
                    "shown": round(float(row["predicted_points"].iloc[0]), 2), "undiscounted": round(raw, 2),
                    "last_minutes": int(last_minutes),
                    "note": (f"{element['web_name']} is shown at {float(row['predicted_points'].iloc[0]):.1f} but the model's "
                             f"raw view is {raw:.1f}; the gap is a {100 * (1 - mult):.0f}% playing-time discount from a "
                             f"recent absence, and he is fit and played {int(last_minutes)} minutes last match."),
                })

    next_gw_by_id = {p["id"]: p for p in load_all_players(horizon=HORIZON_LINEUP)}
    next_gw_players = [next_gw_by_id[pid] for pid in current_ids if pid in next_gw_by_id]
    next_gw_lineup = pick_best_lineup(next_gw_players) if next_gw_players else []
    # The armband itself goes through the captaincy rule (model vs most-owned starter), and the
    # lineup carries whichever it chose so the pitch view and the predicted total agree with it.
    captain_recommendation = recommend_captain([p for p in next_gw_lineup if p["is_starter"]],
                                               list(next_gw_by_id.values()))
    if captain_recommendation:
        for p in next_gw_lineup:
            p["is_captain"] = p["id"] == captain_recommendation["chosen_id"]
    next_gw_total = starting_total(next_gw_lineup) if next_gw_lineup else 0.0

    top_team = pick_squad(all_players)
    top_total = starting_total(top_team)
    rating_pct = round(100 * current_total / top_total, 1) if top_total else None

    # Check using 1 transfer through one hit beyond the free allowance -- e.g. with 2 free
    # transfers, that's 1, 2 (both free) and 3 (1 hit), so the -4 cost of overspending is visible
    # right next to the free options rather than assumed away.
    transfer_counts = list(range(1, free_transfers + 2))
    transfer_scenarios = {}
    best_net_gain = 0.0  # 0 transfers ("hold") is always a valid baseline with zero net gain
    recommended_transfers = 0
    best_free_gain = 0.0  # best option that doesn't cost a hit -- what a hit has to beat
    best_free_transfers = 0
    def build_scenario(squad, hit_cost):
        total = starting_total(squad)
        raw_gain = total - current_total
        new_ids = {p["id"] for p in squad}
        transferred_out = sorted((by_id[pid] for pid in current_ids if pid not in new_ids), key=lambda p: p["position"])
        transferred_in = sorted((p for p in squad if p["id"] not in current_ids), key=lambda p: p["position"])

        # Discount the predicted gain before netting off the hit -- the hit is a real, certain
        # -4, the gain is an optimistic estimate, so comparing them undiscounted is comparing
        # a hard cost against a soft benefit. Squad quotas force every transfer to be
        # like-for-like by position, so the incoming players' positions are exactly the
        # positions being changed, and averaging their rates weights the mix correctly.
        rates = [
            TRANSFER_GAIN_SHRINKAGE_BY_POSITION.get(p["position"], TRANSFER_GAIN_SHRINKAGE)
            for p in transferred_in
        ]
        shrink = sum(rates) / len(rates) if rates else TRANSFER_GAIN_SHRINKAGE
        expected_gain = raw_gain * shrink
        net_gain = round(expected_gain - hit_cost, 2)
        return {
            "squad": squad,
            "predicted_total": total,
            "rating_pct": round(100 * total / top_total, 1) if top_total else None,
            "hit_cost": hit_cost,
            "raw_gain": round(raw_gain, 2),
            "shrinkage_applied": round(shrink, 3),
            "expected_gain": round(expected_gain, 2),
            "net_gain": net_gain,
            # Price pressure is a TIMING note on an already-chosen move, never a reason to
            # choose it -- it predicts the market, not the football (see compute_price_pressure).
            "transfers_out": [{**p, "price_pressure": price_pressure.get(p["id"])} for p in transferred_out],
            "transfers_in": [{**p, "price_pressure": price_pressure.get(p["id"])} for p in transferred_in],
        }

    for n in transfer_counts:
        hit_cost = max(0, n - free_transfers) * HIT_COST_PER_TRANSFER
        ranked = pick_top_transfer_scenarios(current_ids, current_value, bank_raw, all_players, n, current_total, TOP_N_OPTIONS)
        scenario_list = [build_scenario(squad, hit_cost) for squad in ranked]
        # Re-rank by net gain, not by raw predicted total. Position-aware shrinkage means a
        # slightly-lower-raw option with a defender-heavy mix can genuinely beat a higher-raw one,
        # so the MILP's raw ordering is no longer the ordering that matters.
        scenario_list.sort(key=lambda s: s["net_gain"], reverse=True)
        if scenario_list:
            best = scenario_list[0]["net_gain"]
            if hit_cost == 0 and best > best_free_gain:
                best_free_gain = best
                best_free_transfers = n
            if best > best_net_gain:
                best_net_gain = best
                recommended_transfers = n
        transfer_scenarios[str(n)] = scenario_list

    # Recent-buy protection can hide the best move outright: in GW12 "Haaland -> Isak" never
    # appeared because Haaland was a locked recent buy, and Nathan had to ask. The lock stays (it
    # exists to stop churn), but every locked search is now shadowed by an unlocked one, and when
    # undoing a recent buy beats the protected recommendation by more than the churn margin the
    # alternative is printed and saved, flagged as such. It never changes the recommendation.
    unlocked_alternative = None
    if LOCKED_IDS & set(current_ids):
        saved_lock = LOCKED_IDS
        LOCKED_IDS = set()
        try:
            for n in transfer_counts:
                hit_cost = max(0, n - free_transfers) * HIT_COST_PER_TRANSFER
                for squad in pick_top_transfer_scenarios(current_ids, current_value, bank_raw, all_players, n, current_total, 1):
                    s = build_scenario(squad, hit_cost)
                    undone = [p["web_name"] for p in s["transfers_out"] if p["id"] in saved_lock]
                    if undone and s["net_gain"] - best_net_gain >= CHURN_MARGIN and (
                            unlocked_alternative is None or s["net_gain"] > unlocked_alternative["net_gain"]):
                        unlocked_alternative = {**s, "transfers": n, "undoes": undone}
        finally:
            LOCKED_IDS = saved_lock

    # A hit only gets recommended if it clears the best hit-free option by a real margin -- see
    # HIT_DECISION_MARGIN. Without this the tool would call a sub-1-point edge for paying 4 points,
    # which is well inside what the calibration itself can resolve.
    hit_rejected = False
    if recommended_transfers > free_transfers and best_net_gain - best_free_gain < HIT_DECISION_MARGIN:
        hit_rejected = True
        recommended_transfers = best_free_transfers
        best_net_gain = best_free_gain

    # Banking as a first-class option, valued on the same scale as acting now rather than assumed
    # to be worth zero. See evaluate_bank_plans.
    bank_plans = evaluate_bank_plans(current_ids, selling_prices, bank_raw, free_transfers)
    # Price timing on every move in every plan (see compute_price_pressure: top/bottom decile of the
    # week's net flow -> 12-16% rise / 15-26% fall next GW, wrong direction under 0.5%). Timing only.
    for plan in bank_plans:
        for p in plan["transfers_in"] + plan["transfers_out"]:
            p["price_pressure"] = price_pressure.get(p["id"])
    chip_timing = evaluate_chip_timing(current_ids, selling_prices, bank_raw)
    first_set_chips = first_set_chip_advice(chip_timing, first_set_used, upcoming_event)

    # How contested each candidate transfer target is among the managers Nathan is actually
    # competing with -- attached to every transfers_in entry across both scenarios and bank plans,
    # since both are "transfer suggestions" in exactly the sense the feature is for.
    league = fetch_league_ownership(session, MY_LEAGUE_ID, MY_TEAM_ID, event)
    if league:
        for opts in transfer_scenarios.values():
            for s in opts:
                for p in s["transfers_in"]:
                    p["league_ownership_pct"] = league["ownership_pct"].get(p["id"], 0.0)
        for plan in bank_plans:
            for p in plan["transfers_in"]:
                p["league_ownership_pct"] = league["ownership_pct"].get(p["id"], 0.0)
    act_now_best = next((p for p in bank_plans if p["wait_weeks"] == 0), None)
    hold_best = next((p for p in bank_plans if p["wait_weeks"] > 0), None)
    # Only let banking change the recommendation once its discount has actually been measured.
    # Until then it is reported alongside, clearly marked, but the recommendation stays where the
    # evidence is -- the same standard the -4 hit was held to.
    recommended_plan = act_now_best
    bank_rejected_as_marginal = False
    if hold_best and act_now_best and hold_best["net_gain"] > act_now_best["net_gain"]:
        # Ranking first is not enough. The measured edge for banking is indistinguishable from zero,
        # so it has to clear acting by more than the measurement itself can resolve before the
        # recommendation moves -- otherwise the tool would just be reading its own noise.
        if hold_best["net_gain"] - act_now_best["net_gain"] >= HOLD_DECISION_MARGIN:
            recommended_plan = hold_best
        else:
            bank_rejected_as_marginal = True
    elif hold_best and not act_now_best:
        recommended_plan = hold_best
    hold_uncalibrated = HOLD_GAIN_SHRINKAGE is None and hold_best is not None

    # Stickiness (see CHURN_MARGIN): if a previous run for this same gameweek recommended a move that
    # is still on the table, the new recommendation has to beat it by the margin or we keep it.
    held_for_stability = False
    previous_move = None
    if HISTORY_FILE.exists():
        for line in HISTORY_FILE.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            past = json.loads(line)
            if (past.get("upcoming_event") == upcoming_event and past.get("season", LEGACY_SEASON) == season_of(bootstrap)
                    and past.get("recommended")):
                previous_move = past["recommended"]
    if previous_move and recommended_plan:
        prev_in, prev_out = set(previous_move["in_ids"]), set(previous_move["out_ids"])
        prev_plan = next((p for p in bank_plans
                          if p["wait_weeks"] == previous_move.get("wait_weeks", 0)
                          and {x["id"] for x in p["transfers_in"]} == prev_in
                          and {x["id"] for x in p["transfers_out"]} == prev_out), None)
        new_in = {x["id"] for x in recommended_plan["transfers_in"]}
        if prev_plan and new_in != prev_in and recommended_plan["net_gain"] - prev_plan["net_gain"] < CHURN_MARGIN:
            recommended_plan = prev_plan
            held_for_stability = True

    # Deliberately NOT saving manager_name/team_name into the output file -- this JSON gets baked
    # into a public GitHub Pages dashboard, and a real name in a public git history is effectively
    # permanent. Fine to print to the console for a local sanity check, not fine to publish.
    manager_name = f"{entry.get('player_first_name', '')} {entry.get('player_last_name', '')}".strip()
    last_finished = max((e["id"] for e in bootstrap["events"] if e.get("finished")), default=0)
    sell_signals_list = sell_signals(session, current_ids, fpl_elements, total_players, last_finished)
    output = {
        "event": event,
        "upcoming_event": upcoming_event,
        "my_history": my_history,
        "elite_blend_transfers": ELITE_BLEND_TRANSFERS,
        "chips_used": [{"name": c["name"], "event": c["event"]} for c in chips_log],
        "horizon_gameweeks": HORIZON_GAMEWEEKS,
        "bank": bank_raw / 10,
        "team_value": team_value_raw / 10,
        "squad_selling_value": current_value / 10,
        "selling_price_shortfall": selling_shortfall / 10,
        "free_transfers": free_transfers,
        "transfer_gain_shrinkage": TRANSFER_GAIN_SHRINKAGE,
        "transfer_gain_shrinkage_by_position": TRANSFER_GAIN_SHRINKAGE_BY_POSITION,
        "next_week_free_transfers_if_hold": next_week_free_transfers_if_hold,
        "recommended_transfers": recommended_transfers,
        "recommended_net_gain": best_net_gain,
        "hit_rejected_as_marginal": hit_rejected,
        "unlocked_alternative": None if unlocked_alternative is None else {
            "transfers": unlocked_alternative["transfers"], "net_gain": unlocked_alternative["net_gain"],
            "raw_gain": unlocked_alternative["raw_gain"], "hit_cost": unlocked_alternative["hit_cost"],
            "undoes": unlocked_alternative["undoes"],
            "transfers_out": [p["web_name"] for p in unlocked_alternative["transfers_out"]],
            "transfers_in": [p["web_name"] for p in unlocked_alternative["transfers_in"]],
        },
        "bank_plans": bank_plans,
        "chip_timing": chip_timing,
        "first_set_chips": first_set_chips,
        "league": league,
        "recommended_plan": recommended_plan,
        "hold_shrinkage": HOLD_GAIN_SHRINKAGE,
        "hold_uncalibrated": hold_uncalibrated,
        "bank_rejected_as_marginal": bank_rejected_as_marginal,
        "hold_decision_margin": HOLD_DECISION_MARGIN,
        "churn_margin": CHURN_MARGIN,
        "held_for_stability": held_for_stability,
        "protected_recent_buys": protected_names,
        "discount_notes": discount_notes,
        "sell_signals": sell_signals_list,
        # current_squad drives the pitch view and is deliberately the NEXT-GAMEWEEK lineup, since
        # that's the decision it informs. horizon_lineup records which it is so the dashboard can
        # label it without hardcoding an assumption.
        "current_squad": [{**p, "price_pressure": price_pressure.get(p["id"])}
                          for p in (next_gw_lineup or current_lineup)],
        "horizon_lineup": HORIZON_LINEUP,
        "captain_recommendation": captain_recommendation,
        "next_gw_predicted_total": next_gw_total,
        "current_predicted_total": current_total,
        "top_team_predicted_total": top_total,
        "rating_pct": rating_pct,
        "transfer_scenarios": transfer_scenarios,
    }
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    # One line per run: what was recommended, so the next run for the same gameweek can apply the
    # stickiness rule, and so recommendation churn itself becomes measurable later.
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "season": season_of(bootstrap),
            "event": event, "upcoming_event": upcoming_event,
            "recommended": ({
                "wait_weeks": recommended_plan["wait_weeks"], "transfers": recommended_plan["transfers"],
                "in_ids": [x["id"] for x in recommended_plan["transfers_in"]],
                "in_names": [x["web_name"] for x in recommended_plan["transfers_in"]],
                "out_ids": [x["id"] for x in recommended_plan["transfers_out"]],
                "out_names": [x["web_name"] for x in recommended_plan["transfers_out"]],
                "net_gain": recommended_plan["net_gain"],
            } if recommended_plan else None),
            "captain": captain_recommendation["chosen_name"] if captain_recommendation else None,
            "held_for_stability": held_for_stability,
            "protected_recent_buys": protected_names,
        }) + "\n")

    print(f"{manager_name}'s team \"{entry.get('name')}\" going into GW{upcoming_event} "
          f"({free_transfers} free transfer(s) available)")
    if protected_names:
        print(f"  Stability: not offering to sell recent buys {', '.join(protected_names)} "
              f"(bought within {RECENT_BUY_WEEKS} GWs, unflagged).")
    for note in discount_notes:
        print(f"  Discount note: {note['note']}")
    if held_for_stability and previous_move:
        print(f"  Stability: keeping last run's recommendation ({', '.join(previous_move['out_names'])} -> "
              f"{', '.join(previous_move['in_names'])}) -- the new best option didn't beat it by {CHURN_MARGIN} pts.")
    print(f"  Budget: £{bank_raw / 10:.1f}m bank + £{current_value / 10:.1f}m squad selling value"
          + (f" (£{selling_shortfall / 10:.1f}m less than listed prices, per FPL's sell-at-half-the-rise rule)"
             if selling_shortfall else " (no player has risen yet, so selling = listed)"))
    print(f"  GW{upcoming_event} only: {next_gw_total} pts predicted from the best XI this week")
    print(f"  {HORIZON_GAMEWEEKS}-GW outlook: {current_total} pts "
          f"({rating_pct}% of the model's own best-possible {top_total}-pt squad)")
    if next_gw_lineup:
        captain = next((p for p in next_gw_lineup if p["is_captain"]), None)
        bench = [p for p in next_gw_lineup if not p["is_starter"]]
        starters = [p for p in next_gw_lineup if p["is_starter"]]
        if captain:
            print(f"  Captain this week: {captain['web_name']} ({captain['predicted_points']:.2f} pts)")
        if bench:
            order = ", ".join(f"{p['web_name']} {p['predicted_points']:.2f}"
                              for p in sorted(bench, key=lambda p: -p["predicted_points"]))
            print(f"  Bench (best first): {order}")

        # Mean plus P(8+ haul) -- the quantity the armband is really a bet on. The 80% interval that
        # used to be shown here spanned 0-13 for every realistic option and told you nothing.
        ranked = sorted(starters, key=lambda p: -p["predicted_points"])[:4]
        print("  Captain options (predicted mean / chance of an 8+ haul / overall ownership / bookmakers' chance to score):")
        for p in ranked:
            market = p.get("p_goal_market")
            market_note = f"  market {100 * market:>3.0f}% to score" if market is not None and market == market and market > 0 else ""
            print(f"    {p['web_name']:<16} {p['predicted_points']:>5.2f}  "
                  f"{100 * (p.get('haul_prob') or 0):>4.0f}% haul  {p.get('ownership_pct') or 0:>5.1f}% owned{market_note}")
        if captain_recommendation:
            print(f"  {captain_recommendation['reason']}")
    def league_note(player):
        pct = player.get("league_ownership_pct")
        return f" ({pct:.0f}% of top {league['top_n']})" if league and pct is not None else ""

    def move_text(out_player, in_player):
        # Season PPG on both sides of every move. The model has no strong points-track-record
        # signal of its own (see PPG_FEATURES), so a sale of a high-PPG player should be visible
        # as exactly that -- De Cuyper (6.9 PPG) -> Silva (4.4) was offered in GW12 as "+13".
        ppg = f" [PPG {out_player.get('season_ppg') or 0:.1f} -> {in_player.get('season_ppg') or 0:.1f}]"
        ei = in_player.get("elite_interest")
        elite = f" [elite interest {100 * ei:.0f}%]" if ei is not None and ei == ei else ""
        return f"{out_player['web_name']} -> {in_player['web_name']}{league_note(in_player)}{ppg}{elite}"

    if league:
        print(f"  League context: {league['top_n']} rivals ahead of you in \"{league['league_name']}\" "
              f"-- the ownership % next to each incoming player below is how many of THEM already own "
              f"him, not overall FPL ownership.")
    for n in transfer_counts:
        options = transfer_scenarios[str(n)]
        hit_note = "" if n <= free_transfers else f", includes a {(n - free_transfers) * HIT_COST_PER_TRANSFER}-pt hit"
        if not options:
            print(f"  With {n} transfer(s){hit_note}: no changes beat your current squad")
            continue
        print(f"  With {n} transfer(s){hit_note}, top {len(options)} option(s):")
        for rank, s in enumerate(options, start=1):
            moves = ", ".join(move_text(o, i) for o, i in zip(s["transfers_out"], s["transfers_in"]))
            hit_part = f" - {s['hit_cost']} hit" if s["hit_cost"] else ""
            print(f"    {rank}. raw {s['raw_gain']:+.2f} x{s['shrinkage_applied']:.2f} -> "
                  f"{s['expected_gain']:+.2f}{hit_part} = net {s['net_gain']:+.2f}  -- {moves}")
    if unlocked_alternative:
        u = unlocked_alternative
        moves = ", ".join(move_text(o, i) for o, i in zip(u["transfers_out"], u["transfers_in"]))
        hit_part = f" - {u['hit_cost']} hit" if u["hit_cost"] else ""
        print(f"  FLAG -- undoing a recent buy would do better than the protected recommendation (+{best_net_gain:.2f}):")
        print(f"    {u['transfers']} transfer(s): raw {u['raw_gain']:+.2f} -> {u['expected_gain']:+.2f}{hit_part} = net {u['net_gain']:+.2f}  -- {moves}")
        print(f"    Sells {', '.join(u['undoes'])}, bought within the last {RECENT_BUY_WEEKS} GWs. Protection is a churn guard, not a verdict -- your call.")

    if recommended_transfers == 0:
        print(f"\nRecommendation: HOLD. No transfer combination found nets a real gain over your "
              f"current squad -- banking would take you to {next_week_free_transfers_if_hold} free "
              f"transfer(s) next week.")
    else:
        print(f"\nRecommendation: use {recommended_transfers} transfer(s) now for a net gain of "
              f"+{best_net_gain:.2f} pts over {HORIZON_GAMEWEEKS} GWs.")
    print()
    print("USE THEM OR BANK THEM -- every option scored as extra points over the SAME next "
          f"{HORIZON_GAMEWEEKS} gameweeks, so waiting is charged for the week of gain it costs:")
    print(f"  {'Plan':<34}{'Raw':<9}{'Discounted':<12}{'Hit':<6}{'Net':<9}Move")
    for plan in bank_plans[:8]:
        when = "act now" if not plan["wait_weeks"] else f"bank {plan['wait_weeks']}wk"
        label = f"{when}, {plan['transfers']} transfer(s) w/ {plan['free_transfers_then']} free"
        moves = ", ".join(move_text(o, i) for o, i in zip(plan["transfers_out"], plan["transfers_in"]))
        flag = "" if plan["calibrated"] else " *"
        print(f"  {label:<34}{plan['raw_gain']:<+9.2f}{plan['expected_gain']:<+12.2f}"
              f"{plan['hit_cost']:<6}{plan['net_gain']:<+9.2f}{moves}{flag}")
    if not hold_uncalibrated:
        print(f"  * Banked gains carry an extra x{HOLD_GAIN_SHRINKAGE} deferral discount on top of "
              f"position shrinkage -- measured over 440 paired replays where both arms spend the "
              f"same transfers over the same weeks.")
    if bank_rejected_as_marginal and hold_best and act_now_best:
        print(f"  Banking ranked highest ({hold_best['net_gain']:+.2f} vs {act_now_best['net_gain']:+.2f}) "
              f"but by less than {HOLD_DECISION_MARGIN:.0f} pts, which is inside what the hold "
              f"calibration can resolve (measured edge +0.70, 90% CI [-0.99, +2.24], banking won "
              f"49% of pairs) -- so it is not recommended.")

    if chip_timing["best_free_hit_week"]:
        print()
        print(f"CHIP TIMING (visible only within the model's {chip_timing['horizon_weeks']}-week "
              f"horizon -- a later blank/double will not show until it enters this window):")
        fh = chip_timing["best_free_hit_week"]
        print(f"  Free Hit: best week so far is GW{fh['event']} ({fh['optimal']:.1f} unconstrained "
              f"vs {fh['current']:.1f} for your saved squad, a {fh['gap']:+.1f} gap). Free Hit "
              f"reverts after one week, so only a real single-week spike (a blank or a double) "
              f"makes it worth it -- a small, similar gap every week is not a signal to act on.")
        gaps = [w["gap"] for w in chip_timing["free_hit"]]
        if gaps and (max(gaps) - min(gaps)) < 2.0:
            print(f"  Free Hit gaps are flat across the window right now ({min(gaps):+.1f} to "
                  f"{max(gaps):+.1f}) -- no standout week yet. Expected early season, before "
                  f"blanks/doubles from cup exits and fixture pile-ups appear in the fixtures.")
        wc = chip_timing["wildcard_now"]
        if wc:
            print(f"  Wildcard now would net {wc['gap']:+.1f} pts over the {wc['weeks_remaining']} "
                  f"visible weeks ({wc['gap_per_week']:+.1f}/week) -- this is the same gap as your "
                  f"rating vs the model's best-possible squad, just isolated as a number.")
            if chip_timing["wildcard_gap_fading"]:
                print(f"  But that gap is FADING across the visible window (down to "
                      f"{chip_timing['wildcard'][-1]['gap_per_week']:+.1f}/week by the last week "
                      f"visible) -- some of it may be a short-term blip (an injury, a rough run of "
                      f"fixtures) rather than a structural problem, so it is worth checking why "
                      f"before spending a wildcard on it.")
            else:
                print(f"  That gap holds up across the visible window rather than fading -- a "
                      f"steadier signal that it reflects a real, structural squad problem.")
        wc_options = chip_timing.get("wildcard_now_options") or []
        for idx, option in enumerate(wc_options, start=1):
            squad = option["squad"]
            starters = sorted((p for p in squad if p["is_starter"]),
                              key=lambda p: (["GK", "DEF", "MID", "FWD"].index(p["position"]), -p["predicted_points"]))
            bench = sorted((p for p in squad if not p["is_starter"]), key=lambda p: -p["predicted_points"])
            print(f"  Wildcard option {idx} ({option['true_total']:.2f} pts, weekly-optimal captaincy): "
                  + ", ".join(f"{p['web_name']} ({p['position']})" for p in starters)
                  + f"  |  bench: " + ", ".join(p["web_name"] for p in bench))

    if first_set_chips:
        print(f"\nFIRST-SET CHIPS -- unused chips are lost at the GW{FIRST_CHIP_SET_LAST_EVENT} deadline. No blank or double "
              f"before then, so each is worth its single-week value in the best ordinary week:")
        for a in first_set_chips:
            values = ", ".join(f"GW{w['event']} {w['value']:.1f}" for w in a["weeks"])
            who = f" ({a['extra']})" if a.get("extra") else ""
            print(f"  {a['label']:<14} {a['action']:<18} best visible GW{a['best_event']} = {a['best_value']:.1f} pts{who} -- {a['reason']}. By week: {values}")

    if sell_signals_list:
        print("\nSELL SIGNALS (minutes and money, tested on two seasons; blanks and hot streaks are not sell signals):")
        for s in sell_signals_list:
            print(f"  [{s['level'].upper():<5}] {s['note']}")

    rising = sorted((p for p in all_players
                     if (price_pressure.get(p["id"]) or {}).get("direction") == "rising"),
                    key=lambda p: -price_pressure[p["id"]]["rate"])[:8]
    falling_mine = [p for p in current_players
                    if (price_pressure.get(p["id"]) or {}).get("direction") == "falling"]
    print("\nPrice timing -- bottom/top decile of this week's net transfer flow. Predicts the "
          "market, NOT points (see compute_price_pressure):")
    if falling_mine:
        names = ", ".join(f"{p['web_name']} ({price_pressure[p['id']]['rate']:+.2f})" for p in falling_mine)
        print(f"  Yours being sold off -- ~21% fall next GW vs ~6% base: {names}")
    else:
        print("  None of your players are in the week's most-sold decile.")
    if rising:
        names = ", ".join(f"{p['web_name']} ({price_pressure[p['id']]['rate']:+.2f})" for p in rising)
        print(f"  Most bought -- ~14% rise next GW vs ~2% base: {names}")

    if hit_rejected:
        print(f"A hit-paying option scored higher on the raw numbers but by less than "
              f"{HIT_DECISION_MARGIN:.0f} pts, which is inside what the gain calibration can "
              f"actually resolve -- not recommending it. A hit is also irreversible and spends a "
              f"transfer that would otherwise bank.")
    rates = ", ".join(f"{pos} {rate:.2f}" for pos, rate in TRANSFER_GAIN_SHRINKAGE_BY_POSITION.items())
    print(
        f"(Gains are discounted by position before netting off any hit -- {rates}. "
        "calibrate_transfer_gains.py measured how much of a predicted transfer gain actually "
        "materialises: forward swaps deliver least, defender swaps most. This also only measures "
        "the cost of waiting, not the value of waiting, which depends on information the model "
        "doesn't have yet.)"
    )
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    ensure_utf8_stdout()
    main()
