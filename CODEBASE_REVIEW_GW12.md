# Codebase review and improvement plan after GW12

Written 2026-12-01. Position: GW12 scored 27 against a game average of 46 (Isak captained for 4 while
Haaland scored 9 on the far side of a transfer; Slater's 13 sat on the bench). Season total 582,
overall rank 7.58M. Target set by Nathan: top 100k. This document is the full audit he asked for:
what the code is, what it has been shown to do, what is wrong with it, what the best managers do
differently, which data we are not using, and what to build next, in order, with the validation
each step must pass before it ships.

Companion documents: `SEASON_REVIEW_GW1-6.md`, `FUNDAMENTAL_REVIEW_GW8.md`. Scripts cited here are
in the repo; every number is reproducible from them.

---

## 1. The verdict in six lines

1. The codebase is sound at the model layer and weak at the decision layer. Per-position LightGBM
   with lagged features, conformal intervals and a haul classifier is the right shape; on last
   season's replay it is the best ranker tested. The transfer/captain/chip logic around it is a
   long chain of hand-set margins and locks, some calibrated, several not, in a 531-line `main`.
2. Two real bugs were found in this audit and fixed today: the transfer optimiser understated the
   budget by the whole selling shortfall (£1.3m this week), and the interval margin was feeding on
   itself. A third behaviour, recent-buy protection hiding the best move outright, was fixed on
   deadline night.
3. The model has a measurable five-week edge and no measurable one-week edge. Live this season its
   5-week forecast ranks the next five weeks' points at 0.50 (season PPG: 0.38). Its next-week
   ranking is 0.04. Every weekly disaster this season is consistent with that: one week of points is
   about 90% noise for any method.
4. The biggest data gap is player-level bookmaker odds. Every commercial expected-points service is
   built on anytime-goalscorer, assist and clean-sheet prices plus a minutes model. We use match
   odds only (tested, no gain) and no minutes model beyond a recency-weighted average.
5. The second gap is inside the FPL API we already call: BPS, ICT, starts, expected goal
   involvements and FPL's own `ep_next` are returned on every request and not used.
6. Top 100k this season is not reachable from 7.58M; what is reachable is the habits that get a
   squad there next season, and they can be measured from now. The elite study in section 6 puts
   numbers on them: the top-100k manager is 12 points a week above average, Nathan 5 below, and 7
   of that 17-point gap is the captain. A squad nobody has touched since GW1 is 151 points ahead.

---

## 2. What the codebase is

31 Python files, about 7,900 lines, no tests. `refresh_dashboard.ps1` runs the production chain by
hand (never scheduled, by rule):

| Step | Module | Does | Writes |
|---|---|---|---|
| 1 | `backtest_model.py` | Holds out the last 5 GWs of the 2025-26 archive, computes ranking metrics, scores live snapshots, rewrites `QUANTILE_MARGIN` in the model source | `fpl_ml_backtest.json`, `fpl_ml_live_scorecard.json`, accuracy history |
| 2 | `tune_model.py` (every 28 days) | Random search over per-position LightGBM params; rewrites `POSITION_MODEL_PARAMS` | `fpl_ml_tuning.json` |
| 3 | `fpl_ml_model.py` | Fetches FPL + archive + Understat, builds lagged features, trains mean/quantile/haul models per position, predicts 5 GWs | predictions CSV, team matches, snapshot `prediction_history/gwNN.csv.gz` |
| 4 | `match_model.py`, `leagues_model.py` | Dixon-Coles match-result models for the PL and 7 other divisions, validated against closing odds | match and league predictions JSON |
| 5 | `pick_team.py` | Scores last week's model/template squads, picks this week's with a MILP | `fpl_ml_team_history.jsonl` |
| 6 | `fetch_my_team.py` | Rates Nathan's real squad; transfer search with hits, banking, chips, captaincy, league ownership, churn and recent-buy rules | `my_fpl_team.json` |
| 7 | `build_dashboard.py` | Bakes everything into `docs/index.html` and pushes to GitHub Pages | dashboard |

Around it: 14 ablation scripts, 3 calibration scripts, 2 signal studies, a deployment replay and
(from today) the elite-manager study. None of them run in the pipeline; each exists to justify one
constant or reject one idea, and the memory file records which.

Data sources: FPL API (bootstrap, fixtures, ~800 per-player histories, entry/league endpoints),
the vaastav GitHub archive (two past seasons), Understat (down since November; three-level
fallback to FPL's own xG), football-data.co.uk (results and odds for 8 divisions). Only the FPL
calls in the model have retries; `fetch_my_team.py`, `pick_team.py` and `match_model.py` call the
API bare. The archive is downloaded uncached several times per refresh.

Feature set (35 columns, per-position models on 31): recency-weighted minutes and their spread,
lagged xG/xA/xGC/bonus/defensive actions, home/away, FDR, price, own and opponent xG form (6
matches), Understat per-90s (zero while Understat is down), rest days, set-piece flags, and from
this week points form and season PPG (excluded for forwards after ablation).

---

## 3. What is validated and what is not

Calibrated by replay or ablation, with the script that did it:

| Constant | Value | Evidence |
|---|---|---|
| Position model params, half-lives, playing-time denominators | per position | `tune_model.py`, `backtest_deployment.py` |
| `MINUTES_EWM_HALFLIFE` | 3.0 | `ablation_minutes_signal.py` |
| `TRANSFER_GAIN_SHRINKAGE` and by position | 0.66; GK .61 DEF .78 MID .62 FWD .37 | `calibrate_transfer_gains.py` (288 scenarios) |
| `HOLD_GAIN_SHRINKAGE`, `HOLD_DECISION_MARGIN` | 0.55, 2.0 | `calibrate_hold_value.py` (440 paired replays) |
| `CAPTAIN_TEMPLATE_MARGIN` | 1.5 | `calibrate_captaincy.py` (35 decisions; curve peaks at 1.5) |
| `QUANTILE_MARGIN` | per position | conformal, rewritten each refresh |
| Match-model params | half-life 15, shrink 1, rho -0.14 | `match_model.validate()` vs closing odds |
| Price pressure deciles | 0.10 | `ablation_price_trajectory.py` |
| Points features | GK/DEF/MID only | `ablation_ppg_features.py` |

Hand-set and never replayed: `CHURN_MARGIN` 1.5, `RECENT_BUY_WEEKS` 3, `HIT_DECISION_MARGIN` 3.0,
`MAX_BANK_WEEKS` 2, `TEAM_FORM_WINDOW` 6, the 5-GW horizon, `HAUL_THRESHOLD` 8, the 0-15 clip,
`BIAS_WEIGHT` 0.25 in the tuning loss, `POSITION_POOLING_WEIGHT` 0.5, `start_index` 40 in the
match model, and the naive baselines in both match models (which differ from each other).

Ideas tested and rejected, so they are not re-proposed: match odds as features, a
start-probability model, longer form windows, more seasons, Poisson targets, a pooled model,
recalibration, train/serve skew as the explanation for live weakness, points-track-record features
(wash), haul-weighted selection (loses 6.5 pts/week and gives fewer big weeks).

---

## 4. Where the model stands

Replay, 2025-26, deployment-matching (train on 2024-25 + current GW<=N, test N+1..N+5):

| Test | Model | Best alternative |
|---|---|---|
| Next-week ranking, cross-position pool, Spearman | 0.11 | season PPG lower |
| Next-week top-10 by forecast, actual mean | 4.9 | |
| Five-week sum among regulars, Spearman | 0.375 | season PPG 0.269, last-6 PPG 0.237 |
| Five-week top-15 by forecast, actual mean | 23.1 | PPG 20.4 |
| Captain = model argmax, pts/week | 5.55 | q90 quantile 5.85; haul prob 4.47 |

Live, 2026-27:

| Test | Model | Comparison |
|---|---|---|
| Next-week pool Spearman, GW3-11 pooled | 0.04 | ownership 0.09 |
| Five-week forecast vs next-5 actual, snapshots GW3-8 | 0.50 | season PPG 0.38 |
| Five-week top-15 by forecast, actual mean | 18.3 | PPG 16.0 |
| Captain points, 8 weeks | model 36 | most-owned 48, best possible 128 |
| Model squad vs template vs game average, GW7-12 | 290 | 275 / 287 |

Reading: the five-week forecast is the product's real asset and it works live. Nothing ranks a
single week, including the market-leading services (one published backtest reports 0.81 vs 1.05
MAE against FPL's own xP, on a target whose weekly standard deviation is about 2.5). The captain
decision is where the model loses to the crowd, and the rule that defers to the most-owned player
unless the model's pick clears 1.5 points is the calibrated answer; the Isak call cleared it (2.3)
and lost, which is what a 41% shot does 59% of the time.

Match models: the PL model closes 86-90% of the gap between a naive guess and the bookmakers;
Championship, League One, League Two and the Scottish Premiership close 59-67%; the Scottish
Championship 5%. They are a separate product and do not feed the FPL model.

---

## 5. Bugs found in this audit

Fixed today:

- **Transfer budget understated** (`fetch_my_team.pick_with_transfers`). Every squad member was
  charged at listed price against a budget of bank plus selling value. A kept player whose price
  had risen was charged more than he would refund, so the budget was short by the whole selling
  shortfall: £1.3m this week. Kept players now cost their selling price.
- **Interval margin feeding on itself** (`backtest_model.score_live_snapshots`). Live coverage was
  measured against bounds that already carried the previous widening, and the new margin was
  archive plus that extra. Snapshots now record the margin in force, the raw interval is recovered,
  and the final margin is the larger of archive and live.
- **Recent-buy lock hid the best move** (deadline night). Haaland to Isak never appeared because
  Haaland was protected. The lock is now shadowed by an unlocked search and the alternative is
  printed and saved when it beats the protected plan by the churn margin.

Open risks, in order of how likely they are to bite:

1. **Mid-gameweek runs push stale data.** When the model finds no target event it exits 0 and the
   rest of the chain, including the push, runs on last week's predictions.
2. **Self-modifying source plus auto-commit.** Two scripts rewrite constants in `fpl_ml_model.py`
   and the refresh then commits the file, sweeping up any uncommitted edits under a data-refresh
   message. The tuner has already silently overwritten a documented FWD override.
3. **Season rollover.** Season strings are hard-coded in five modules, snapshot and history files
   are keyed by gameweek with no season, and `pick_team` would refuse to pick next August because
   GW1-38 already exist in its history. Promoted clubs need adding to the Understat map by hand.
4. **No retries** in the three modules that call the FPL API bare; the API returned 503s for an
   hour after this deadline.
5. **No tests.** The MILP constraints, the self-rewriting, the selling-price logic and the
   rollover are all untested. The budget bug above would have been caught by a one-line test.
6. **Duplicated logic**: four near-identical PuLP squad models, two Spearman implementations, two
   retry helpers, three copies of the row-dict construction, two team-name maps.
7. **Team ID in the public dashboard.** `my_fpl_team.json` carries the entry ID into
   `docs/index.html`, against the module's own privacy comment.

---

## 6. What the best managers do, and what our data says about it

`elite_study.py` samples 50 managers at each of four rank tiers from the overall league (ranks
1-50, ~10k, ~100k, ~1M) plus Nathan, pulls every manager's picks, transfers, chips and weekly points
for GW1-12, and scores their decisions with our own data: the model's 5-week forecast at the time
(from the prediction snapshots, GW3 on) and season PPG at the time, against what the players then
scored. One caveat on the rank-1M sample: the 50 managers at that slice are a tie block with zero
transfers all season, so they are set-and-forget squads, and that is itself a finding.

### 6a. What a tier looks like

| | Top 50 | ~10k | ~100k | ~1M (untouched) | Nathan |
|---|---|---|---|---|---|
| Points after GW12 | 886 | 825 | 791 | 733 | 582 |
| Per week vs game average | +20.2 | +15.1 | +12.3 | +7.4 | -5.2 |
| Transfers (hits) | 8.6 (0.6) | 8.0 (0.1) | 9.0 (0.4) | 0 (0) | 11 (4) |
| Captain points per week | 15.1 | 14.4 | 13.8 | 12.7 | 6.8 |
| Captain = most-owned player | 59% | 56% | 58% | 59% | 44% |
| Captained Haaland | 56% | 56% | 58% | 71% | 42% |
| Premiums (£9.5m+) in squad | 1.5 | 1.7 | 1.9 | 1.7 | 2.0 |
| Points left on bench | 121 | 128 | 124 | 79 | 83 |
| Team value | 104.2 | 104.0 | 103.7 | 100.9 | 100.9 |

- The top-100k manager is at 66 points a week, 12 above average. Nathan is 5 below. The gap is 17
  a week, and the captain alone is 7 of it: the elite armband returns 14-15 doubled points a week,
  Nathan's 6.8.
- A GW1 squad never touched again sits at rank 1M on 733 points, 151 ahead of Nathan. Eleven
  transfers and four hits have cost more than doing nothing.
- The elite take almost no hits (0.1-0.6 all season) and make a transfer most weeks. They leave
  more on the bench than Nathan, not less; a deep bench is a feature of their squads, not a leak.
- Team value: the elite have built £3-4m of value through early buys of risers. Nathan is flat.

### 6b. The template, and how far Nathan is from it

Top-100k ownership at GW12: Groß 90%, Haaland 82%, N.Jackson 82%, Rogers 78%, De Cuyper 66%,
Tavernier 66%, Muharemović 66%, Calafiori 62%, Van Hecke 56%, Calvert-Lewin 54%, Konsa 54%,
Palmer 54%, Kinsky 50%, Vuskovic 44%, Verbrüggen 40%. Nathan owns 7 of those 15. The top 50 is
the same list with Haaland at 90% and Wirtz, Raya and Gabriel at the bottom of it. The untouched
rank-1M squads still own João Pedro (84%) and Szoboszlai (60%), the two players the elite sold most.

### 6c. Transfers, scored with our data (GW3 on, wildcard and free-hit weeks excluded)

| | Moves | Model agreed | PPG agreed | Realised gain per move | When model agreed | When it disagreed |
|---|---|---|---|---|---|---|
| Top 50 | 425 | 71% | 54% | +9.9 | +12.0 | +5.7 |
| ~10k | 393 | 74% | 62% | +8.2 | +11.0 | +2.5 |
| ~100k | 439 | 79% | 64% | +7.9 | +10.4 | +1.4 |
| Nathan | 11 | 90% | 91% | -1.6 | ~0 | +2.0 |

- Our 5-week model is a good judge of an elite move. Across 1,257 elite transfers, the moves the
  model agreed with realised +10 to +12 points over the following weeks; the ones it disagreed
  with, +1 to +6. That is the clearest evidence yet that the model's horizon is the right one.
- The elite agree with the model less often than Nathan does (71-79% vs 90%) and still gain far
  more per move. Agreement is not the problem; what they buy is. The elite bought N.Jackson,
  Tavernier, Van Hecke, Wirtz and Calvert-Lewin, and sold João Pedro, Szoboszlai, Fernandes and
  Hall, mostly weeks before the rest of the game. Nathan bought João Pedro in GW6 (-19 over six
  weeks), Cherki in GW7 (-13), Gvardiol in GW3 (-11) and sold Haaland in GW12 (-7 in one week).
- Nathan's moves were model-approved and lost anyway. Six of eleven were negative. The common
  thread is buying the player who just hauled (João Pedro, Cherki, Gibbs-White) at the top of his
  price and form, which is the one pattern the GW8 review warned about and the elite avoid.

### 6d. Captaincy, in real points (weeks with a model snapshot)

| | Weeks | Their own captain | Model's pick from their XI | Most-owned player |
|---|---|---|---|---|
| Top 50 | 450 | 6.19 | 5.94 | 6.33 |
| ~10k | 450 | 5.88 | 5.35 | 6.33 |
| ~100k | 450 | 5.83 | 5.24 | 6.33 |
| ~1M | 450 | 5.84 | 5.16 | 6.33 |
| Nathan | 9 | 2.44 | 2.11 | 6.33 |

- This season the most-owned player (Haaland in every week sampled) has out-captained every tier,
  including the top 50, and the model's pick from any XI. The elite captain Haaland 56-58% of
  weeks and lose a little when they deviate; Nathan captained him 42% of weeks and averaged 2.4
  base points from the armband, against 6.3 for simply following the crowd.
- The model's captain pick is worse than the crowd in every tier (5.2-5.9 vs 6.3). The calibrated
  rule that defers to the template unless the model clears 1.5 points is, on this evidence, still
  too generous to the model; the elite study suggests the margin should be higher, and the
  calibration should be rerun on this season's snapshots as well as last season's replay.

### 6e. Chips

Top-100k chip usage so far: Bench Boost GW1 (50%), Triple Captain GW3 (48%), Wildcard GW4 (44%),
Triple Captain GW7 (26%), Wildcard GW9/GW3, Bench Boost GW2/GW10, Free Hit GW3/GW12. The first set
of chips expires after the GW19 deadline. Nathan has used Triple Captain (GW3) and Wildcard (GW4);
his first Bench Boost and Free Hit are unused and will be lost in seven gameweeks. The elite are
not saving chips for doubles in the first half, because there are none before GW19; they spend
them on the best available single week.


### 6f. How they play: formation, squad shape, and the evidence behind every move

`elite_study_deep.py`, same sample. Every "evidence" number is computed from gameweeks before the
move was made.

**Formation (share of manager-weeks).** Top 50: 3-4-3 40%, 3-5-2 22%, 4-4-2 19%. Top 100k: 3-4-3
46%, 3-5-2 24%, 4-4-2 17%. Untouched rank-1M squads and Nathan: 4-4-2 most often (31%, 33%). The
good tiers play three at the back and seven attackers two weeks in three.

**Squad shape at GW12 (means, £m).**

| | GK | DEF | MID | FWD | Premiums | Bench value | Bench PPG | Nailed of 15 |
|---|---|---|---|---|---|---|---|---|
| Top 50 | 9.9 | 27.7 | 35.9 | 28.8 | 1.5 | 23.3 | 4.4 | 13.8 |
| ~100k | 9.8 | 26.4 | 36.9 | 28.5 | 1.9 | 23.4 | 4.4 | 13.1 |
| Nathan | 9.8 | 28.4 | 36.5 | 19.6 | 2.0 | 21.6 | 2.8 | 12.0 |

Nathan is £9m light up front (Barry, Furo and a premium) and £1-2m heavy at the back; his bench
averages 2.8 points a game against the elite's 4.4, and 12 of his 15 are nailed against 13-14.

**What a buy looks like at the moment it is made (tier medians).**

| | Pts last 3 | Season PPG | Mins last 3 | Next-5 FDR | Price | Owned | Model rank in position | Scored next 5 |
|---|---|---|---|---|---|---|---|---|
| Top 50 | 15 | 5.3 | 260 | 3.0 | 6.0 | 12.8% | 7 | 21 |
| ~10k | 17 | 5.5 | 257 | 2.8 | 6.1 | 15.2% | 7 | 21 |
| ~100k | 17 | 5.5 | 257 | 3.0 | 6.0 | 16.1% | 7 | 19 |
| Nathan | 19 | 7.3 | 247 | 3.0 | 7.8 | 27.9% | 1.5 | 15 |

- The elite buy the seventh-best player in a position by our model, at £6m, owned by one in
  seven managers, nailed (85-90% had played 60+ minutes in each of the last three) and in decent
  form. Nathan buys the best-ranked, dearest, most-owned player in form, and gets less from him.
- Share of buys already owned by more than 30% of the game: elite 8-10%, Nathan 36%. Share owned
  by under 10%: elite 32-39%, Nathan 18%. They move early; he moves with the crowd.
- Just hauled last week: elite 38-49% of buys, Nathan 45%. That pattern is not the difference;
  price, ownership and position-rank are.

**What a sell looks like.** Elite sells have a model rank of 27-38 in position and 28-35% carry a
minutes risk (under 180 of the last 270); they then score 8-10 over five weeks. Nathan's sells
follow a bad run (45% after under 6 points in three games, against 22-29%), have a model rank of
44, and then score 18 over five weeks. He sells on noise; they sell on structure.

**Captaincy by week, top-100k tier.** Not blind Haaland: Fernandes 60% in GW2, Palmer 64% in GW4,
a three-way split in GW6, Calvert-Lewin 42% in GW12. When they deviate it is as a bloc, on the
fixture, and the bloc is right more often than any individual.

**The moves that defined the season (top 100k, of 50 managers):** GW3 Cherki 21 / Foden 19 in, Mbeumo
22 out. GW4 Rogers 33 / Palmer 31 / Konsa 26 in, Fernandes 22 out. GW9 N.Jackson 36 in, João Pedro
43 out, the same week. GW12 Calvert-Lewin 19 / Wirtz 16 in, Palmer and Raya 10 out. Nathan bought
João Pedro in GW6, three weeks before 43 of 50 top-100k managers sold him.


### 6g. What the elite see before the crowd

`elite_leading_indicators.py`: a player x gameweek panel (5,896 rows, GW3-12) with every feature
computed from earlier gameweeks, the 150 elite managers' net buys as one label, and the overall
ownership change over the following three gameweeks as the other.

**Lead time.** 32 players had their ownership rise 5+ points inside four weeks this season; 22 of
them had an elite net buy of 5+ (of 150). The elite moved in the same week as the crowd's biggest
inflow 64% of the time, before it 18%, after it 18%. The ownership peak then came two to three
weeks later. So "before the crowd" means first wave of the same week, not weeks ahead: Rogers,
Palmer and Konsa in GW4, Jackson and Evanilson in GW9, all same-week as the inflow, with
ownership still climbing for a fortnight after. Nathan buys on the later waves (28% owned at the
time of a buy, against 13-16%).

**The week-before profile, among players owned by under 15% (medians).**

| | Pts last 1 | Pts last 3 | xGI last 3 | BPS last 3 | ICT last 3 | Owned | Owned change | Flow prev wk | Fixture swing | Scored next 5 | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Elite bought, crowd followed | 7 | 17 | 1.39 | 67 | 20.3 | 7.1% | +0.9 | +0.9% | +0.3 | 27 | 19 |
| Elite bought, crowd did not | 2 | 11 | 1.04 | 51 | 18.7 | 4.5% | +0.2 | +0.2% | +0.7 | 17 | 14 |
| Crowd followed without the elite | 7 | 17 | 0.81 | 63 | 15.6 | 3.5% | +0.7 | +0.3% | 0.0 | 26 | 50 |
| Everyone else, low-owned | 0 | 1 | 0.01 | 4 | 0.8 | 0.2% | 0 | 0 | 0 | 3 | 3,881 |

- The elite's successful picks had the strongest underlying numbers: xGI 1.39 over three games
  (the crowd's own picks 0.81), BPS 67, ICT 20. They were already moving: 7% owned, up 0.9 points
  the week before, with the inflow visible in the transfer flow.
- The elite buys the crowd did not follow had the better fixture swing (+0.7) but fewer points
  (2 last week, 11 over three). The elite buy on fixtures before the returns land; the crowd only
  comes once they have. Those picks still scored 17 over five weeks.
- The crowd's own picks were over-performers (goals and assists ahead of xGI by 0.6) and new
  starters. The elite's were not: their xGI was higher than their returns.
- Share of the elite-and-crowd group above the baseline's 80th percentile: points last 3, ICT,
  BPS and ownership 95%; prior-week flow and xGI 84%. Next-3 fixture difficulty 0%. Fixtures do
  not identify these players; recent output and underlying involvement do.

**A model of elite interest.** LightGBM on the same features, trained GW3-8, tested GW9-12:
predicts an elite net buy of 5+ with AUC 0.97 (the class is rare, so read the next number
instead) and 2.5 of its top ten each week are real elite buys. Top features: ICT last 3 (21%),
ownership (16%), fixture swing (9%), ownership change (9%), BPS (8%), model rank (6%).

The result that matters: among regulars, the predicted elite interest ranked the following five
weeks' points at 0.35 against 0.24 for our own points forecast on the same rows, and a
rank-average of the two at 0.34. Four test weeks, so it is a lead, not a proof; it is the first
signal found this season that beats the five-week model on its own horizon. ICT and BPS, both
free in the FPL API and absent from our features, carry most of it.

---

## 7. What the community and the commercial tools use that we do not

From the scan (sources at the end):

- **Player-level bookmaker odds.** Anytime goalscorer, assist and shots-on-target prices,
  de-vigged and scaled to team expected goals, are the core input of every public expected-points
  methodology found. The Odds API documents `player_goal_scorer_anytime`, `player_assists`,
  `player_shots_on_target` for the EPL through its per-event endpoint (US bookmakers only). Our
  `ablation_odds.py` tested match odds, which carry no player information, and found nothing; the
  player markets were never tested. Needs an API key registered to Nathan.
- **A minutes model.** The tools model start, sub and unused probabilities from recent starts at
  several memory lengths, club rest, and the European schedule. Ours is one recency-weighted
  average and a per-position cutoff. Minutes last six was the top signal for the next three weeks
  in the GW8 review, and every bad buy this season (Cherki, Furo, Dubravka) was a minutes failure.
- **Predicted lineups.** Sportmonks has a free `predictedLineups` include; Rotowire and Flashscore
  publish editorial predicted XIs per gameweek. Not yet tested for accuracy, and terms of use for
  scraping need checking.
- **Top-10k effective ownership.** The elite sites report it from LiveFPL; there is no public API.
  We can now sample it ourselves: the overall league is paginated by rank, which is how the elite
  study was built, and the same call gives ownership at any rank tier each week.
- **Fields already in the FPL API we ignore**: `bps` (the second-best 5-week signal in the GW8
  review), `influence`/`creativity`/`threat`/`ict_index`, `starts` and `starts_per_90`,
  `expected_goal_involvements`, `ep_next` (FPL's own next-week expected points, published before
  the deadline), `penalties_order`, `corners_and_indirect_freekicks_order`, per-GW `selected` and
  `transfers_balance`, and the per-fixture `stats` block.
- **Understat is gone for now** and FBref removed its advanced stats in January 2026. Sofascore and
  FotMob have no public API. Paid options exist (Sportmonks, TheStatsAPI); the free fallback we
  built, team form from FPL's own xG, is what the model has been running on since November.
- **What the elite were saying this week** (Scout, Fix): none of the popular captains was Haaland
  after three blanks; Calvert-Lewin was the pick; Wirtz the most-bought; the elite template is
  Haaland 100%, Groß 94%, Rogers 83%, Palmer 72-78%, Tavernier 50%; they roll transfers rather
  than take hits and were discussing December's six deadlines for chip timing.

---

## 8. Top 100k, honestly

The top-100k manager has averaged 66 points a week this season (791 after GW12) against a game average
of 49; the top 50 are at 74. From 582 after GW12 that cut-off is out of reach this season regardless of method: it
would need around 15 points a week above average for 26 weeks, and the best replayed version of
this system is worth a few points a month.

What is reachable this season is to run the rest of it the way a top-100k manager runs a season,
and to measure it. The elite study gives the habits in numbers. The scoreboard that matters from
here is Nathan's points minus the game average, averaged over rolling five-week windows, and the
same for the model's own squad. Positive and rising means the leaks are closed; weekly rank tells
you nothing.

---

## 9. Plan, in order, with the gate each step must pass

Status, end of 2026-12-01: items 1 and 2 are built and collecting live evidence (player odds
feed from GW13; BPS/ICT/threat/creativity/starts in the model, replay neutral: 5-week 0.363 to
0.360, next-week unchanged, so kept on the same standard as the PPG features). The elite-interest
model and first-wave screen (`elite_interest.py`, section 6g) run in every refresh and show on the
dashboard's Elite Radar; on their GW10-12 holdout the interest score ranked the next five weeks at
0.33 against 0.15 for the points model on the same rows. First-set chip advice is built. None of
the new signals changes a recommendation until the live scorecard has four scored weeks.


1. **Player-odds features** (needs Nathan's Odds API key). Fetch anytime-scorer, assist and
   shots-on-target prices for every PL fixture before each deadline, de-vig, convert to per-player
   expected goals/assists, store with the snapshot. Gate: four weeks of live snapshots scored on
   next-week ranking and captain points against the current model; adopt if it beats the 1.5-point
   captain margin test, i.e. if the model's captain pick starts beating the most-owned player.
   Nothing else on this list can be validated faster than four weeks, so this starts first.
2. **FPL-API fields as features**: BPS, ICT, starts, xGI, `ep_next`. Section 6g found ICT and BPS carry most of the elite-interest signal that out-ranked the points model on the next five weeks. Gate: the same deployment
   replay used for the PPG features (`ablation_ppg_features.py` pattern), next-week and five-week.
   Cheap, one afternoon, and `ep_next` is also a free benchmark the live scorecard should report.
3. **Minutes model**: start/sub/unused probabilities from starts, sub appearances, rest and the
   European schedule, replacing the single cutoff. Gate: `start_probability.py` already exists and
   was rejected once; the new version must beat the current rule on the replay's playing-time
   outcome and on live GW3-12 before it replaces anything.
4. **Pipeline hygiene** (no validation needed, just tests): stop the chain when there is no target
   event; retries on every FPL call; cache the archive; stop committing the model source from the
   refresh (write tuned constants to JSON and read them); season key on every history file; a test
   file covering the MILP budget, selling prices, lock/unlock flags, the captain rule and rollover.
5. **Decision-layer consolidation**: one squad MILP used by all four callers; the eight hand-set
   margins listed in section 3 either replayed or removed. Gate: each margin gets the paired-replay
   treatment `calibrate_hold_value.py` gave the hold decision, or is dropped.
6. **Effective-ownership strategy layer**: weekly sample of the rank-100k tier's ownership and
   captaincy (the elite study code), shown next to overall ownership on the dashboard, and used in
   the captain rule in place of overall ownership. Gate: the captain calibration rerun with
   tier ownership as the template.
7. **Predicted lineups**: only after 3, and only if a free source proves accurate on a month of
   actual lineups.

Two things that need no building, from section 6:

- **Captain margin**: rerun `calibrate_captaincy.py` on this season's snapshots as well as the
  replay. The elite data says the most-owned player has beaten every method this season; the rule
  should probably defer to the crowd at a higher margin than 1.5 until the model earns otherwise.
- **Chips**: the first-set Bench Boost and Free Hit expire after GW19. `evaluate_chip_timing` must
  know that, and recommend the best single week among GW13-19 rather than waiting for a double
  that cannot come in time.

Not on the list, because the data said no: haul-weighted picks, PPG-as-ranking, match odds as
features, longer windows, more seasons, a pooled model.

---

## Sources for section 7

- Open-source xPts methodology using anytime-scorer odds: https://github.com/Poyser90/fpl-dashboard
- Minutes-first expected points: https://fplcopilot.com/blog/fpl-expected-points-model and https://www.goaliqai.com/expected-points-in-fantasy-premier-league-explained/
- Published backtest vs FPL's own xP: https://bawler.ai/fpl/predicted-points and https://www.fplpulse.com/blog/fpl-predicted-points-model
- OpenFPL paper benchmarking against FPL Review: https://arxiv.org/pdf/2508.09992
- The Odds API soccer player props: https://the-odds-api.com/sports-odds-data/betting-markets.html
- Sportmonks predicted lineups: https://docs.sportmonks.com/v3/tutorials-and-guides/tutorials/includes/predicted-lineups
- Rotowire predicted lineups: https://www.rotowire.com/soccer/article/premier-league-predicted-lineups-for-gameweek-14-77221
- Elite managers GW12: https://www.fantasyfootballscout.co.uk/2026/11/30/how-fpl-harry-mark-sutherns-more-did-in-gameweek-12 and https://www.fantasyfootballfix.com/blog-index/fpl-gameweek-12-elite-manager-team-reveals-2026-27/
- FBref advanced stats removal, Understat as remaining free source: https://www.thestatsapi.com/blog/best-football-statistics-websites
- Rank percentiles: https://fploracle.team/blog/fpl-rank-percentile
