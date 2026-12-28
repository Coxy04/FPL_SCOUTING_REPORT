#!/usr/bin/env bash
# Linux version of refresh_dashboard.ps1 for the server: test, backtest, retrain, predict, pick, rebuild the
# dashboard. Same steps and order; committing and pushing is left to the caller.
# Exit code 2 means a gameweek is in progress and nothing was refreshed.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
TUNE_EVERY_DAYS=28

"$PY" -W ignore -m unittest tests.test_core
"$PY" backtest_model.py

if "$PY" - "$TUNE_EVERY_DAYS" <<'PY'
import json, sys
from datetime import datetime, timezone
try:
    last = datetime.fromisoformat(json.load(open("fpl_ml_tuning.json"))["generated_at"].replace("Z", "+00:00"))
except (OSError, KeyError, ValueError):
    sys.exit(0)
last = last if last.tzinfo else last.replace(tzinfo=timezone.utc)
sys.exit(0 if (datetime.now(timezone.utc) - last).days >= int(sys.argv[1]) else 1)
PY
then "$PY" tune_model.py --apply; else echo "Tuned within $TUNE_EVERY_DAYS days, skipping."; fi

code=0; "$PY" fpl_ml_model.py || code=$?
[ "$code" -eq 0 ] || { [ "$code" -eq 2 ] && echo "Gameweek in progress, nothing refreshed."; exit "$code"; }
"$PY" match_model.py
"$PY" leagues_model.py || echo "::warning::leagues_model.py failed, continuing (other leagues only, not used for FPL)"
"$PY" player_odds.py || echo "::warning::player_odds.py failed, continuing without market odds"
"$PY" elite_interest.py || echo "::warning::elite_interest.py failed, continuing without it"
"$PY" pick_team.py
"$PY" fetch_my_team.py
"$PY" build_dashboard.py
