# Refreshes the FPL Scouting Report end to end: backtests, retrains, re-picks, rebuilds the dashboard
# and pushes it to GitHub Pages. Manual only -- run whenever you want fresh data (ideally the morning
# of every deadline); there's no scheduled autorun for this. From PowerShell: .\refresh_dashboard.ps1
#
# Hyperparameter tuning runs at most once every TUNE_EVERY_DAYS. It used to run on every refresh, which
# meant a random search over a static archive could re-pick different settings on identical data and
# reshuffle the whole ranking for no reason (see SEASON_REVIEW_GW1-6.md, "why the algorithm changes").
# A weekly refresh now only retrains on new data; the settings stay put between monthly tunes.
# Force a tune with: .\refresh_dashboard.ps1 -Tune
param([switch]$Tune)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$TUNE_EVERY_DAYS = 28

# Regression tests first (tests/test_core.py, no network): a broken change stops the run here,
# before anything is retrained, rewritten or published.
Write-Host "Running regression tests..." -ForegroundColor Cyan
# unittest reports on stderr even when every test passes, and Windows PowerShell 5.1 turns any
# stderr line into a terminating error under $ErrorActionPreference = "Stop" (same trap as git push).
# Run it through cmd so the redirect happens outside PowerShell; the exit code is the real signal.
cmd /c ".\fpl_env\Scripts\python.exe -W ignore -m unittest discover -s tests 2>&1"
if ($LASTEXITCODE -ne 0) { throw "tests failed -- nothing refreshed" }

Write-Host "`nBacktesting current accuracy..." -ForegroundColor Cyan
& ".\fpl_env\Scripts\python.exe" backtest_model.py
if ($LASTEXITCODE -ne 0) { throw "backtest_model.py failed" }

$tuneDue = $Tune
if (-not $tuneDue) {
    if (Test-Path "fpl_ml_tuning.json") {
        $tuning = Get-Content "fpl_ml_tuning.json" -Raw | ConvertFrom-Json
        $last = $null
        if ($tuning.PSObject.Properties.Name -contains "generated_at") { $last = [datetime]$tuning.generated_at }
        if ($null -eq $last -or ((Get-Date).ToUniversalTime() - $last.ToUniversalTime()).TotalDays -ge $TUNE_EVERY_DAYS) { $tuneDue = $true }
    } else { $tuneDue = $true }
}
if ($tuneDue) {
    Write-Host "`nSearching for better hyperparameters (--apply, due every $TUNE_EVERY_DAYS days)..." -ForegroundColor Cyan
    & ".\fpl_env\Scripts\python.exe" tune_model.py --apply
    if ($LASTEXITCODE -ne 0) { throw "tune_model.py failed" }
} else {
    Write-Host "`nSkipping hyperparameter tuning (last tuned within $TUNE_EVERY_DAYS days; pass -Tune to force)." -ForegroundColor DarkGray
}

Write-Host "`nRunning model (fetch + train + predict)..." -ForegroundColor Cyan
& ".\fpl_env\Scripts\python.exe" fpl_ml_model.py
if ($LASTEXITCODE -eq 2) {
    # A gameweek is in progress: the model refused to run on half-played data. Everything after
    # this step would only re-publish last week's predictions, so stop here and push nothing.
    Write-Host "`nGameweek in progress -- nothing refreshed or pushed. Run again once its matches finish." -ForegroundColor Yellow
    exit 0
}
if ($LASTEXITCODE -ne 0) { throw "fpl_ml_model.py failed" }

Write-Host "`nPredicting match results (win/draw/loss, scorelines, clean sheets)..." -ForegroundColor Cyan
& ".\fpl_env\Scripts\python.exe" match_model.py
if ($LASTEXITCODE -ne 0) { throw "match_model.py failed" }
& ".\fpl_env\Scripts\python.exe" leagues_model.py
if ($LASTEXITCODE -ne 0) { throw "leagues_model.py failed" }

# Player-level bookmaker odds (anytime scorer / assists / shots on target) for the next gameweek,
# via The Odds API with ODDS_API_KEY from the user environment. 30 credits a gameweek on the free
# tier. Runs after match_model.py because the margin is removed by scaling to the match model's
# team expected goals. Non-fatal: a failure here must not stop the refresh.
Write-Host "`nFetching player-level bookmaker odds for the next gameweek..." -ForegroundColor Cyan
& ".\fpl_env\Scripts\python.exe" player_odds.py
if ($LASTEXITCODE -ne 0) { Write-Host "player_odds.py failed -- continuing without market odds" -ForegroundColor Yellow }

# Elite interest: refreshes the 150-manager elite sample and predicts who they buy this week, plus the
# first-wave screen (see elite_interest.py). Evidence next to the model, not an input, until the live
# scorecard has four scored weeks. Non-fatal.
Write-Host "`nScoring elite interest and the first-wave screen..." -ForegroundColor Cyan
& ".\fpl_env\Scripts\python.exe" elite_interest.py
if ($LASTEXITCODE -ne 0) { Write-Host "elite_interest.py failed -- continuing without it" -ForegroundColor Yellow }

Write-Host "`nScoring past picks / picking this gameweek's team..." -ForegroundColor Cyan
& ".\fpl_env\Scripts\python.exe" pick_team.py
if ($LASTEXITCODE -ne 0) { throw "pick_team.py failed" }

Write-Host "`nRating my real team and checking transfers..." -ForegroundColor Cyan
& ".\fpl_env\Scripts\python.exe" fetch_my_team.py
if ($LASTEXITCODE -ne 0) { throw "fetch_my_team.py failed" }

Write-Host "`nBuilding dashboard..." -ForegroundColor Cyan
& ".\fpl_env\Scripts\python.exe" build_dashboard.py
if ($LASTEXITCODE -ne 0) { throw "build_dashboard.py failed" }

Write-Host "`nPushing to GitHub Pages..." -ForegroundColor Cyan
git add fpl_ml_tuned.json fpl_ml_accuracy_history.jsonl fpl_ml_team_history.jsonl my_fpl_team_history.jsonl prediction_history docs/index.html

$staged = git diff --cached --name-only
if ($staged) {
    git commit -m "Refresh dashboard data: $(Get-Date -Format 'yyyy-MM-dd')"
    # git writes its push summary ("To https://...") to stderr even on success, which Windows
    # PowerShell 5.1 turns into a NativeCommandError under $ErrorActionPreference = "Stop" -- the
    # push had succeeded but the script reported failure. --porcelain puts the summary on stdout;
    # the exit code is still the real signal.
    git push --porcelain
    if ($LASTEXITCODE -ne 0) { throw "git push failed" }
    Write-Host "`nDone. Live at https://coxy04.github.io/FPL_SCOUTING_REPORT/" -ForegroundColor Green
} else {
    Write-Host "`nNo changes to push (data identical to last run)." -ForegroundColor Yellow
}
