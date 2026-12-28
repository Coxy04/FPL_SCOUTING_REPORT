"""Is a video due right now? The workflow runs this every couple of hours; almost every run says no.

Due when the next deadline is close, every earlier match has been played, the last gameweek's bonus
points are confirmed (so predicted vs actual is final), and this gameweek has no video yet.
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

LEDGER = Path(__file__).resolve().parent / "published.json"
OPENS_HOURS, CLOSES_HOURS = 30, 3    # the run itself needs up to a couple of hours


def parse(stamp):
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def key_for(events, event_id):
    year = parse(min(events, key=lambda e: e["id"])["deadline_time"]).year
    return f"{year}-{(year + 1) % 100:02d}-gw{event_id:02d}"


def ledger():
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else {}


def decide(events, fixtures, done, now):
    """(due, reason, gameweek)"""
    upcoming = [e for e in events if parse(e["deadline_time"]) > now]
    if not upcoming:
        return False, "season over", None
    nxt = min(upcoming, key=lambda e: parse(e["deadline_time"]))
    gw, hours = nxt["id"], (parse(nxt["deadline_time"]) - now).total_seconds() / 3600
    if key_for(events, gw) in done:
        return False, f"GW{gw} already published", gw
    if not CLOSES_HOURS <= hours <= OPENS_HOURS:
        return False, f"GW{gw} deadline is {hours:.0f}h away; window is {CLOSES_HOURS}-{OPENS_HOURS}h", gw
    previous = [e for e in events if e["id"] == gw - 1]
    if not previous:
        return False, "nothing to review before the first gameweek", gw
    if not all(f["finished_provisional"] for f in fixtures if f.get("event") == gw - 1):
        return False, f"GW{gw - 1} is still being played", gw
    if not (previous[0]["finished"] and previous[0]["data_checked"]):
        return False, f"GW{gw - 1} bonus points not confirmed yet", gw
    return True, f"GW{gw} deadline in {hours:.0f}h", gw


def main():
    import requests
    get = lambda path: requests.get(f"https://fantasy.premierleague.com/api/{path}/", timeout=30,
                                    headers={"User-Agent": "Mozilla/5.0"})
    responses = [get("bootstrap-static"), get("fixtures")]
    for r in responses:
        r.raise_for_status()
    done = {k for k, v in ledger().items() if v.get("video_id")}
    due, reason, gw = decide(responses[0].json()["events"], responses[1].json(), done, datetime.now(timezone.utc))
    if "--force" in sys.argv and not due:
        due, reason = True, f"forced ({reason})"
    print(f"due={str(due).lower()}: {reason}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"due={str(due).lower()}\ngameweek={gw or ''}\n")


if __name__ == "__main__":
    main()
