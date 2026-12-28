"""Trials. One experiment is active at a time and each video gets the next variant in turn.

First-week results are pulled from YouTube Analytics once a video is 9 days old (the data lags by a day or
two) and TEST_LOG.md is rewritten from published.json, so every variant is judged over the same 7 days.
"""
import json
from datetime import date, timedelta
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
LOG = HERE / "TEST_LOG.md"
MIN_PER_VARIANT = 4


def load():
    return json.loads((HERE / "experiments.json").read_text(encoding="utf-8"))


def assign(published):
    """The active experiment's least-used variant, or None."""
    active = next((e for e in load() if e["status"] == "active"), None)
    if not active:
        return None
    used = [v["experiment"]["variant"] for v in published.values() if (v.get("experiment") or {}).get("id") == active["id"]]
    variant = min(active["variants"], key=used.count)    # ties go to the first listed
    return {"id": active["id"], "part": active["part"], "variant": variant, "instruction": active["variants"][variant]}


def collect(published, analytics, today=None):
    """Fill in 7-day results for videos old enough to have them."""
    today = today or date.today()
    for entry in published.values():
        start = date.fromisoformat(entry["published"][:10])
        if entry.get("results") or not entry.get("video_id") or today < start + timedelta(days=9):
            continue
        row = analytics.reports().query(
            ids="channel==MINE", startDate=str(start), endDate=str(start + timedelta(days=6)), filters=f"video=={entry['video_id']}",
            metrics="views,averageViewPercentage,averageViewDuration,likes,subscribersGained").execute().get("rows")
        if row:
            entry["results"] = dict(zip(["views", "watched_pct", "watched_seconds", "likes", "subscribers"], row[0]))


def render_log(published):
    out = ["# Test log", "",
           "Rewritten automatically after each video; edit `experiments.json` to change what is trialled. Set one experiment to",
           "`active` at a time so a result can be traced to one change. Results cover each video's first 7 days.", "",
           f"A variant needs at least {MIN_PER_VARIANT} videos before its average means much, and gameweeks differ (blanks, doubles, holidays),",
           "so treat small gaps as noise.", ""]
    for e in load():
        rows = [(k, v) for k, v in sorted(published.items()) if (v.get("experiment") or {}).get("id") == e["id"]]
        out += [f"## {e['id']} ({e['status']})", "", e["question"], "",
                "| Variant | What it means | Videos | Avg views | Avg watched | Verdict |", "|---|---|---|---|---|---|"]
        for name, text in e["variants"].items():
            done = [v["results"] for _, v in rows if v["experiment"]["variant"] == name and v.get("results")]
            views = f"{mean(r['views'] for r in done):,.0f}" if done else "-"
            watched = f"{mean(r['watched_pct'] for r in done):.0f}%" if done else "-"
            verdict = "enough data" if len(done) >= MIN_PER_VARIANT else f"needs {MIN_PER_VARIANT - len(done)} more"
            out.append(f"| {name} | {text} | {len(done)} | {views} | {watched} | {verdict} |")
        out.append("")
    out += ["## Every video", "", "| Gameweek | Title | Test | Variant | Views | Watched | Subs |", "|---|---|---|---|---|---|---|"]
    for k, v in sorted(published.items()):
        r, x = v.get("results") or {}, v.get("experiment") or {}
        out.append(f"| {k} | {v['title'].replace('|', '/')} | {x.get('id', '-')} | {x.get('variant', '-')} | {r.get('views', 'pending')} | "
                   f"{r.get('watched_pct', '-')} | {r.get('subscribers', '-')} |")
    LOG.write_text("\n".join(out) + "\n", encoding="utf-8")
