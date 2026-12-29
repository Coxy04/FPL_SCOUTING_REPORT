"""Builds the public website: the model's team against what actually happened.

Usage: python site/build.py [output folder]      (default site/dist, which is git-ignored)
Reads the dashboard through video/facts.py, so the site, the videos and the scoreboard always agree, and nothing
about anyone's personal team is ever read into it. The output is plain files that any web host can serve.
Fill in site/config.json once there is a domain; links and search-engine files appear when their value is set.
"""
import json
import re
import shutil
import sys
from datetime import datetime
from html import escape as e
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from video import facts as vf  # noqa: E402

ROWS = ["GK", "DEF", "MID", "FWD"]
SHIRT = ('<svg viewBox="0 0 48 42" aria-hidden="true"><path class="s1" d="M15 2 2 9l5 11 6-3v23h22V17l6 3 5-11L33 2c-2 4-5 6-9 6s-7-2-9-6Z"/>'
         '<path class="s2" d="M24 8c4 0 7-2 9-6l13 7-5 11-6-3v23H24Z"/><path class="s3" d="M15 2c2 4 5 6 9 6s7-2 9-6l-3-1c-1 3-3 4-6 4s-5-1-6-4Z"/></svg>')


def n(x, dp=1):
    return "–" if x is None else f"{x:.0f}" if float(x).is_integer() else f"{x:.{dp}f}"


def p1(x):
    return f"{x or 0:.1f}"


def signed(x):
    return ("+" if x > 0 else "−" if x < 0 else "") + n(abs(x))


def upper(s):
    return e(s[0].upper() + s[1:])


def fixture(p):
    return f'{e(p["opponent"])} {"(H)" if p["venue"] == "home" else "(A)"}' if p.get("opponent") else "No match"


def pitch(squad):
    def card(p):
        badge = '<b class="arm" title="Captain">C</b>' if p["captain"] else ""
        label = ", captain, points doubled" if p["captain"] else ""
        return (f'<li{" class=cap" if p["captain"] else ""}><span class="shirt">{SHIRT}{badge}</span><strong>{e(p["name"])}</strong>'
                f'<small>{fixture(p)}</small><span class="pts">{p1(p["predicted"])}<span class="sr"> points predicted{label}</span></span></li>')
    starters = [p for p in squad if p["starter"]]
    lines = "".join(f'<ul>{"".join(card(p) for p in starters if p["position"] == pos)}</ul>' for pos in ROWS)
    bench = ", ".join(f'{e(p["name"])} {p1(p["predicted"])}' for p in squad if not p["starter"])
    return f'<figure class="pitch"><div class="turf">{lines}</div><figcaption>On the bench: {bench}</figcaption></figure>'


def bars(rows, top):
    kinds = [("model", "Predicted"), ("actual", "Actual"), ("average", "Average manager")]
    out = []
    for r in rows:
        lines = "".join(
            f'<div class="bar"><span>{label}</span><div class="track"><i class="{kind}" style="width:{100 * r[kind] / top:.1f}%"></i></div><b>{n(r[kind])}</b></div>'
            if r.get(kind) is not None else
            f'<div class="bar wait"><span>{label}</span><div class="track"></div><b>?</b></div>' for kind, label in kinds)
        out.append(f'<li><h3>Gameweek {r["gw"]}</h3>{lines}</li>')
    return f'<ol class="weeks">{"".join(out)}</ol>'


def scoreboard(f):
    weeks = f.get("running_total", {}).get("weeks", [])
    rows = [{"gw": f["gameweek"], "model": f["model_team"]["predicted_total"]}] + [
        {"gw": w["gw"], "model": w["predicted"], "actual": w["actual"], "average": w["average"]} for w in reversed(weeks)]
    top = 1.05 * max(v for r in rows for k, v in r.items() if k != "gw" and v is not None)
    if weeks:
        t = f["running_total"]
        played = f'{t["weeks_counted"]} gameweek{"" if t["weeks_counted"] == 1 else "s"} counted'
        head = (f'<div class="sums"><p><b>{n(t["model_predicted"])}</b>predicted</p><p><b>{n(t["model_actual"])}</b>actually scored</p>'
                f'<p><b>{n(t["game_average"])}</b>average manager</p></div><p>{played}. The model has beaten the average manager in '
                f'{t["weeks_model_beat_average"]} of {t["weeks_counted"]}.</p>')
    else:
        head = f'<p class="big">The count starts at zero in gameweek {f["series_starts_at_gameweek"]}. We only add a score once Fantasy Premier League has finished checking the points.</p>'
    return head + bars(rows, top)


def testing(d, start):
    averages = {h["event"]: h["average"] for h in d["MY_TEAM"]["my_history"]}
    weeks = [w for w in vf.tracked_weeks(d["TEAM_HISTORY"], averages) if w["gw"] < start]
    if not weeks:
        return ""
    t = vf.totals(weeks)
    gap = t["actual_minus_predicted"]
    return (f'<aside><h3>Before the count started</h3><p>We tested on {t["weeks_counted"]} gameweeks while still changing the model. It scored '
            f'{n(t["model_actual"])} against {n(t["game_average"])} for the average manager, and beat them in {t["weeks_model_beat_average"]} of those weeks. '
            f'It also predicted {n(t["model_predicted"])}, so it was {n(abs(gap))} points too {"optimistic" if gap < 0 else "cautious"}. '
            f'Closing that gap is what this season is for.</p></aside>')


def last_week(f):
    w = f.get("last_week")
    if not w:
        return ""
    rows = "".join(f'<tr><th scope="row">{e(p["name"])}{" (C)" if p["captain"] else ""}</th><td>{n(p["predicted"])}</td><td>{n(p["actual"])}</td>'
                   f'<td class="{"up" if p["difference"] >= 0 else "down"}">{signed(p["difference"])}</td></tr>' for p in w["players"])
    return (f'<section id="last-week"><div><h2>Gameweek {f["last_gameweek"]}, player by player</h2><p class="big">Predicted {n(w["model_predicted"])}, '
            f'scored {n(w["model_actual"])}. The best surprise was {e(w["biggest_hit"]["name"])}; the biggest miss was {e(w["biggest_miss"]["name"])}. '
            f'The captain’s points are shown before doubling.</p></div><table><thead><tr><th>Player</th><th>Predicted</th><th>Actual</th><th>Gap</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></section>')


def forecast(f):
    top = f["captain"]["top_5"]
    scale = max(p["range_high"] for p in top) * 1.03
    at = lambda x: f"{100 * max(x, 0) / scale:.1f}%"
    rows = "".join(
        f'<li><div><strong>{e(p["name"])}</strong><small>{e(p["team"])}, {fixture(p)}</small></div>'
        f'<div class="range"><i style="left:{at(p["range_low"])};right:{100 - float(at(p["range_high"])[:-1]):.1f}%"></i><u style="left:{at(p["predicted"])}"></u></div>'
        f'<b>{p1(p["predicted"])}</b><small class="odds">{p["chance_of_8_plus_pct"]}% chance of 8 or more</small></li>' for p in top)
    d = f["differential"]
    pick = (f'<aside><h3>One fewer people own: {e(d["name"])}</h3><p>{e(d["team"])}, {fixture(d)}. Predicted {n(d["predicted"])} points and owned by '
            f'{n(d["owned_pct"])}% of managers{", and in the model’s team" if d["in_model_team"] else ""}.</p></aside>') if d else ""
    return rows, pick


def journey(f):
    text = re.sub(r"<!--.*?-->", "", vf.ADJUSTMENTS.read_text(encoding="utf-8"), flags=re.S)
    found = re.findall(r"^## GW(\d+)\b[^\n]*\n(.*?)(?=^## |\Z)", text, flags=re.S | re.M)
    if not found:
        return '<p>No changes since the count began. When we change the model, the change, the reason and the test behind it go here.</p>'
    return "<ol class=log>" + "".join(
        f'<li><h3>Gameweek {gw}</h3>{"".join(f"<p>{e(line.strip())}</p>" for line in body.splitlines() if line.strip())}</li>'
        for gw, body in sorted(found, key=lambda x: -int(x[0]))) + "</ol>"


def render(dashboard, config, start=vf.SERIES_START):
    f = vf.build(dashboard, start=start)
    built = vf.how_we_built_it(dashboard["META"])
    team, gw = f["model_team"], f["gameweek"]
    # The pitch shows the predictions locked in when the team was picked: a later refresh moves the forecasts, not the record.
    entry = next(t for t in dashboard["TEAM_HISTORY"] if t["event"] == gw)
    locked = {(p["web_name"], p["position"]): p["predicted_points"] for p in entry["squad"]}
    for p in team["squad"]:
        p["predicted"] = locked[p["name"], p["position"]]
    captain = next(p for p in team["squad"] if p["captain"])
    picked = datetime.fromisoformat(entry["picked_at"]).astimezone(vf.LONDON).strftime("%-d %B at %H:%M")
    rows, pick = forecast(f)
    description = f"A machine-learning model picks a Fantasy Premier League team every gameweek. We publish its prediction before the deadline, then the real score. Gameweek {gw}: {n(team['predicted_total'])} points predicted."
    url = config["url"].rstrip("/")
    values = {
        "NAME": e(config["name"]), "DESCRIPTION": e(description), "GW": gw, "TOTAL": n(team["predicted_total"]),
        "HEADLINE": f'The model says {n(team["predicted_total"])} points this week',
        "CAPTAIN": e(captain["name"]), "CAPTAIN_POINTS": n(2 * captain["predicted"]), "DEADLINE": f["deadline"], "DEADLINE_ISO": f["deadline_iso"], "PICKED": picked,
        "PITCH": pitch(team["squad"]), "SCOREBOARD": scoreboard(f), "TESTING": testing(dashboard, start), "LAST_WEEK": last_week(f),
        "FORECAST": rows, "DIFFERENTIAL": pick, "JOURNEY": journey(f), "NEXT_SEASON": e(config["next_season"]),
        "STEPS": "".join(f'<li><h3>{e(s["name"])}</h3><p>{e(s["what"])}.</p></li>' for s in built["steps"]),
        "ROWS": f'{built["past_performances_learned_from"]:,}', "PLAYERS": built["players_forecast"], "SIGNALS": built["signals_per_player"],
        "KEPT": "".join(f'<li><strong>{e(x["idea"])}</strong> {upper(x["detail"])}.</li>' for x in built["experiments"] if x["kept"]),
        "DROPPED": "".join(f'<li><strong>{e(x["idea"])}</strong> {upper(x["detail"])}.</li>' for x in built["experiments"] if not x["kept"]),
        "HEAD": f'<link rel="canonical" href="{e(url)}/"><meta property="og:url" content="{e(url)}/">' if url else "",
        "YOUTUBE": f'<a class="watch" href="{e(config["youtube_url"])}">Watch on YouTube</a>' if config["youtube_url"] else "",
        "CONTACT": f'<p>Contact: <a href="mailto:{e(config["contact_email"])}">{e(config["contact_email"])}</a></p>' if config["contact_email"] else "",
    }
    page = re.sub(r"\{\{(\w+)\}\}", lambda m: str(values[m[1]]), (HERE / "template.html").read_text(encoding="utf-8"))
    return page, url


def main(out):
    page, url = render(vf.read_dashboard(), json.loads((HERE / "config.json").read_text(encoding="utf-8")))
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page, encoding="utf-8")
    shutil.copytree(HERE / "fonts", out / "fonts", dirs_exist_ok=True)
    if url:
        (out / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {url}/sitemap.xml\n")
        (out / "sitemap.xml").write_text(f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>{e(url)}/</loc></url></urlset>\n')
    print(f"Built {out / 'index.html'} ({len(page) // 1024} KB)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "dist")
