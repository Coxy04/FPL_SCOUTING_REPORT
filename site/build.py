"""Builds the public website: the model's picks for people to follow, the data to make their own, and how the picks turned out.

Usage: python site/build.py [output folder]      (default site/dist, which is git-ignored)
Writes the page shell plus data.json and matches.json (site/stats.py), which app.js turns into the screens.
To look at it locally: python -m http.server -d site/dist
Reads the dashboard through video/facts.py, so the site, the videos and the scoreboard always agree, and nothing
about anyone's personal team is ever read into it. The output is plain files that any web host can serve.
Fill in site/config.json once there is a domain; links and search-engine files appear when their value is set.
"""
import json
import re
import shutil
import sys
from html import escape as e
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import stats  # noqa: E402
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
        return (f'<li{" class=cap" if p["captain"] else ""}><a href="#player-{p["id"]}" data-id="{p["id"]}"><span class="shirt">{SHIRT}{badge}</span><strong>{e(p["name"])}</strong>'
                f'<small>{fixture(p)}</small><span class="pts">{p1(p["predicted"])}<span class="sr"> points predicted{label}</span></span></a></li>')
    starters = [p for p in squad if p["starter"]]
    lines = "".join(f'<ul>{"".join(card(p) for p in starters if p["position"] == pos)}</ul>' for pos in ROWS)
    bench = ", ".join(f'{e(p["name"])} {p1(p["predicted"])}' for p in squad if not p["starter"])
    return f'<figure class="pitch"><div class="turf">{lines}</div><figcaption>On the bench: {bench}</figcaption></figure>'


def squad_table(squad):
    def rows(players):
        return "".join(f'<tr><th scope="row" class="name"><div><span><a href="#player-{p["id"]}">{e(p["name"])}</a>{" (C)" if p["captain"] else ""}<small>{p["position"]}, {fixture(p)}</small></span></div></th>'
                       f'<td>£{p1(p["price"])}m</td><td>{p1(p["predicted"])}</td></tr>' for pos in ROWS for p in players if p["position"] == pos)
    head = '<tr class="part"><th scope="rowgroup" class="name">{}</th><td></td><td></td></tr>'
    return (f'<table class="grid tight squad"><thead><tr><th class="name">Player</th><th>Price</th><th>Forecast</th></tr></thead><tbody>{head.format("Start")}{rows([p for p in squad if p["starter"]])}'
            f'{head.format("Bench")}{rows([p for p in squad if not p["starter"]])}<tr class="part"><th scope="row" class="name">Squad cost</th><td>£{p1(sum(p["price"] for p in squad))}m</td><td></td></tr></tbody></table>')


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
                f'<p><b>{n(t["game_average"])}</b>average manager</p></div><p>{played}. The algorithm has beaten the average manager in '
                f'{t["weeks_model_beat_average"]} of {t["weeks_counted"]}.</p>')
    else:
        head = f'<p class="big">The count starts at zero in gameweek {f["series_starts_at_gameweek"]}. We only add a score once Fantasy Premier League has finished checking the points.</p>'
    return head + bars(rows, top)


def tested_weeks(d, start):
    averages = {h["event"]: h["average"] for h in d["MY_TEAM"]["my_history"]}
    return [w for w in vf.tracked_weeks(d["TEAM_HISTORY"], averages) if w["gw"] < start]


def proof(f, d, start):
    """The record on the front page: this series once it has scores, the test weeks until then, and always said which."""
    t = f.get("running_total")
    label = "since we started counting" if t else "in testing"
    if not t:
        weeks = tested_weeks(d, start)
        if not weeks:
            return ""
        t = vf.totals(weeks)
    return (f'<div><dt>Picks beat the average manager</dt><dd>{t["weeks_model_beat_average"]} of {t["weeks_counted"]} weeks<small>{label}</small></dd></div>'
            f'<div><dt>Picks v average manager</dt><dd>{n(t["model_actual"])} – {n(t["game_average"])}<small>points, {label}</small></dd></div>')


def testing(d, start):
    weeks = tested_weeks(d, start)
    if not weeks:
        return ""
    t = vf.totals(weeks)
    gap = t["actual_minus_predicted"]
    return (f'<aside><h2>Before the count started</h2><p>We tested on {t["weeks_counted"]} gameweeks while still changing the algorithm. It scored '
            f'{n(t["model_actual"])} against {n(t["game_average"])} for the average manager, and beat them in {t["weeks_model_beat_average"]} of those weeks. '
            f'It also predicted {n(t["model_predicted"])}, so it was {n(abs(gap))} points too {"optimistic" if gap < 0 else "cautious"}. '
            f'Closing that gap is what this season is for.</p></aside>')


def last_week(f):
    w = f.get("last_week")
    if not w:
        return ""
    rows = "".join(f'<tr><th scope="row" class="name">{e(p["name"])}{" (C)" if p["captain"] else ""}</th><td>{n(p["predicted"])}</td><td>{n(p["actual"])}</td>'
                   f'<td class="{"up" if p["difference"] >= 0 else "down"}">{signed(p["difference"])}</td></tr>' for p in w["players"])
    return (f'<section id="last-week" class="card"><h2>Gameweek {f["last_gameweek"]}, player by player</h2><p class="big">Predicted {n(w["model_predicted"])}, '
            f'scored {n(w["model_actual"])}. The best surprise was {e(w["biggest_hit"]["name"])}; the biggest miss was {e(w["biggest_miss"]["name"])}. '
            f'The captain’s points are shown before doubling.</p><table class="grid tight"><thead><tr><th class="name">Player</th><th>Predicted</th><th>Actual</th><th>Gap</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></section>')


def journey(f):
    text = re.sub(r"<!--.*?-->", "", vf.ADJUSTMENTS.read_text(encoding="utf-8"), flags=re.S)
    found = re.findall(r"^## GW(\d+)\b[^\n]*\n(.*?)(?=^## |\Z)", text, flags=re.S | re.M)
    if not found:
        return '<p>No changes since the count began. When we change the algorithm, the change, the reason and the test behind it go here.</p>'
    return "<ol class=log>" + "".join(
        f'<li><h3>Gameweek {gw}</h3>{"".join(f"<p>{e(line.strip())}</p>" for line in body.splitlines() if line.strip())}</li>'
        for gw, body in sorted(found, key=lambda x: -int(x[0]))) + "</ol>"


def render(dashboard, config, start=vf.SERIES_START):
    f = vf.build(dashboard, start=start)
    built = vf.how_we_built_it(dashboard["META"])
    team, gw = f["model_team"], f["gameweek"]
    # The pitch shows the predictions locked in when the team was picked: a later refresh moves the forecasts, not the record.
    entry = next(t for t in dashboard["TEAM_HISTORY"] if t["event"] == gw)
    locked = {(p["web_name"], p["position"]): p for p in entry["squad"]}
    for p in team["squad"]:
        p["id"], p["predicted"] = (locked[p["name"], p["position"]][k] for k in ("id", "predicted_points"))
        p["price"] = locked[p["name"], p["position"]]["now_cost"] / 10
    description = f"Fantasy Premier League picks from a machine-learning algorithm: captain, best players in every position and a full team each gameweek, plus the stats to make your own choices."
    url = config["url"].rstrip("/")
    values = {
        "NAME": e(config["name"]), "DESCRIPTION": e(description), "GW": gw, "TOTAL": n(team["predicted_total"]), "PROOF": proof(f, dashboard, start),
        "DEADLINE": f["deadline"], "DEADLINE_ISO": f["deadline_iso"],
        "PITCH": pitch(team["squad"]), "SQUAD": squad_table(team["squad"]), "SCOREBOARD": scoreboard(f), "TESTING": testing(dashboard, start), "LAST_WEEK": last_week(f),
        "JOURNEY": journey(f), "NEXT_SEASON": e(config["next_season"]),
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


def read_matches(path=vf.DASHBOARD):
    html, marker = Path(path).read_text(encoding="utf-8"), "const MATCHES = "
    return json.JSONDecoder().raw_decode(html[html.index(marker) + len(marker):])[0]


def main(out, raw=None):
    dashboard = {**vf.read_dashboard(), "MATCHES": read_matches()}
    page, url = render(dashboard, json.loads((HERE / "config.json").read_text(encoding="utf-8")))
    data, matches = stats.build(raw or stats.fetch(), dashboard)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.json").write_text(stats.dumps(data), encoding="utf-8")
    (out / "matches.json").write_text(stats.dumps(matches), encoding="utf-8")
    for name in ("app.js", "style.css"):
        shutil.copy(HERE / name, out / name)
    (out / "index.html").write_text(page, encoding="utf-8")
    shutil.copytree(HERE / "fonts", out / "fonts", dirs_exist_ok=True)
    if url:
        (out / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {url}/sitemap.xml\n")
        (out / "sitemap.xml").write_text(f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>{e(url)}/</loc></url></urlset>\n')
    print(f"Built {out / 'index.html'} ({len(page) // 1024} KB)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "dist")
