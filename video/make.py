"""Facts -> script -> voice -> animation -> YouTube.

    python -m video.make                          draft: writes and renders to video/out/, uploads nothing
    python -m video.make --script FILE [--facts FILE]   render a saved script (no Claude key needed)
    python -m video.make --publish                the real thing; refuses if anything is missing
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

from video import checks, experiments, facts as vf, gate, voice

HERE = Path(__file__).resolve().parent
OUT, STUDIO = HERE / "out", HERE / "studio"
FPS = 30
NEEDED = ["ANTHROPIC_API_KEY", "YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN"]


def narrate(beats, name):
    """Voice every beat and return the props Remotion needs."""
    folder = STUDIO / "public" / "audio" / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    out = []
    for i, b in enumerate(beats):
        length, words = voice.speak(b["narration"], folder / f"{i:02d}.wav")
        out.append({**{k: b[k] for k in ("visual", "player", "on_screen")}, "audio": f"audio/{name}/{i:02d}.wav",
                    "frames": round(length * FPS), "words": words})
    return out


def remotion(kind, composition, target, props, *extra):
    path = OUT / f"{composition}.props.json"
    path.write_text(json.dumps(props, ensure_ascii=False), encoding="utf-8")
    chrome = os.environ.get("REMOTION_CHROME")    # only needed where Remotion cannot download its own
    subprocess.run(["npx", "remotion", kind, "src/index.ts", composition, str(target), f"--props={path}", "--log=error",
                    *([f"--browser-executable={chrome}"] if chrome else []), *extra], cwd=STUDIO, check=True)


def tags(facts, script):
    """Few and specific. Accent-free names are the one thing YouTube says tags help with: misspellings."""
    gw = facts["gameweek"]
    said = " ".join(b["narration"] for _, b in checks.spoken(script))
    surname = lambda n: re.sub(r"^([A-Z]\.)+\s?", "", n)    # the data says "N.Jackson"; people search "Jackson"
    everyone = [p["name"] for p in facts.get("last_week", {}).get("players", [])] + list(vf.known_players(facts))
    names = [n for n in dict.fromkeys(map(surname, everyone)) if re.search(rf"\b{re.escape(n)}\b", said)][:9]
    plain = lambda s: unicodedata.normalize("NFKD", s.replace("ß", "ss").replace("ø", "o")).encode("ascii", "ignore").decode()
    wanted = [f"fpl gw{gw}", f"fpl gameweek {gw}", "fpl", "fantasy premier league", "fpl captain", "fpl tips", "fpl model",
              *(f"{plain(n)} fpl" for n in names), "model vs reality"]
    out = []
    for t in dict.fromkeys(wanted):
        if sum(len(x) + 3 for x in out) + len(t) < 450:
            out.append(t)
    return out


def describe(facts, script, chapters):
    stamp = lambda s: f"{int(s) // 60}:{int(s) % 60:02d}"
    news = "".join(f"\n- {n['claim']} {n['url']}" for n in script["team_news"])
    return (f"{script['description']}\n\nDeadline: {facts['deadline']}\n\n"
            + "\n".join(f"{stamp(s)} {t}" for s, t in chapters)
            + (f"\n\nTeam news sources:{news}" if news else "")
            + "\n\nEvery prediction is published before the deadline: https://coxy04.github.io/FPL_SCOUTING_REPORT/"
              "\nNarrated by an AI voice. Not affiliated with the Premier League."
            + f"\n\n#FPL #GW{facts['gameweek']} #FantasyPremierLeague")


CHAPTERS = {"hook": "Model vs reality", "made": "What we made", "how": "How it works", "testing": "How testing went", "team": "Its first team",
            "captain": "Captain", "differential": "Differential", "journey": "How this series works", "outro": "Before the deadline",
            "scorecard": "Predicted vs actual", "lesson": "What we learned", "adjustments": "What we changed", "transfers": "What the model changed"}
FIRST_CHAPTER = {"launch": "We built an FPL model", "weekly": "Last week"}


def save_documents(facts, script):
    """The written pack: script, titles, thumbnail idea, chart data and the Short."""
    rows = [["chart", "label", "predicted", "actual", "average"]]
    rows += [["last gameweek", p["name"], p["predicted"], p["actual"], ""] for p in facts.get("last_week", {}).get("players", [])]
    rows += [["season", f"GW{w['gw']}", w["predicted"], w["actual"], w["average"]] for w in facts.get("running_total", {}).get("weeks", [])]
    rows += [["next team" + (" (captain)" if p["captain"] else ""), p["name"], p["predicted"], "", ""] for p in facts["model_team"]["squad"] if p["starter"]]
    rows += [["captain options", p["name"], p["predicted"], "", ""] for p in facts["captain"]["top_5"]]
    with open(OUT / "chart_data.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    md = [f"# Gameweek {facts['gameweek']}", "", f"Deadline: {facts['deadline']}", "", "## Titles", ""]
    md += [f"{i}. {t}" for i, t in enumerate(script["titles"], 1)]
    md += ["", "## Thumbnail", "", f"{script['thumbnail_idea']} Words: {script['thumbnail_text']}", ""]
    for s in script["sections"]:
        md += [f"## {CHAPTERS[s['id']]}", ""] + [f"{b['narration']}  \n_[{b['visual']}{': ' + b['player'] if b['player'] else ''}]_\n" for b in s["beats"]]
    md += ["## Short", ""] + [b["narration"] + "\n" for b in script["short"]] + ["## Chart data", "", "| " + " | ".join(rows[0]) + " |", "|" + "---|" * 5]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows[1:]]
    (OUT / "script.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def preflight(facts, key):
    problems = [f"{n} is not set" for n in NEEDED if not os.environ.get(n)]
    if not voice.has_real_voice():
        problems.append("the voice (requirements-voice.txt) is not installed")
    if datetime.fromisoformat(facts["deadline_iso"].replace("Z", "+00:00")) < datetime.now(timezone.utc) + timedelta(hours=1):
        problems.append(f"the dashboard data is for GW{facts['gameweek']}, whose deadline has passed or is under an hour away")
    if facts["episode"] == "weekly" and facts["last_gameweek"] != facts["gameweek"] - 1:
        problems.append(f"last scored gameweek is GW{facts['last_gameweek']}, expected GW{facts['gameweek'] - 1}")
    if gate.ledger().get(key, {}).get("video_id"):
        problems.append(f"{key} is already published")
    if problems:
        raise SystemExit("Not publishing:\n- " + "\n- ".join(problems))


def save_ledger(ledger):
    gate.LEDGER.write_text(json.dumps(ledger, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    experiments.render_log(ledger)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--script", type=Path)
    ap.add_argument("--facts", type=Path)
    ap.add_argument("--only", choices=["main", "short", "thumbs"], help="render just one part (drafts)")
    args = ap.parse_args()
    if args.publish and (args.only or args.facts):
        ap.error("--publish always makes everything from the live dashboard")
    OUT.mkdir(exist_ok=True)

    facts = json.loads(args.facts.read_text(encoding="utf-8")) if args.facts else vf.build()
    season = datetime.fromisoformat(facts["deadline_iso"].replace("Z", "+00:00"))
    first = season.year if season.month >= 7 else season.year - 1
    key = f"{first}-{(first + 1) % 100:02d}-gw{facts['gameweek']:02d}"
    ledger = gate.ledger()
    # The launch is a one-off, so it is not part of any test.
    trial = experiments.assign({k: v for k, v in ledger.items() if k != key}) if facts["episode"] == "weekly" else None
    if args.publish:
        preflight(facts, key)

    if args.script:
        script = json.loads(args.script.read_text(encoding="utf-8"))
        # A saved script carries sources a person already looked at; everything else is still checked.
        problems = checks.check(script, facts, {n["url"] for n in script["team_news"]})
        if problems:
            raise SystemExit("Script rejected:\n- " + "\n- ".join(problems))
    else:
        from video import writer
        recent = [v["opening"] for _, v in sorted(ledger.items())[-4:] if v.get("opening")]
        script, notes = writer.write(facts, recent, trial["instruction"] if trial and trial["part"] in ("hook", "title", "edit") else None)
        (OUT / "team_news.md").write_text(notes, encoding="utf-8")
    (OUT / "script.json").write_text(json.dumps(script, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False), encoding="utf-8")
    save_documents(facts, script)
    if not voice.has_real_voice():
        print("DRAFT: the voice (requirements-voice.txt) is not installed, so this draft is silent with captions. It can never be published.")

    # The thumbnail shows whichever result the hook is about; before there is one, the prediction against a question mark.
    hook = script["sections"][0]["beats"]
    if facts["episode"] == "launch":
        thumb = {"predicted": round(facts["model_team"]["predicted_total"]), "actual": "?", "name": "Its first team"}
    else:
        week = facts["last_week"]
        star = next((p for b in hook for p in week["players"] if b["visual"] == "result" and p["name"] == b["player"]), week["biggest_hit"])
        thumb = {k: star[k] for k in ("predicted", "actual", "name")}
    base = {"facts": facts, "cards": vf.known_players(facts), "beats": [], "thumb": {**thumb, "text": script["thumbnail_text"]}}
    if args.only in (None, "thumbs"):
        remotion("still", "ThumbNumbers", OUT / "thumbnail_a.png", {**base, "words": False})
        remotion("still", "ThumbWords", OUT / "thumbnail_b.png", {**base, "words": True})
    chapters = []
    if args.only in (None, "main"):
        flat = [(s["id"], b) for s in script["sections"] for b in s["beats"]]
        beats, at, seen = narrate([b for _, b in flat], "main"), 0, set()
        for (sid, _), b in zip(flat, beats):
            if sid not in seen:
                chapters.append((at / FPS, FIRST_CHAPTER[facts["episode"]] if sid == "hook" else CHAPTERS[sid]))
                seen.add(sid)
            at += b["frames"]
        print(f"Main video: {at / FPS / 60:.1f} minutes, {len(beats)} beats")
        remotion("render", "Main", OUT / "main.mp4", {**base, "beats": beats}, "--concurrency=100%", "--codec=h264", "--crf=20", "--jpeg-quality=90")
    if args.only in (None, "short"):
        beats = narrate(script["short"], "short")
        print(f"Short: {sum(b['frames'] for b in beats) / FPS:.0f} seconds")
        remotion("render", "Short", OUT / "short.mp4", {**base, "beats": beats}, "--concurrency=100%", "--codec=h264", "--crf=20", "--jpeg-quality=90")
    (OUT / "description.txt").write_text(describe(facts, script, chapters) + "\n\nTags: " + ", ".join(tags(facts, script)) + "\n", encoding="utf-8")
    if not args.publish:
        print(f"Draft ready in {OUT}. Nothing uploaded.")
        return

    from video import upload
    yt = upload.service()
    try:    # results of earlier videos; never worth stopping a new one for
        experiments.collect(ledger, upload.service("youtubeAnalytics", "v2"))
    except Exception as exc:
        print(f"::warning::Could not read video results: {exc}")
    thumb = OUT / ("thumbnail_a.png" if trial and trial["variant"] == "numbers-only" else "thumbnail_b.png")
    text = describe(facts, script, chapters)
    video_id, privacy = upload.upload(yt, OUT / "main.mp4", script["titles"][0], text, tags(facts, script), thumb)
    ledger[key] = {"video_id": video_id, "privacy": privacy, "title": script["titles"][0], "opening": hook[0]["narration"],
                   "published": datetime.now(timezone.utc).isoformat(), "experiment": trial}
    save_ledger(ledger)    # saved before the Short, so a failure there can never cause a second main upload
    pick = facts["captain"]["pick"]["name"]
    short_text = f"Full video: https://youtu.be/{video_id}\n\nNarrated by an AI voice.\n\n#FPL #GW{facts['gameweek']} #Shorts"
    short_title = "We built a model to play FPL" if facts["episode"] == "launch" else f"{pick} captain? The model's answer"
    short_title += f" | FPL GW{facts['gameweek']}"
    ledger[key]["short_id"], _ = upload.upload(yt, OUT / "short.mp4", short_title, short_text, tags(facts, script))
    save_ledger(ledger)
    print(f"Published https://youtu.be/{video_id} ({privacy})")
    if privacy != (os.environ.get("YT_PRIVACY") or "public"):
        raise SystemExit(f"YouTube set the video to '{privacy}'. The API project has probably not passed Google's audit yet; see video/SETUP.md step 4.")


if __name__ == "__main__":
    main()
