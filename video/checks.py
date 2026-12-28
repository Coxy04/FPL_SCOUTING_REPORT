"""Gate between the script and the public: nothing is rendered or uploaded unless this returns []."""
import re

from video.facts import known_players

SECTIONS = {
    "launch": ["hook", "made", "how", "testing", "team", "captain", "differential", "journey", "outro"],
    "weekly": ["hook", "scorecard", "lesson", "adjustments", "captain", "transfers", "differential", "outro"],
}
LAUNCH_ONLY = {"build_steps", "numbers", "signals", "experiments"}
NEEDS = {"result": "last_week", "last_week_chart": "last_week", "running_total_chart": "running_total", "transfer": "transfers",
         "captain_record": "captain_record"}
WORDS_MIN, WORDS_MAX = 930, 1300      # 6-8 minutes at about 155-160 words a minute
BEAT_MAX = 42                         # one picture for more than about 16 seconds is dead air
SHORT_MIN, SHORT_MAX = 55, 85         # about 30 seconds
HOOK_MAX = 48                         # about 15 seconds
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
SPELLED = re.compile(r"\b(twelve|thirteen|fourteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|"
                     r"sixty|seventy|eighty|ninety|hundred|thousand)\b", re.I)


def words(text):
    return len(text.split())


def allowed_numbers(node, out=None):
    out = {"0", "1", "2", "3"} if out is None else out
    if isinstance(node, dict):
        for v in node.values():
            allowed_numbers(v, out)
    elif isinstance(node, list):
        out.add(str(len(node)))
        for v in node:
            allowed_numbers(v, out)
    elif isinstance(node, str):
        out.update(norm(n) for n in NUMBER.findall(node))
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        out.add(norm(str(abs(node))))
        out.add(norm(str(round(abs(node), 1))))
    return out


def norm(number):
    number = number.replace(",", "")
    return number.rstrip("0").rstrip(".") if "." in number else number


def spoken(script):
    for s in script["sections"]:
        for b in s["beats"]:
            yield s["id"], b
    for b in script["short"]:
        yield "short", b


def check(script, facts, source_urls):
    problems = []
    ids = [s["id"] for s in script["sections"]]
    wanted = SECTIONS[facts["episode"]]
    if ids != wanted:
        problems.append(f"sections must be exactly {wanted}, got {ids}")
    total = sum(words(b["narration"]) for s, b in spoken(script) if s != "short")
    if not WORDS_MIN <= total <= WORDS_MAX:
        problems.append(f"main narration is {total} words; it must be {WORDS_MIN}-{WORDS_MAX}")
    short = sum(words(b["narration"]) for b in script["short"])
    if not SHORT_MIN <= short <= SHORT_MAX:
        problems.append(f"short narration is {short} words; it must be {SHORT_MIN}-{SHORT_MAX}")
    hook = sum(words(b["narration"]) for s, b in spoken(script) if s == "hook")
    if hook > HOOK_MAX:
        problems.append(f"hook is {hook} words; the limit is {HOOK_MAX}")
    if len(script["titles"]) != 3 or any(len(t) > 95 for t in script["titles"]):
        problems.append("need exactly 3 titles of at most 95 characters")

    for where, b in spoken(script):
        if words(b["narration"]) > BEAT_MAX:
            problems.append(f"{where}: beat of {words(b['narration'])} words, split it (max {BEAT_MAX}): '{b['narration'][:60]}'")
        if words(b["on_screen"]) > 8:
            problems.append(f"{where}: on_screen is over 8 words: '{b['on_screen']}'")
    if words(script["thumbnail_text"]) > 3:
        problems.append("thumbnail_text is over 3 words")

    allowed = allowed_numbers(facts)
    texts = [(s, t) for s, b in spoken(script) for t in (b["narration"], b["on_screen"])]
    texts += [("titles", t) for t in script["titles"]] + [("thumbnail", script["thumbnail_text"]), ("description", script["description"])]
    for where, text in texts:
        for n in NUMBER.findall(text):
            if norm(n) not in allowed:
                problems.append(f"{where}: number {n} is not in the facts: '{text[:90]}'")
        for w in SPELLED.findall(text):
            problems.append(f"{where}: write numbers as digits, not '{w}': '{text[:90]}'")

    players = known_players(facts)
    last_week = {p["name"] for p in facts.get("last_week", {}).get("players", [])}
    for where, b in spoken(script):
        if (b["visual"] in LAUNCH_ONLY and facts["episode"] != "launch") or (b["visual"] in NEEDS and NEEDS[b["visual"]] not in facts):
            problems.append(f"{where}: there is no data for the visual '{b['visual']}' in this episode")
        if b["visual"] == "player" and b["player"] not in players:
            problems.append(f"{where}: no next-gameweek data for player visual '{b['player']}'")
        if b["visual"] == "captain_chart" and b["player"] and b["player"] not in {p["name"] for p in facts["captain"]["top_5"]}:
            problems.append(f"{where}: '{b['player']}' is not on the captain chart")
        if b["visual"] == "result" and b["player"] not in last_week:
            problems.append(f"{where}: '{b['player']}' was not in last week's model team")
    for item in script["team_news"]:
        if item["url"] not in source_urls:
            problems.append(f"team news '{item['claim'][:60]}' cites a URL that was not in the search results; drop it")
    return problems
