"""Free narration with word timings: Kokoro (Apache 2.0, runs on a normal processor), or silence for drafts without it.

Say a name properly by adding it to pronunciations.json. The symbols are Kokoro's British ones: A = "ay", I = "eye",
O/Q = "oh", W = "ow", Y = "oy", and ˈ goes before the stressed part.
"""
import importlib.util
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

VOICE = "bm_george"    # other British voices: bm_fable, bm_lewis, bm_daniel, bf_emma, bf_isabella, bf_alice, bf_lily
MODEL = "hexgrad/Kokoro-82M"
REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"    # pinned, so a later change on Hugging Face cannot reach us unseen
RATE = 24000
DRAFT_WORDS_PER_SECOND = 2.65
NAMES = json.loads((Path(__file__).resolve().parent / "pronunciations.json").read_text(encoding="utf-8"))


def seconds(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         check=True, capture_output=True, text=True).stdout
    return float(out)


def has_real_voice():
    return importlib.util.find_spec("kokoro") is not None


@lru_cache(1)
def engine():
    from huggingface_hub import hf_hub_download
    from kokoro import KModel, KPipeline
    get = lambda name: hf_hub_download(MODEL, name, revision=REVISION)
    model = KModel(repo_id=MODEL, config=get("config.json"), model=get("kokoro-v1_0.pth")).eval()
    return KPipeline(lang_code="b", repo_id=MODEL, model=model), get(f"voices/{VOICE}.pt")


def mark_names(text):
    """Groß -> [Groß](/.../), the form Kokoro reads a pronunciation from."""
    pattern = "|".join(re.escape(n) for n in sorted(NAMES, key=len, reverse=True))
    return re.sub(rf"(?<!\w)({pattern})(?!\w)", lambda m: f"[{m[1]}](/{NAMES[m[1]]}/)", text)


def group_words(tokens, text):
    """Join [text, trailing space, start, end] pieces ("5.8", "%", ",") into written words. None if they do not line up."""
    out, fresh = [], True
    for piece, space, start, end in tokens:
        if fresh:
            out.append(["", None, None])
        out[-1][0] += piece
        if start is not None:
            out[-1][1] = start if out[-1][1] is None else out[-1][1]
        if end is not None:
            out[-1][2] = end
        fresh = bool(space)
    if [w[0] for w in out] != text.split() or any(None in w for w in out):
        return None
    return out


def estimated_words(text, length):
    """Timings shared out by word length, for silent drafts."""
    tokens = text.split()
    weights = [len(t) + 2 + (4 if t[-1] in ".,!?:;" else 0) for t in tokens]
    out, at = [], 0.0
    for t, w in zip(tokens, weights):
        step = length * w / sum(weights)
        out.append([t, at, at + step])
        at += step
    return out


def speak(text, path):
    """Write a 48kHz mono wav with a short gap at the end. Returns (seconds, [[word, start, end], ...])."""
    if not has_real_voice():
        length = len(text.split()) / DRAFT_WORDS_PER_SECOND
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", str(length + 0.25), str(path)], check=True)
        return seconds(path), estimated_words(text, length)
    import numpy as np
    import soundfile
    pipeline, voice = engine()
    audio, tokens, at = [], [], 0.0
    for part in pipeline(mark_names(text), voice=voice):
        for t in part.tokens:
            tokens.append((t.text, t.whitespace, *(None if s is None else s + at for s in (t.start_ts, t.end_ts))))
        audio.append(part.audio.numpy())
        at += len(audio[-1]) / RATE
        if tokens:    # a new part always starts a new word
            tokens[-1] = (tokens[-1][0], " ", *tokens[-1][2:])
    audio, words = np.concatenate(audio), group_words(tokens, text)
    if words:    # trim the dead air Kokoro leaves at both ends
        start = max(0.0, words[0][1] - 0.08)
        audio = audio[int(start * RATE):int((words[-1][2] + 0.25) * RATE)]
        words = [[w, s - start, e - start] for w, s, e in words]
    raw = path.with_suffix(".raw.wav")
    soundfile.write(raw, audio, RATE)
    words = words or estimated_words(text, len(audio) / RATE)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-af", "loudnorm=I=-16:TP=-1.5:LRA=11,apad=pad_dur=0.2",
                    "-ar", "48000", "-ac", "1", str(path)], check=True)
    raw.unlink()
    return seconds(path), words
