"""Narration audio with word timings. ElevenLabs with your cloned voice, or a robotic local voice for drafts only."""
import base64
import os
import subprocess

import requests


def seconds(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         check=True, capture_output=True, text=True).stdout
    return float(out)


def has_real_voice():
    return bool(os.environ.get("ELEVENLABS_API_KEY") and os.environ.get("ELEVENLABS_VOICE_ID"))


def words_from_characters(chars, starts, ends):
    """Group per-character timings into [word, start, end]."""
    out, word, begin = [], "", None
    for c, s, e in zip(chars, starts, ends):
        if c.isspace():
            if word:
                out.append([word, begin, last])
            word, begin = "", None
        else:
            begin = s if begin is None else begin
            word, last = word + c, e
    if word:
        out.append([word, begin, last])
    return out


def estimated_words(text, length):
    """Timings shared out by word length, for the draft voice."""
    tokens = text.split()
    weights = [len(t) + 2 + (4 if t[-1] in ".,!?:;" else 0) for t in tokens]
    out, at = [], 0.0
    for t, w in zip(tokens, weights):
        step = length * w / sum(weights)
        out.append([t, at, at + step])
        at += step
    return out


def speak(text, path, before="", after=""):
    """Write a 48kHz mono wav with a short gap at the end. Returns (seconds, [[word, start, end], ...])."""
    raw, timings = path.with_suffix(".raw"), None
    if has_real_voice():
        r = requests.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{os.environ['ELEVENLABS_VOICE_ID']}/with-timestamps",
            params={"output_format": "mp3_44100_128"}, headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"]},
            json={"text": text, "model_id": "eleven_multilingual_v2", "previous_text": before, "next_text": after}, timeout=180)
        if not r.ok:
            raise RuntimeError(f"ElevenLabs {r.status_code}: {r.text[:300]}")
        body = r.json()
        raw.write_bytes(base64.b64decode(body["audio_base64"]))
        a = body.get("alignment")
        if a:
            timings = words_from_characters(a["characters"], a["character_start_times_seconds"], a["character_end_times_seconds"])
    else:
        subprocess.run(["espeak-ng", "-v", "en-gb", "-s", "165", "-w", str(raw), "--stdin"], input=text, text=True, check=True)
    timings = timings or estimated_words(text, seconds(raw))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-af", "loudnorm=I=-16:TP=-1.5:LRA=11,apad=pad_dur=0.25",
                    "-ar", "48000", "-ac", "1", str(path)], check=True)
    raw.unlink()
    return seconds(path), timings
