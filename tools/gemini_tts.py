#!/usr/bin/env python3
"""Turn a two-host podcast script into an MP3 with Gemini's speech model.

Usage: python3 -I tools/gemini_tts.py SCRIPT OUT_MP3 OUT_JSON
Needs GEMINI_API_KEY in the environment (a GitHub Actions secret), and ffmpeg.
Optional: GEMINI_TTS_MODELS (comma list, tried in order), VOICE_MAYA, VOICE_SAM.

Script format (same as make_episode.py, plus optional styles):
  # comment
  @chapter Title
  MAYA: line of dialogue
  SAM (amused, a bit faster): line of dialogue
Inline vocal tags such as <laugh> or <short pause> are kept for models that
support them and removed for older ones.
"""
import base64, json, math, os, re, struct, subprocess, sys, tempfile, time, urllib.error, urllib.request

URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
SR = 24000
MODELS = [m.strip() for m in os.environ.get(
    "GEMINI_TTS_MODELS", "gemini-3.8-flash-tts,gemini-3.1-flash-tts-preview").split(",") if m.strip()]
TAGS_OK = ("gemini-3.8",)          # models documented to understand <laugh>-style tags
VOICES = {"MAYA": os.environ.get("VOICE_MAYA", "Aoede"), "SAM": os.environ.get("VOICE_SAM", "Puck")}
MAX_CHARS = 4200                   # text per request; whole chapters are packed together to save requests
# The free tier allows only 10 speech requests per day, so an episode is sent in about 3 requests, not one per chapter.
LINE = re.compile(r"^(MAYA|SAM)\s*(?:\(([^)]*)\))?\s*:\s*(.+)$")
TAG = re.compile(r"<[a-z ]{2,24}>")


def parse(path):
    chapters, cur = [], None
    for raw in open(path, encoding="utf-8"):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("@chapter"):
            cur = {"title": s[len("@chapter"):].strip() or "Untitled", "turns": []}
            chapters.append(cur)
            continue
        m = LINE.match(s)
        if not m:
            sys.exit(f"Unreadable script line: {s[:80]}")
        if cur is None:
            cur = {"title": "Intro", "turns": []}
            chapters.append(cur)
        cur["turns"].append({"speaker": m.group(1), "style": (m.group(2) or "").strip(), "text": m.group(3).strip()})
    return [c for c in chapters if c["turns"]]


def pack(chapters):
    """Pack turns into requests of up to MAX_CHARS, keeping chapters whole where they fit.
    Each request is a list of (chapter_index, turn); a chapter longer than MAX_CHARS is split."""
    out, buf, n = [], [], 0
    for ci, ch in enumerate(chapters):
        size = sum(len(t["text"]) for t in ch["turns"])
        if buf and n + size > MAX_CHARS:
            out.append(buf); buf, n = [], 0
        for t in ch["turns"]:
            if buf and n + len(t["text"]) > MAX_CHARS:
                out.append(buf); buf, n = [], 0
            buf.append((ci, t)); n += len(t["text"])
    if buf:
        out.append(buf)
    return out


def wav_to_pcm(b):
    if b[:4] != b"RIFF":
        return b
    i = 12
    while i + 8 <= len(b):
        cid, size = b[i:i + 4], struct.unpack("<I", b[i + 4:i + 8])[0]
        if cid == b"data":
            return b[i + 8:i + 8 + size]
        i += 8 + size + (size & 1)
    raise ValueError("WAV without a data chunk")


def find_audio(resp):
    found = None
    for step in resp.get("steps", []):
        if step.get("type") != "model_output":
            continue
        for c in step.get("content", []):
            if c.get("type") == "audio" and c.get("data"):
                found = c["data"]
    if found is None and resp.get("output_audio", {}).get("data"):
        found = resp["output_audio"]["data"]
    if found is None:
        raise ValueError("No audio in response: " + json.dumps(resp)[:300])
    return wav_to_pcm(base64.b64decode(found))


def request(model, turns, key, plain=False):
    tags = model.startswith(TAGS_OK)
    content = []
    for t in turns:
        text = t["text"] if tags else re.sub(r"\s{2,}", " ", TAG.sub(" ", t["text"])).strip()
        ann = {"type": "speech_metadata", "speaker": t["speaker"]}
        if t["style"]:
            ann["style"] = t["style"]
        content.append({"type": "text", "text": text, "annotations": [ann]})
    body = {
        "model": model,
        "input": [{"type": "user_input", "content": content}],
        "response_format": ({"type": "audio"} if plain else
                            {"type": "audio", "mime_type": "audio/l16", "sample_rate": SR}),
        "generation_config": {"speech_config": {"speakers": [
            {"speaker": s, "voice": v} for s, v in VOICES.items()]}},
    }
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"x-goog-api-key": key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return find_audio(json.load(r))


def synth(turns, key, state):
    """Try the working model first, then the others; retry rate limits and server errors."""
    order = [state["model"]] if state.get("model") else []
    order += [m for m in MODELS if m not in order]
    last = None
    for model in order:
        if model in state.setdefault("dead", set()):
            continue
        plain = model in state.setdefault("plain", set())
        for attempt in range(6):
            try:
                pcm = request(model, turns, key, plain)
                state["model"] = model
                return pcm
            except urllib.error.HTTPError as e:
                msg = e.read().decode("utf-8", "replace")[:400]
                last = f"{model}: HTTP {e.code} {msg}"
                if e.code == 429 and "per day" in msg.lower():
                    state["dead"].add(model)   # daily quota used up: retrying only wastes requests
                    break
                if e.code == 400 and "mime" in msg.lower() and not plain:
                    plain = True               # this model wants its default audio format
                    state["plain"].add(model)
                    continue
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(min(90, 15 * (attempt + 1)))
                    continue
                if e.code in (401, 403) and "model" not in msg.lower():
                    sys.exit("Gemini refused the key (HTTP %d). Check the GEMINI_API_KEY secret." % e.code)
                break                      # 400/404 for this model: try the next model
            except (urllib.error.URLError, TimeoutError, ValueError) as e:
                last = f"{model}: {e}"
                time.sleep(15 * (attempt + 1))
        print("Giving up on", model, "->", last, file=sys.stderr)
    sys.exit("No Gemini speech model worked. Last error: " + str(last))


def say(turns, key, state):
    """synth(), but if the audio is far shorter than the text needs (a cut-off reply), split and redo."""
    audio = synth(turns, key, state)
    chars = sum(len(t["text"]) for t in turns)
    if len(turns) > 1 and len(audio) / 2 / SR < 0.035 * chars:
        print(f"audio looks cut off ({len(audio) / 2 / SR:.0f}s for {chars} chars); splitting", flush=True)
        mid = len(turns) // 2
        return say(turns[:mid], key, state) + silence(0.3) + say(turns[mid:], key, state)
    return audio


def silence(sec):
    return b"\x00\x00" * int(SR * sec)


def chime():
    out = bytearray()
    for f, dur in ((659.25, 0.18), (987.77, 0.42)):
        n = int(SR * dur)
        for i in range(n):
            t = i / SR
            env = min(1.0, i / (0.01 * SR)) * math.exp(-4.5 * t / dur)
            v = 0.18 * env * (math.sin(2 * math.pi * f * t) + 0.3 * math.sin(4 * math.pi * f * t))
            out += struct.pack("<h", int(max(-1, min(1, v)) * 32767))
    return bytes(out)


def main():
    script, out_mp3, out_json = sys.argv[1:4]
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        sys.exit("GEMINI_API_KEY is not set. Add it as a repository secret named GEMINI_API_KEY.")
    chapters = parse(script)
    if not chapters:
        sys.exit("The script has no dialogue.")
    state, pcm, marks = {}, bytearray(chime() + silence(0.4)), []
    parts = pack(chapters)
    print(f"{len(chapters)} chapters in {len(parts)} requests", flush=True)
    for k, part in enumerate(parts):
        if k:
            pcm += silence(0.6)
        start = len(pcm)
        audio = say([t for _, t in part], key, state)
        # Chapter starts inside a request are placed by the share of text before them.
        total = sum(len(t["text"]) for _, t in part) or 1
        seen, done = 0, {m["title"] for m in marks}
        for ci, t in part:
            title = chapters[ci]["title"]
            if title not in done and len(marks) == ci:
                off = (len(audio) // 2) * seen / total
                marks.append({"title": title, "start": round((start // 2 + off) / SR, 1)})
                done.add(title)
            seen += len(t["text"])
        pcm += audio
        print(f"request {k + 1}/{len(parts)}: {len(pcm) / 2 / SR:.0f}s so far", flush=True)
        time.sleep(4)
    pcm += silence(0.5) + chime()
    with tempfile.NamedTemporaryFile(suffix=".pcm", delete=False) as f:
        f.write(pcm)
        raw = f.name
    os.makedirs(os.path.dirname(os.path.abspath(out_mp3)), exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", raw,
                    "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "44100", "-ac", "1", "-b:a", "64k", out_mp3],
                   check=True)
    os.unlink(raw)
    info = {"duration_sec": round(len(pcm) / 2 / SR, 1), "chapters": marks, "engine": "gemini",
            "model": state.get("model"), "voices": VOICES, "mp3_bytes": os.path.getsize(out_mp3)}
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    json.dump(info, open(out_json, "w"), indent=2)
    print(json.dumps({k: info[k] for k in ("duration_sec", "model", "mp3_bytes")}))


if __name__ == "__main__":
    main()
