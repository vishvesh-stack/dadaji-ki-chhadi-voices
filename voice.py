"""Voice the story lines in lines/<story>.json with Chatterbox Multilingual (MIT licence, free,
no account) and save each one as voiced/<story>/<key>.ogg.

lines/<story>.json is a list of {"say": speaker, "text": line, "mood": mood}. Each speaker's sound
comes from voices/<speaker>.wav (made with an AI Hindi voice, so no real person's voice is copied).
A line is voiced once; lines that already have a clip are skipped. Every clip carries Resemble's
inaudible PerTh watermark.

    python voice.py STORY [--shard I/N]
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RATE = 44100
EXAG = {"calm": 0.5, "warm": 0.6, "worried": 0.65, "question": 0.6, "sad": 0.55, "whisper": 0.4,
        "happy": 0.8, "excited": 0.95, "scold": 0.9}


def key(speaker, text, mood):
    return hashlib.sha1(f"{speaker}|{mood or ''}|{text}".encode()).hexdigest()[:14]


def rate_ok(text, seconds):
    """Chatterbox sometimes cuts a line short or rambles; speech runs about 8-16 letters a second."""
    if len(text) <= 12:
        return seconds <= 3.2
    return 6.5 <= len(text) / max(seconds, 0.1) <= 17.5


_model = None


def speak(text, speaker, mood):
    import numpy as np
    global _model
    if _model is None:
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        torch.set_num_threads(max(1, torch.get_num_threads()))
        _model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
    ref = ROOT / "voices" / f"{speaker}.wav"
    if not ref.exists():
        ref = ROOT / "voices" / "narrator.wav"
    ex = EXAG.get(mood or "calm", 0.5)
    wav = _model.generate(text, language_id="hi", audio_prompt_path=str(ref), exaggeration=ex,
                          cfg_weight=0.35 if ex > 0.7 else 0.5, temperature=0.8)
    pcm = wav.squeeze().cpu().numpy().astype(np.float32)
    out = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(_model.sr), "-ac", "1", "-i", "-",
                          "-af", f"aresample={RATE}", "-f", "f32le", "-"],
                         input=pcm.tobytes(), capture_output=True, check=True).stdout
    out = np.frombuffer(out, np.float32)
    loud = np.flatnonzero(np.abs(out) > 0.01)
    return out[max(0, loud[0] - 1300): loud[-1] + 2600] if loud.size else out


def save_ogg(pcm, path):
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", "-",
                    "-c:a", "libopus", "-b:a", "48k", str(path)], input=np.asarray(pcm, np.float32).tobytes(),
                   check=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("story", nargs="?")
    ap.add_argument("--list-missing", action="store_true", help="print a JSON list of stories with lines to voice")
    ap.add_argument("--shard", default="0/1", help="I/N: voice only every N-th missing line, starting at I")
    ap.add_argument("--tries", type=int, default=4)
    args = ap.parse_args(argv)
    if args.list_missing:
        todo = []
        for f in sorted((ROOT / "lines").glob("*.json")):
            lines = json.loads(f.read_text(encoding="utf-8"))
            if any(not (ROOT / "voiced" / f.stem / f"{key(x['say'], x['text'], x.get('mood'))}.ogg").exists()
                   for x in lines):
                todo.append(f.stem)
        print(json.dumps(todo))
        return 0
    i, n = map(int, args.shard.split("/"))
    lines = json.loads((ROOT / "lines" / f"{args.story}.json").read_text(encoding="utf-8"))
    out = ROOT / "voiced" / args.story
    todo, seen = [], set()
    for x in lines:
        k = key(x["say"], x["text"], x.get("mood"))
        if k not in seen and not (out / f"{k}.ogg").exists():
            todo.append((k, x))
        seen.add(k)
    todo = todo[i::n]
    for j, (k, x) in enumerate(todo, 1):
        best = None
        for t in range(args.tries):
            pcm = speak(x["text"], x["say"], x.get("mood"))
            secs = len(pcm) / RATE
            score = abs(len(x["text"]) / max(secs, 0.1) - 12)
            if best is None or score < best[0]:
                best = (score, pcm)
            if rate_ok(x["text"], secs):
                break
            print(f"[voice] take {t + 1} sounded off ({secs:.1f}s for {len(x['text'])} letters); again")
        save_ogg(best[1], out / f"{k}.ogg")
        print(f"[voice] {args.story} shard {i}/{n}: {j}/{len(todo)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
