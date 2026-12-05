"""Step 2 - verify every label against the audio with Whisper large-v3-turbo (CPU, int8).

To make CPU inference affordable, clips are VAD-trimmed, loudness-normalised and
PACKED ~10 per 30 s window (1 s of near-silence between clips). Per window we:
  1. free-decode with timestamps (beam 5) and word-align the hypothesis
     -> each hypothesis word is assigned to the clip whose span contains it;
  2. force-align the concatenated LABEL text ("Label1. Label2. ...")
     -> per-label mean token log-prob, min token prob, and where in time the
        label's tokens landed (fraction inside its own clip's span).
Results are appended to work/asr_raw.jsonl (resumable).
"""
import csv, json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, ctranslate2, torch
from faster_whisper import WhisperModel
from faster_whisper.tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "MedVoice_Annotations_2026-11-16_1253" / "MedVoice_Annotations_2026-11-16_1253"
WORK = ROOT / "work"
import os
PASS2 = os.environ.get("PASS2") == "1"
OUT = WORK / ("asr_pass2.jsonl" if PASS2 else "asr_raw.jsonl")
SR = 16000
WIN = 30 * SR
GAP = int((2.0 if PASS2 else 1.0) * SR)
MAXN = 5 if PASS2 else 99
LEAD = int(0.5 * SR)
PAD = int(0.25 * SR)
rng = np.random.default_rng(0)


def prep(row, qa):
    y, _ = sf.read(DATA / row["file"], dtype="float32", always_2d=True)
    y = y.mean(1); y = y - y.mean()
    s, e = qa.get("speech_start"), qa.get("speech_end")
    if s not in ("", None):
        a = max(0, int(float(s) * SR) - PAD); b = min(len(y), int(float(e) * SR) + PAD)
        y = y[a:b]
    y = y[: 6 * SR]
    rms = np.sqrt(np.mean(y**2)) + 1e-9
    y = y * (10 ** (-20 / 20) / rms)
    pk = np.abs(y).max()
    if pk > 0.95: y = y * 0.95 / pk
    return y


def main():
    rows = list(csv.DictReader(open(DATA / "manifest.csv", encoding="utf-8-sig")))
    qa = {r["file"]: r for r in csv.DictReader(open(WORK / "audio_qa.csv", encoding="utf-8"))}
    rows.sort(key=lambda r: (r["doctor"].lower(), r["file"]))
    done = set()
    if OUT.exists():
        for line in open(OUT, encoding="utf-8"):
            done.add(json.loads(line)["file"])
    todo = [r for r in rows if r["file"] not in done]
    if PASS2:
        sc = {r["file"]: r for r in csv.DictReader(open(WORK / "scored.csv", encoding="utf-8"))}
        todo = [r for r in todo if sc[r["file"]]["verdict"] != "verified"]
        import random; random.Random(5).shuffle(todo)   # new neighbours vs pass 1
    print(f"{len(done)} done, {len(todo)} to do", flush=True)

    # pack into windows
    windows, cur, pos = [], [], LEAD
    for r in todo:
        y = prep(r, qa[r["file"]])
        if (pos + len(y) > WIN - LEAD or len(cur) >= MAXN) and cur:
            windows.append(cur); cur, pos = [], LEAD
        cur.append((r, y, pos)); pos += len(y) + GAP
    if cur: windows.append(cur)
    print(f"{len(windows)} windows", flush=True)

    fw = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=8)
    tok = Tokenizer(fw.hf_tokenizer, True, task="transcribe", language="en")
    tps = fw.tokens_per_second  # 50 frames / s after encoder
    out = open(OUT, "a", encoding="utf-8")
    t0 = time.time()
    for wi, win in enumerate(windows):
        audio = (rng.standard_normal(WIN) * 10 ** (-70 / 20)).astype(np.float32)
        spans = []
        for r, y, p in win:
            audio[p:p + len(y)] += y
            spans.append((p / SR, (p + len(y)) / SR))
        feats = fw.feature_extractor(audio)[:, :3000]
        enc = fw.model.encode(ctranslate2.StorageView.from_array(np.ascontiguousarray(feats[None])), to_cpu=True)

        # ---- 1. free decode
        g = fw.model.generate(enc, [list(tok.sot_sequence)], beam_size=5, max_length=448,
                              return_scores=True, suppress_blank=True)[0]
        hyp_tokens = [t for t in g.sequences_ids[0] if t < tok.eot]
        words = fw.find_alignment(tok, [hyp_tokens], enc, 1500)[0] if hyp_tokens else []
        per_clip_words = [[] for _ in win]
        for w in words:
            mid = (w["start"] + w["end"]) / 2
            d = [0 if a - 0.3 <= mid <= b + 0.3 else min(abs(mid - a), abs(mid - b)) for a, b in spans]
            k = int(np.argmin(d))
            if d[k] <= 0.6: per_clip_words[k].append(w)

        # ---- 2. forced label alignment
        lab_tokens, ranges = [], []
        for r, _, _ in win:
            body = tok.encode(" " + r["brand_name"].strip())
            ranges.append((len(lab_tokens), len(lab_tokens) + len(body)))
            lab_tokens += body + tok.encode(".")
        al = fw.model.align(enc, tok.sot_sequence, [lab_tokens], 1500)[0]
        probs = np.array(al.text_token_probs)
        ti = np.array([a[0] for a in al.alignments]); fi = np.array([a[1] for a in al.alignments])

        gen_tokens, granges = [], []
        for r, _, _ in win:
            body = tok.encode(" " + (r["generic_name"].strip() or r["brand_name"].strip()))
            granges.append((len(gen_tokens), len(gen_tokens) + len(body)))
            gen_tokens += body + tok.encode(".")
        gal = fw.model.align(enc, tok.sot_sequence, [gen_tokens], 1500)[0]
        gprobs = np.array(gal.text_token_probs)
        for k, (r, y, p) in enumerate(win):
            ga, gb = granges[k]
            generic_lp = float(np.log(gprobs[ga:gb] + 1e-9).mean())
            a, b = ranges[k]
            lp = np.log(probs[a:b] + 1e-9)
            sel = (ti >= a) & (ti < b)
            times = fi[sel] / tps
            s0, s1 = spans[k]
            inside = float(np.mean((times >= s0 - 0.3) & (times <= s1 + 0.3))) if times.size else 0.0
            cw = per_clip_words[k]
            rec = dict(file=r["file"], brand=r["brand_name"], doctor=r["doctor"],
                       hyp=" ".join(w["word"].strip() for w in cw).strip(),
                       hyp_prob=float(np.mean([w["probability"] for w in cw])) if cw else None,
                       label_lp=float(lp.mean()), label_minp=float(np.exp(lp.min())),
                       label_first_p=float(np.exp(lp[0])), label_ntok=int(b - a),
                       label_inside=inside, generic_lp=generic_lp, generic=r['generic_name'], window=wi, win_hyp=tok.decode(hyp_tokens))
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        el = time.time() - t0
        print(f"window {wi+1}/{len(windows)}  {el/60:.1f} min elapsed, eta {el/(wi+1)*(len(windows)-wi-1)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
