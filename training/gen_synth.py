"""Generate multi-speaker synthetic medicine speech with OmniVoice (GPU server, venv-speech).

Outputs synth/{train,test}/audio/*.wav + metadata.csv (file_name, transcription, kind, voice, name)
  kind = name      : the catalogue name spoken alone          (label = name, English letters)
  kind = sentence  : an Urdu clinical sentence containing it  (label = Urdu text + English-letter name)
Fairness:
  * brand names in the REAL validation/test sets never appear in synthetic data
  * synth/test uses catalogue names AND voices that never appear in synth/train
QC: every clip is transcribed by stock Whisper large-v3; unintelligible TTS output is dropped.
"""
import csv, json, os, random, re, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly

os.environ.setdefault("HF_HUB_OFFLINE", "1")
B = Path.home() / "medvoice_ft"; sys.path.insert(0, str(B))
from medtext import load_catalogue, norm, clean_label
from omnivoice import OmniVoice
from faster_whisper import WhisperModel
from difflib import SequenceMatcher

MF = Path.home() / "medflow-models"
OUT = B / "synth"
N_TRAIN_NAMES = int(os.environ.get("N_TRAIN_NAMES", 5000))
N_TRAIN_SENT = int(os.environ.get("N_TRAIN_SENT", 3500))
N_TEST = int(os.environ.get("N_TEST", 300))
BATCH = 16
rng = random.Random(42)

# ------------------------------------------------------------------ Urdu clinical sentence templates
T1 = [
    "آپ {N} صبح ناشتے کے بعد ایک گولی لیں۔", "مریض پہلے سے {N} استعمال کر رہا ہے۔", "اگر بخار ہو تو {N} لے لیں۔",
    "{N} کا کورس پانچ دن تک جاری رکھیں۔", "میں آپ کو {N} لکھ رہا ہوں، دن میں دو بار لینی ہے۔",
    "رات کو سونے سے پہلے {N} کی ایک خوراک لیں۔", "کیا آپ کو {N} سے کوئی الرجی ہے؟", "{N} کھانے کے بعد لینی ہے، خالی پیٹ نہیں۔",
    "پچھلی بار ڈاکٹر نے {N} دی تھی لیکن فرق نہیں پڑا۔", "{N} بند کر دیں اور تین دن بعد دوبارہ دکھائیں۔",
    "بچے کو {N} کا شربت ایک چمچ دن میں تین بار دیں۔", "مریضہ کو {N} سے پیٹ میں درد کی شکایت ہوئی۔",
    "آج سے {N} شروع کر دیں۔", "{N} کی خوراک بڑھا کر دو گولیاں کر دیں۔", "شوگر کے لیے وہ {N} لے رہے ہیں۔",
    "بلڈ پریشر کے لیے {N} روزانہ صبح لیں۔", "{N} کا انجکشن ابھی لگا دیں۔", "کھانسی کے لیے {N} تجویز کی گئی ہے۔",
    "درد زیادہ ہو تو {N} لے سکتے ہیں۔", "انہوں نے بتایا کہ وہ {N} باقاعدگی سے نہیں لے رہے۔",
    "{N} لینے کے بعد چکر آنے لگے تھے۔", "آپ {N} جاری رکھیں اور پانی زیادہ پئیں۔", "{N} دس دن کے لیے دی گئی ہے۔",
    "ڈاکٹر صاحب نے {N} تبدیل کر دی ہے۔", "{N} فارمیسی سے لے لیں، نسخہ میں لکھ دیا ہے۔",
    "مریض کو {N} سے آرام آیا ہے۔", "حمل کے دوران {N} نہیں لینی چاہیے۔", "الرجی کے لیے {N} ایک گولی رات کو لیں۔",
    "{N} کی آخری خوراک کل رات لی تھی۔", "معدے کی تیزابیت کے لیے {N} ناشتے سے پہلے لیں۔",
    "انفیکشن کے لیے {N} سات دن تک لیں۔", "گھر پر وہ {N} استعمال کر رہی تھیں۔", "اس کے ساتھ {N} بھی شامل کر دیں۔",
    "پیشاب کی جلن کے لیے {N} دی گئی ہے۔", "{N} آدھی گولی صبح اور آدھی شام کو۔", "سر درد کے لیے انہوں نے خود سے {N} لی۔",
    "کیا {N} لینے سے کوئی سائیڈ ایفیکٹ ہوا؟", "{N} کا ٹیوب دن میں دو بار جلد پر لگائیں۔", "آنکھوں کے لیے {N} کے قطرے ڈالیں۔",
    "دمہ کے لیے {N} کا انہیلر استعمال کریں۔", "پچھلے مہینے سے وہ {N} پر ہیں۔", "{N} ختم ہو گئی تھی اس لیے بند کر دی۔",
]
T2 = [
    "{N} اور {M} دونوں ساتھ لیں۔", "{N} بند کر کے {M} شروع کریں۔", "صبح {N} اور رات کو {M} لیں۔",
    "مریض {N} اور {M} استعمال کر رہا ہے۔", "{N} کے ساتھ {M} بھی تین دن تک لیں۔", "پہلے {N} دی تھی، اب {M} لکھ دی ہے۔",
]

DESIGNED = [f"{g}, {a}, {p} pitch" for g in ("male", "female") for a in ("young adult", "middle-aged", "elderly")
            for p in ("low", "moderate", "high")]


def to16k(a):
    return resample_poly(np.asarray(a, np.float32).reshape(-1), 2, 3).astype(np.float32)


def sim(a, b): return SequenceMatcher(None, a, b).ratio()


def main():
    t0 = time.time()
    real = {s: list(csv.DictReader(open(B / f"dataset/{s}/metadata.csv", encoding="utf-8"))) for s in ("train", "validation", "test")}
    held_real = {norm(r["transcription"]) for s in ("validation", "test") for r in real[s]} | \
                {norm(clean_label(r["brand_name"])) for s in ("validation", "test") for r in real[s]}
    cat = [n for n in load_catalogue(B / "annotations.db") if norm(n) not in held_real and len(n) <= 32]
    rng.shuffle(cat)
    test_names, train_names = cat[:N_TEST], cat[N_TEST:]
    print(f"catalogue usable {len(cat)}  test names {len(test_names)}  train pool {len(train_names)}", flush=True)

    # clone references: 2 verified, 1.2-3.5 s clips from each real TRAIN speaker with >= 15 clips
    by_spk = {}
    for r in real["train"]:
        if r["verdict"] == "verified" and 1.2 <= float(r["duration"]) <= 3.5:
            by_spk.setdefault(r["speaker"], []).append(r)
    clone_refs = []
    for spk, rs in sorted(by_spk.items()):
        if len(rs) >= 15:
            for r in rng.sample(rs, 2):
                clone_refs.append((f"clone:{spk}:{r['annotation_id']}", str(B / "dataset/train" / r["file_name"]), r["transcription"]))
    designed = DESIGNED[:]; rng.shuffle(designed)
    test_voices = [("design:" + d, d) for d in designed[:4]] + [(c[0], c) for c in clone_refs[-3:]]
    train_voices = [("design:" + d, d) for d in designed[4:]] + [(c[0], c) for c in clone_refs[:-3]]
    print(f"voices: train {len(train_voices)}  test {len(test_voices)}", flush=True)

    jobs = []  # (split, kind, tts_text, label, name, voice)
    for n in train_names[:N_TRAIN_NAMES]:
        jobs.append(("train", "name", n, n, n, rng.choice(train_voices)))
    for _ in range(N_TRAIN_SENT):
        if rng.random() < 0.15:
            n, m = rng.sample(train_names, 2); t = rng.choice(T2).format(N=n, M=m); nm = f"{n}|{m}"
        else:
            n = rng.choice(train_names); t = rng.choice(T1).format(N=n); nm = n
        jobs.append(("train", "sentence", t, t, nm, rng.choice(train_voices)))
    for n in test_names:
        jobs.append(("test", "name", n, n, n, rng.choice(test_voices)))
        t = rng.choice(T1).format(N=n)
        jobs.append(("test", "sentence", t, t, n, rng.choice(test_voices)))

    tts = OmniVoice.from_pretrained(str(next((MF / "hf/hub/models--k2-fsa--OmniVoice/snapshots").iterdir())),
                                    device_map="cuda:0", dtype=torch.float16)
    prompts = {c[0]: tts.create_voice_clone_prompt(ref_audio=c[1], ref_text=c[2]) for c in clone_refs}
    groups = {}
    for j in jobs: groups.setdefault((j[5][0], j[1]), []).append(j)
    audio = []
    done = 0
    for (vid, kind), js in groups.items():
        v = js[0][5][1]
        for i in range(0, len(js), BATCH):
            chunk = js[i:i + BATCH]
            kw = dict(text=[c[2] for c in chunk], num_step=32)
            if kind == "sentence": kw["language"] = ["ur"] * len(chunk)
            if vid.startswith("design:"): kw["instruct"] = [v] * len(chunk)
            else: kw["voice_clone_prompt"] = [prompts[vid]] * len(chunk)
            torch.manual_seed(done)
            try:
                outs = tts.generate(**kw)
            except Exception as ex:
                print("batch failed", vid, kind, str(ex)[:200], flush=True); continue
            for c, a in zip(chunk, outs): audio.append((c, to16k(a)))
            done += len(chunk)
        print(f"[tts] {done}/{len(jobs)}  {(time.time()-t0)/60:.1f} min", flush=True)
    del tts; torch.cuda.empty_cache()

    # ---- QC round-trip with stock Whisper large-v3
    stt = WhisperModel(str(next((MF / "hf/hub/models--Systran--faster-whisper-large-v3/snapshots").iterdir())),
                       device="cuda", compute_type="float16")
    rows = {"train": [], "test": []}; dropped = 0
    for k, (c, y) in enumerate(audio):
        split, kind, text, label, name, voice = c
        dur = len(y) / 16000
        if dur < 0.3 or dur > 25 or not np.isfinite(y).all() or np.abs(y).max() < 1e-3:
            dropped += 1; continue
        y = y * (0.1 / (np.sqrt(np.mean(y**2)) + 1e-9)); y = np.clip(y, -0.97, 0.97)  # -20 dBFS like the real data
        segs, _ = stt.transcribe(y, language="en" if kind == "name" else "ur", beam_size=1,
                                 condition_on_previous_text=False, vad_filter=False)
        hyp = " ".join(s.text.strip() for s in segs)
        if kind == "name":
            score = sim(norm(hyp), norm(label)); ok = score >= 0.5
        else:   # carrier words must be intact (name itself may be written in Urdu script by stock Whisper)
            carrier = re.sub(r"[A-Za-z0-9.\-%/' ]+", " ", label)
            score = sim(re.sub(r"\s+", "", carrier), re.sub(r"[\sA-Za-z0-9.\-%/'۔]+", "", hyp))
            ok = score >= 0.6 and 0.5 < len(hyp) / max(1, len(label)) < 2.0
        if not ok: dropped += 1; continue
        fn = f"audio/{kind}/{split}_{k:05d}.wav"
        (OUT / split / fn).parent.mkdir(parents=True, exist_ok=True)
        sf.write(OUT / split / fn, y, 16000, subtype="PCM_16")
        rows[split].append(dict(file_name=fn, transcription=label, kind=kind, voice=voice[0], name=name,
                                qc_hyp=hyp, qc_score=round(score, 3), duration=round(dur, 2)))
        if k % 1000 == 0: print(f"[qc] {k}/{len(audio)} kept {sum(map(len, rows.values()))} dropped {dropped}", flush=True)
    for s, rs in rows.items():
        with open(OUT / s / "metadata.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, rs[0].keys()); w.writeheader(); w.writerows(rs)
    rep = {s: {"clips": len(rs), "hours": round(sum(r["duration"] for r in rs) / 3600, 3),
               "by_kind": {k: sum(r["kind"] == k for r in rs) for k in ("name", "sentence")}} for s, rs in rows.items()}
    rep.update(dropped=dropped, minutes=round((time.time() - t0) / 60, 1), train_voices=[v[0] for v in train_voices],
               test_voices=[v[0] for v in test_voices])
    json.dump(rep, open(OUT / "report.json", "w"), indent=2, ensure_ascii=False)
    print("SYNTH_DONE", json.dumps({k: rep[k] for k in ("train", "test", "dropped", "minutes")}), flush=True)


if __name__ == "__main__":
    main()
