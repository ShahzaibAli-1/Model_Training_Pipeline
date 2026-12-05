"""Step 1 - per-clip acoustic QA.

For every clip in manifest.csv computes:
  peak / clipping ratio, overall loudness, Silero-VAD speech segments,
  speech duration, estimated SNR (speech vs non-speech energy),
  leading/trailing silence and whether speech runs into the end of the file
  (= probably cut off by the 5 s recorder cap).
Writes work/audio_qa.csv
"""
import csv, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
from silero_vad import load_silero_vad, get_speech_timestamps
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "MedVoice_Annotations_2026-11-16_1253" / "MedVoice_Annotations_2026-11-16_1253"
OUT = ROOT / "work"; OUT.mkdir(exist_ok=True)
SR = 16000
torch.set_num_threads(1)

def db(x): return 20 * np.log10(max(x, 1e-10))

def analyse(row, model):
    path = DATA / row["file"]
    r = {"file": row["file"]}
    try:
        y, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception as e:
        r["error"] = f"read_error:{e}"; return r
    y = y.mean(axis=1)
    if sr != SR:
        r["error"] = f"sr={sr}"; return r
    n = len(y)
    r["dur"] = n / SR
    peak = float(np.abs(y).max()) if n else 0.0
    r["peak_db"] = db(peak)
    r["clip_ratio"] = float(np.mean(np.abs(y) >= 0.999)) if n else 0.0
    r["rms_db"] = db(float(np.sqrt(np.mean(y**2)))) if n else -200
    r["dc"] = float(y.mean()) if n else 0.0
    ts = get_speech_timestamps(torch.from_numpy(y), model, sampling_rate=SR,
                               threshold=0.4, min_speech_duration_ms=120,
                               min_silence_duration_ms=150, speech_pad_ms=0)
    mask = np.zeros(n, bool)
    for t in ts: mask[t["start"]:t["end"]] = True
    sp = y[mask]; ns = y[~mask]
    r["n_segments"] = len(ts)
    r["speech_dur"] = mask.sum() / SR
    r["speech_start"] = ts[0]["start"] / SR if ts else None
    r["speech_end"] = ts[-1]["end"] / SR if ts else None
    r["speech_rms_db"] = db(float(np.sqrt(np.mean(sp**2)))) if sp.size else -200
    # noise floor: 20th percentile of 20 ms frame RMS among non-speech frames (or all if none)
    src = ns if ns.size >= 1600 else y
    fr = src[: len(src) // 320 * 320].reshape(-1, 320)
    frms = np.sqrt((fr**2).mean(1)) if len(fr) else np.array([1e-10])
    r["noise_db"] = db(float(np.median(frms)))
    r["snr_db"] = r["speech_rms_db"] - r["noise_db"] if sp.size else 0.0
    r["truncated"] = int(bool(ts) and (n - ts[-1]["end"]) / SR < 0.05 and r["dur"] >= 4.9)
    return r

def main():
    rows = list(csv.DictReader(open(DATA / "manifest.csv", encoding="utf-8-sig")))
    models = {}
    import threading
    def work(row):
        tid = threading.get_ident()
        if tid not in models: models[tid] = load_silero_vad(onnx=True)
        return analyse(row, models[tid])
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(work, rows))
    keys = ["file","dur","peak_db","clip_ratio","rms_db","dc","n_segments","speech_dur",
            "speech_start","speech_end","speech_rms_db","noise_db","snr_db","truncated","error"]
    with open(OUT / "audio_qa.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys); w.writeheader()
        for r in res: w.writerow({k: r.get(k) for k in keys})
    print("done", len(res))

if __name__ == "__main__":
    main()
