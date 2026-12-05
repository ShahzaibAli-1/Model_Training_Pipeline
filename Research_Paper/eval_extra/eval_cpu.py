"""Extra evaluation on the laptop CPU (no GPU needed): runs the base-paper replication model
(run 1, CTranslate2 int8) on every test sample S1-S5, and the extended model (run 2) on S1/S2 with the
SAME backend as a decoding-backend consistency check.  Greedy decoding, no timestamps,
mirroring the Hugging Face evaluation used during training (num_beams=1).
Resumable: finished rows are skipped.   usage: python eval_cpu.py <model:base|ext> <sample...>
"""
import csv, sys, time
from pathlib import Path
import pandas as pd
import soundfile as sf
import scipy.signal as ss
from faster_whisper import WhisperModel

ROOT = Path(__file__).resolve().parents[2]
E = Path(__file__).parent
R2 = ROOT / "training/outputs/run2_large-v3-urdu_medicine-in-urdu"
MODELS = {"base": (E / "models/base_ct2_int8", "en"), "ext": (R2 / "ct2-fp16", "ur")}


def samples():
    syn = pd.read_csv(E / "audio/synth/test/metadata.csv")
    fl = pd.read_csv(R2 / "results/predictions_baseline_fleurs_test.csv")
    return {
        "S1": [(ROOT / "dataset/test" / f, t) for f, t in pd.read_csv(ROOT / "dataset/test/metadata.csv")[["file_name", "transcription"]].values],
        "S2": [(ROOT / "dataset/validation" / f, t) for f, t in pd.read_csv(ROOT / "dataset/validation/metadata.csv")[["file_name", "transcription"]].values],
        "S3": [(E / "audio/synth/test" / f, t) for f, t in syn[syn.kind == "name"][["file_name", "transcription"]].values],
        "S4": [(E / "audio/synth/test" / f, t) for f, t in syn[syn.kind == "sentence"][["file_name", "transcription"]].values],
        "S5": [(E / f"audio/fleurs/test/{i:05d}.wav", t) for i, t in enumerate(fl.transcription)],
    }


def main():
    which, wanted = sys.argv[1], sys.argv[2:]
    path, lang = MODELS[which]
    model = WhisperModel(str(path), device="cpu", compute_type="int8", cpu_threads=8)
    S = samples()
    for s in wanted:
        out = E / f"pred_{which}_{s}.csv"
        done = set(pd.read_csv(out).file) if out.exists() else set()
        f = open(out, "a", newline="", encoding="utf-8"); w = csv.writer(f)
        if not done: w.writerow(["file", "transcription", "prediction", "seconds"])
        t_all = time.time()
        for i, (fp, ref) in enumerate(S[s]):
            if str(fp.relative_to(ROOT)) in done: continue
            t = time.time()
            y, sr = sf.read(str(fp), dtype="float32")
            if y.ndim > 1: y = y.mean(1)
            if sr != 16000: y = ss.resample_poly(y, 16000, sr).astype("float32")
            segs, _ = model.transcribe(y, language=lang, task="transcribe", beam_size=1, best_of=1, temperature=0.0,
                                       without_timestamps=True, condition_on_previous_text=False, vad_filter=False)
            hyp = " ".join(x.text.strip() for x in segs).strip()
            w.writerow([str(fp.relative_to(ROOT)), ref, hyp, round(time.time() - t, 2)]); f.flush()
            if i % 25 == 0: print(f"{which} {s} {i+1}/{len(S[s])} {time.time()-t:.1f}s/clip", flush=True)
        f.close(); print(f"DONE {which} {s} in {(time.time()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
