"""QLoRA fine-tuning of whisper-large-v3-urdu for medicine names in Urdu clinical speech.

Training mix (all with the Urdu language token, medicine names in English letters):
  real  : cleaned doctor recordings (dataset/train)
  synth : OmniVoice multi-speaker names + Urdu clinical sentences (synth/train)
  fleurs: Google FLEURS ur_pk human Urdu speech (replay, keeps general Urdu working)
Checkpoint selection: CER on the REAL doctor validation set (every 250 steps, auto-resume).
Final evaluation, base vs fine-tuned (base = LoRA at init, which is exactly zero):
  real_test, real_val, synth_test_name, synth_test_sentence (unseen names+voices), fleurs_test (general Urdu)
  medicine sets also scored after catalogue snapping (medtext.Snapper).
"""
import argparse, glob, io, json, os, random, re, sys, time
from dataclasses import dataclass
from pathlib import Path

import numpy as np, pandas as pd, soundfile as sf, scipy.signal as ss, torch
from datasets import Dataset, concatenate_datasets
from transformers import (WhisperProcessor, WhisperForConditionalGeneration, BitsAndBytesConfig,
                          Seq2SeqTrainingArguments, Seq2SeqTrainer, TrainerCallback)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

sys.path.insert(0, str(Path(__file__).resolve().parent))
from medtext import norm, text_norm, Snapper, load_catalogue

p = argparse.ArgumentParser()
p.add_argument("--model", default=str(Path.home() / "FYP-project/FYP_Repo/backend/.cache/whisper/whisper-large-v3-urdu"))
p.add_argument("--out", default="runs/whisper-large-v3-urdu-medicine-qlora")
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--lr", type=float, default=2.5e-4)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--accum", type=int, default=2)
p.add_argument("--rank", type=int, default=32)
p.add_argument("--fleurs_train", type=int, default=1500)
p.add_argument("--fleurs_test", type=int, default=300)
p.add_argument("--eval_steps", type=int, default=250)
p.add_argument("--max_steps", type=int, default=-1)
p.add_argument("--smoke", action="store_true", help="whole pipeline on tiny subsets")
args = p.parse_args()
if args.smoke:
    args.out, args.fleurs_train, args.fleurs_test, args.max_steps, args.eval_steps = "runs/smoke", 16, 8, 6, 3
B = Path.home() / "medvoice_ft"
OUT = Path(args.out); (OUT / "results").mkdir(parents=True, exist_ok=True)
random.seed(0); np.random.seed(0); torch.manual_seed(0)
json.dump(vars(args), open(OUT / "results/config.json", "w"), indent=2)

# ------------------------------------------------------------------ data
def from_meta(root, extra=None):
    df = pd.read_csv(Path(root) / "metadata.csv")
    d = {"audio": [str(Path(root) / f) for f in df.file_name], "transcription": df.transcription.astype(str).tolist()}
    return df, d


def fleurs(split, n):
    from huggingface_hub import hf_hub_download
    f = hf_hub_download("google/fleurs", f"ur_pk/{split}/0000.parquet", repo_type="dataset", revision="refs/convert/parquet")
    df = pd.read_parquet(f).sample(frac=1, random_state=0).head(n)
    adir = B / "fleurs" / split; adir.mkdir(parents=True, exist_ok=True)
    paths, texts = [], []
    for i, r in enumerate(df.itertuples()):
        a = r.audio; y, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
        if y.ndim > 1: y = y.mean(1)
        if sr != 16000: y = ss.resample_poly(y, 16000, sr).astype(np.float32)
        fp = adir / f"{i:05d}.wav"
        if not fp.exists(): sf.write(fp, y, 16000)
        paths.append(str(fp)); texts.append(str(r.raw_transcription).strip())
    return pd.DataFrame({"transcription": texts, "kind": "fleurs"}), {"audio": paths, "transcription": texts}


meta, raw = {}, {}
meta["real_train"], raw["real_train"] = from_meta(B / "dataset/train")
meta["real_val"], raw["real_val"] = from_meta(B / "dataset/validation")
meta["real_test"], raw["real_test"] = from_meta(B / "dataset/test")
st_df, st_raw = from_meta(B / "synth/train")
meta["synth_train"], raw["synth_train"] = st_df, st_raw
te_df, te_raw = from_meta(B / "synth/test")
for kind in ("name", "sentence"):
    m = te_df.kind == kind
    meta[f"synth_test_{kind}"] = te_df[m].reset_index(drop=True)
    raw[f"synth_test_{kind}"] = {k: [v for v, keep in zip(te_raw[k], m) if keep] for k in te_raw}
meta["fleurs_train"], raw["fleurs_train"] = fleurs("train", args.fleurs_train)
meta["fleurs_test"], raw["fleurs_test"] = fleurs("test", args.fleurs_test)
if args.smoke:
    for k in raw:
        raw[k] = {c: v[:8] for c, v in raw[k].items()}; meta[k] = meta[k].head(8)
for k in raw: print(f"{k:22s} {len(raw[k]['audio']):6d}", flush=True)

proc = WhisperProcessor.from_pretrained(args.model, language="ur", task="transcribe")


def load_audio(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    if sr != 16000: y = ss.resample_poly(y, 16000, sr).astype(np.float32)
    return y[: 30 * 16000]


def augment(y):
    if random.random() < 0.5: y = y * 10 ** (random.uniform(-10, 6) / 20)
    if random.random() < 0.3:
        r = random.uniform(0.9, 1.1); y = ss.resample(y, max(1, int(len(y) / r)))
    if random.random() < 0.3:
        rms = np.sqrt(np.mean(y**2)) + 1e-9
        y = y + np.random.randn(len(y)) * rms / 10 ** (random.uniform(10, 30) / 20)
    if random.random() < 0.15: y = ss.resample_poly(ss.resample_poly(y, 1, 2), 2, 1)
    return np.clip(y, -1, 1).astype(np.float32)[: 30 * 16000]


def featurize(y, text):
    return {"input_features": proc.feature_extractor(y, sampling_rate=16000).input_features[0],
            "labels": proc.tokenizer(text).input_ids[:440]}


def train_tf(b):
    out = {"input_features": [], "labels": []}
    for a, t in zip(b["audio"], b["transcription"]):
        r = featurize(augment(load_audio(a)), t)
        out["input_features"].append(r["input_features"]); out["labels"].append(r["labels"])
    return out


train_ds = concatenate_datasets([Dataset.from_dict(raw[k]) for k in ("real_train", "synth_train", "fleurs_train")]).shuffle(seed=0)
train_ds.set_transform(train_tf)
print("train examples:", len(train_ds), flush=True)
EVAL_SETS = ["real_test", "real_val", "synth_test_name", "synth_test_sentence", "fleurs_test"]
eval_ds = {k: Dataset.from_dict(raw[k]).map(lambda b: featurize(load_audio(b["audio"]), b["transcription"]),
                                             remove_columns=["audio", "transcription"]) for k in EVAL_SETS}


@dataclass
class Collator:
    def __call__(self, feats):
        x = proc.feature_extractor.pad([{"input_features": f["input_features"]} for f in feats], return_tensors="pt")
        l = proc.tokenizer.pad([{"input_ids": f["labels"]} for f in feats], return_tensors="pt")
        labels = l["input_ids"].masked_fill(l.attention_mask.ne(1), -100)
        if (labels[:, 0] == proc.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")).all():
            labels = labels[:, 1:]
        x["labels"] = labels
        return x


# ------------------------------------------------------------------ model
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16)
model = WhisperForConditionalGeneration.from_pretrained(args.model, quantization_config=bnb, device_map={"": 0}, dtype=torch.bfloat16)
model.config.use_cache = False
model.generation_config.language = "ur"; model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                        gradient_checkpointing_kwargs={"use_reentrant": False})
model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none",
                                         target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]))
model.print_trainable_parameters()

# ------------------------------------------------------------------ metrics
import evaluate
wer_m, cer_m = evaluate.load("wer"), evaluate.load("cer")
LAST = {}


def metrics(pred):
    ids = pred.label_ids.copy(); ids[ids == -100] = proc.tokenizer.pad_token_id
    pr = np.where(pred.predictions == -100, proc.tokenizer.pad_token_id, pred.predictions)
    P = proc.batch_decode(pr, skip_special_tokens=True); R = proc.batch_decode(ids, skip_special_tokens=True)
    LAST["pred"], LAST["ref"] = P, R
    Pn, Rn = [text_norm(t) or "_" for t in P], [text_norm(t) or "_" for t in R]
    return {"wer": wer_m.compute(predictions=Pn, references=Rn), "cer": cer_m.compute(predictions=Pn, references=Rn),
            "exact_match": float(np.mean([norm(a) == norm(b) for a, b in zip(P, R)]))}


class Timer(TrainerCallback):
    def on_train_begin(self, a, state, control, **k): self.t0, self.s0 = time.time(), state.global_step
    def on_log(self, a, state, control, logs=None, **k):
        if not hasattr(self, "t0"): return
        done = state.global_step - self.s0
        if done > 0 and state.max_steps:
            sps = (time.time() - self.t0) / done
            print(f"[progress] step {state.global_step}/{state.max_steps}  {sps:.2f}s/step  elapsed {(time.time()-self.t0)/60:.1f} min"
                  f"  ETA(train only) {(state.max_steps-state.global_step)*sps/60:.1f} min", flush=True)


full = args.max_steps < 0 or args.smoke
targs = Seq2SeqTrainingArguments(
    output_dir=str(OUT / "checkpoints"), per_device_train_batch_size=args.bs, per_device_eval_batch_size=16,
    gradient_accumulation_steps=args.accum, learning_rate=args.lr, warmup_steps=0.06, lr_scheduler_type="cosine",
    num_train_epochs=args.epochs, max_steps=args.max_steps, bf16=True,
    eval_strategy="steps" if full else "no", eval_steps=args.eval_steps, save_strategy="steps" if full else "no",
    save_steps=args.eval_steps, load_best_model_at_end=full, metric_for_best_model="cer", greater_is_better=False,
    save_total_limit=3, predict_with_generate=True, generation_max_length=225, logging_steps=10,
    report_to=["tensorboard"], remove_unused_columns=False, label_names=["labels"], dataloader_num_workers=6,
    optim="paged_adamw_8bit", weight_decay=0.01, max_grad_norm=1.0, seed=0)
trainer = Seq2SeqTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_ds["real_val"],
                         data_collator=Collator(), compute_metrics=metrics, processing_class=proc.feature_extractor,
                         callbacks=[Timer()])

snapper = Snapper(load_catalogue(B / "annotations.db"))


def run_eval(tag):
    out, tables = {}, {}
    for k in EVAL_SETS:
        m = trainer.evaluate(eval_ds[k], metric_key_prefix=f"{tag}_{k}")
        df = meta[k].copy().reset_index(drop=True)
        df["prediction"] = LAST["pred"]
        res = {x: m[f"{tag}_{k}_{x}"] for x in ("wer", "cer", "exact_match")}
        if k != "fleurs_test":
            df["snapped"] = [snapper.snap_text(t) for t in df.prediction]
            if k == "synth_test_sentence":   # did the medicine name come out correctly in English letters?
                df["name_ok"] = [norm(n) in norm(pr) for n, pr in zip(df["name"], df.prediction)]
                df["name_ok_snapped"] = [norm(n) in norm(pr) for n, pr in zip(df["name"], df.snapped)]
                res["name_acc"], res["name_acc_snapped"] = df.name_ok.mean(), df.name_ok_snapped.mean()
            else:
                df["exact_snapped"] = [norm(a) == norm(b) for a, b in zip(df.snapped, df.transcription)]
                res["exact_match_snapped"] = df.exact_snapped.mean()
        df.to_csv(OUT / "results" / f"predictions_{tag}_{k}.csv", index=False)
        out[k] = {a: round(float(b), 4) for a, b in res.items()}
        print(tag, k, out[k], flush=True)
    json.dump(out, open(OUT / "results" / f"{tag}.json", "w"), indent=2)
    return out


if not full:
    trainer.train(); print("SPEEDTEST_DONE", flush=True); raise SystemExit

has_ckpt = bool(glob.glob(str(OUT / "checkpoints/checkpoint-*")))
base = json.load(open(OUT / "results/baseline.json")) if (OUT / "results/baseline.json").exists() else run_eval("baseline")
t0 = time.time()
trainer.train(resume_from_checkpoint=has_ckpt)
train_min = round((time.time() - t0) / 60, 1)
ft = run_eval("finetuned")
trainer.model.save_pretrained(OUT / "adapter"); proc.save_pretrained(OUT / "adapter")
pd.DataFrame(trainer.state.log_history).to_csv(OUT / "results/log_history.csv", index=False)

# ---- report
rows = []
for k in EVAL_SETS:
    for mname in base[k]:
        rows.append({"eval_set": k, "metric": mname, "base_whisper_large_v3_urdu": base[k][mname], "finetuned": ft[k][mname]})
tbl = pd.DataFrame(rows); tbl.to_csv(OUT / "results/summary_table.csv", index=False)
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    h = pd.DataFrame(trainer.state.log_history)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    t = h.dropna(subset=["loss"]); ax[0].plot(t.step, t.loss, label="train loss")
    e = h.dropna(subset=["eval_loss"]); ax[0].plot(e.step, e.eval_loss, "o-", label="real val loss"); ax[0].legend(); ax[0].set_xlabel("step")
    ax[1].plot(e.step, e.eval_cer, "o-", label="real val CER"); ax[1].plot(e.step, e.eval_exact_match, "o-", label="real val exact")
    ax[1].legend(); ax[1].set_xlabel("step"); plt.tight_layout(); plt.savefig(OUT / "results/training_curves.png", dpi=130)
except Exception as ex: print("plot failed", ex)
with open(OUT / "results/REPORT.md", "w") as fh:
    fh.write(f"# whisper-large-v3-urdu + QLoRA: medicine names in Urdu speech\n\nTraining: {train_min} min, "
             f"best checkpoint `{trainer.state.best_model_checkpoint}`, train examples {len(train_ds)}\n\n")
    fh.write(tbl.to_markdown(index=False, floatfmt=".3f") + "\n")
print("TRAINING_DONE", flush=True)
