"""QLoRA fine-tuning of Whisper large-v3 on the cleaned MedVoice dataset.

  * base model loaded in 4-bit NF4 (bitsandbytes, double quant, bf16 compute)
  * LoRA adapters (r=32, alpha=64) on all attention + MLP projections of encoder and decoder
  * checkpoint every epoch (adapter + optimizer + scheduler), best kept by validation CER,
    automatic resume if the job is restarted
  * baseline (= base model, LoRA is zero at init) and fine-tuned scores on the test set,
    per-clip predictions, per-speaker tables, plots, and a markdown report

Usage (on the GPU server):  python train_qlora.py --data dataset --out runs/whisper-large-v3-medvoice-qlora
"""
import argparse, io, json, os, random, re, time, glob
from dataclasses import dataclass
from pathlib import Path

import numpy as np, pandas as pd, soundfile as sf, scipy.signal as ss, torch
from datasets import load_dataset, Audio
from transformers import (WhisperProcessor, WhisperForConditionalGeneration, BitsAndBytesConfig,
                          Seq2SeqTrainingArguments, Seq2SeqTrainer, TrainerCallback)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

p = argparse.ArgumentParser()
p.add_argument("--data", default="dataset")
p.add_argument("--model", default="openai/whisper-large-v3")
p.add_argument("--out", default="runs/whisper-large-v3-medvoice-qlora")
p.add_argument("--epochs", type=float, default=5)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--accum", type=int, default=2)
p.add_argument("--rank", type=int, default=32)
p.add_argument("--max_steps", type=int, default=-1, help="for a quick speed test")
args = p.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
(OUT / "results").mkdir(exist_ok=True)
random.seed(0); np.random.seed(0); torch.manual_seed(0)
json.dump(vars(args), open(OUT / "results" / "config.json", "w"), indent=2)

# ------------------------------------------------------------------ data
# Built straight from metadata.csv + soundfile: no audiofolder/torchcodec/FFmpeg dependency.
from datasets import Dataset, DatasetDict
meta = {s: pd.read_csv(Path(args.data) / s / "metadata.csv") for s in ("train", "validation", "test")}


def split_ds(df, root):
    return Dataset.from_dict({"audio": [str(Path(root) / f) for f in df.file_name],
                              "transcription": df.transcription.astype(str).tolist()})


ds = DatasetDict({s: split_ds(meta[s], Path(args.data) / s) for s in meta})
proc = WhisperProcessor.from_pretrained(args.model, language="en", task="transcribe")


def load_audio(a):
    y, sr = sf.read(a, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    assert sr == 16000, sr
    return y


def augment(y):
    if random.random() < 0.5: y = y * 10 ** (random.uniform(-10, 6) / 20)
    if random.random() < 0.3:
        r = random.uniform(0.9, 1.1); y = ss.resample(y, max(1, int(len(y) / r)))
    if random.random() < 0.3:
        rms = np.sqrt(np.mean(y**2)) + 1e-9
        y = y + np.random.randn(len(y)) * rms / 10 ** (random.uniform(10, 30) / 20)
    if random.random() < 0.15:                       # narrowband (phone / Bluetooth) simulation
        y = ss.resample_poly(ss.resample_poly(y, 1, 2), 2, 1)
    return np.clip(y, -1, 1).astype(np.float32)


def featurize(y, text):
    return {"input_features": proc.feature_extractor(y, sampling_rate=16000).input_features[0],
            "labels": proc.tokenizer(text).input_ids}


def train_tf(b):
    out = {"input_features": [], "labels": []}
    for a, t in zip(b["audio"], b["transcription"]):
        r = featurize(augment(load_audio(a)), t)
        out["input_features"].append(r["input_features"]); out["labels"].append(r["labels"])
    return out


cols = ds["train"].column_names
ds["train"].set_transform(train_tf)
for s in ("validation", "test"):
    ds[s] = ds[s].map(lambda b: featurize(load_audio(b["audio"]), b["transcription"]), remove_columns=cols)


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
model = WhisperForConditionalGeneration.from_pretrained(args.model, quantization_config=bnb, device_map={"": 0},
                                                        dtype=torch.bfloat16)
model.config.use_cache = False
model.generation_config.language = "en"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                        gradient_checkpointing_kwargs={"use_reentrant": False})
lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none",
                  target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])
model = get_peft_model(model, lora)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)", flush=True)

# ------------------------------------------------------------------ metrics
import evaluate
wer_m, cer_m = evaluate.load("wer"), evaluate.load("cer")
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()
LAST_PRED = {}


def metrics(pred):
    ids = pred.label_ids.copy(); ids[ids == -100] = proc.tokenizer.pad_token_id
    pr = pred.predictions; pr = np.where(pr == -100, proc.tokenizer.pad_token_id, pr)
    P = proc.batch_decode(pr, skip_special_tokens=True); R = proc.batch_decode(ids, skip_special_tokens=True)
    LAST_PRED["pred"], LAST_PRED["ref"] = P, R
    Pn, Rn = [norm(t) or "_" for t in P], [norm(t) or "_" for t in R]
    return {"wer": wer_m.compute(predictions=Pn, references=Rn), "cer": cer_m.compute(predictions=Pn, references=Rn),
            "exact_match": float(np.mean([a == b for a, b in zip(Pn, Rn)]))}


class Timer(TrainerCallback):
    def on_train_begin(self, a, state, control, **k): self.t0, self.s0 = time.time(), state.global_step
    def on_log(self, a, state, control, logs=None, **k):
        if not hasattr(self, "t0"): return          # evaluation before training starts
        done = state.global_step - self.s0
        if done > 0 and state.max_steps:
            sps = (time.time() - self.t0) / done
            left = (state.max_steps - state.global_step) * sps
            print(f"[progress] step {state.global_step}/{state.max_steps}  {sps:.2f}s/step  "
                  f"elapsed {(time.time()-self.t0)/60:.1f} min  ETA(train only) {left/60:.1f} min", flush=True)


targs = Seq2SeqTrainingArguments(
    output_dir=str(OUT / "checkpoints"), per_device_train_batch_size=args.bs, per_device_eval_batch_size=16,
    gradient_accumulation_steps=args.accum, learning_rate=args.lr, warmup_steps=0.08, lr_scheduler_type="cosine",
    num_train_epochs=args.epochs, max_steps=args.max_steps, bf16=True,
    eval_strategy="epoch" if args.max_steps < 0 else "no", save_strategy="epoch" if args.max_steps < 0 else "no",
    load_best_model_at_end=args.max_steps < 0, metric_for_best_model="cer", greater_is_better=False,
    save_total_limit=3, predict_with_generate=True, generation_max_length=40, logging_steps=10,
    report_to=["tensorboard"], remove_unused_columns=False, label_names=["labels"],
    dataloader_num_workers=4, optim="paged_adamw_8bit", weight_decay=0.01, max_grad_norm=1.0, seed=0)
trainer = Seq2SeqTrainer(model=model, args=targs, train_dataset=ds["train"], eval_dataset=ds["validation"],
                         data_collator=Collator(), compute_metrics=metrics, processing_class=proc.feature_extractor,
                         callbacks=[Timer()])


def predictions_table(split, tag):
    m = trainer.evaluate(ds[split], metric_key_prefix=f"{tag}_{split}")
    df = meta[split][["file_name", "speaker", "brand_name", "transcription", "verdict"]].copy()
    df["prediction"] = LAST_PRED["pred"]
    df["correct"] = [norm(a) == norm(b) for a, b in zip(df.prediction, df.transcription)]
    df.to_csv(OUT / "results" / f"predictions_{tag}_{split}.csv", index=False)
    return m, df


# ------------------------------------------------------------------ run
if args.max_steps > 0:                                    # speed test only
    trainer.train(); print("SPEEDTEST_DONE", flush=True); raise SystemExit

res = {}
if not glob.glob(str(OUT / "checkpoints" / "checkpoint-*")):
    print("== baseline evaluation (base large-v3, LoRA is zero at init) ==", flush=True)
    res["baseline_test"], base_df = predictions_table("test", "baseline")
    print(res["baseline_test"], flush=True)
    json.dump(res, open(OUT / "results" / "baseline.json", "w"), indent=2)
else:
    res.update(json.load(open(OUT / "results" / "baseline.json")))
    base_df = pd.read_csv(OUT / "results" / "predictions_baseline_test.csv")

t0 = time.time()
trainer.train(resume_from_checkpoint=bool(glob.glob(str(OUT / "checkpoints" / "checkpoint-*"))))
res["train_minutes"] = round((time.time() - t0) / 60, 1)
res["best_checkpoint"] = trainer.state.best_model_checkpoint

print("== fine-tuned evaluation ==", flush=True)
res["finetuned_validation"], _ = predictions_table("validation", "finetuned")
res["finetuned_test"], ft_df = predictions_table("test", "finetuned")
print(res["finetuned_test"], flush=True)

# save best adapter
trainer.model.save_pretrained(OUT / "adapter")
proc.save_pretrained(OUT / "adapter")

# per-speaker table
sp = (pd.DataFrame({"speaker": ft_df.speaker, "baseline": base_df.correct.values, "finetuned": ft_df.correct.values})
      .groupby("speaker").agg(clips=("finetuned", "size"), baseline_exact=("baseline", "mean"), finetuned_exact=("finetuned", "mean")))
sp.round(3).to_csv(OUT / "results" / "per_speaker_test.csv")

# training history + plots
hist = pd.DataFrame(trainer.state.log_history); hist.to_csv(OUT / "results" / "log_history.csv", index=False)
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    h = hist.dropna(subset=["loss"]); ax[0].plot(h.step, h.loss, label="train loss")
    e = hist.dropna(subset=["eval_loss"]); ax[0].plot(e.step, e.eval_loss, "o-", label="val loss"); ax[0].legend(); ax[0].set_xlabel("step")
    ax[1].plot(e.epoch, e.eval_cer, "o-", label="val CER"); ax[1].plot(e.epoch, e.eval_wer, "o-", label="val WER")
    ax[1].plot(e.epoch, e.eval_exact_match, "o-", label="val exact match"); ax[1].legend(); ax[1].set_xlabel("epoch")
    plt.tight_layout(); plt.savefig(OUT / "results" / "training_curves.png", dpi=130)
except Exception as ex:
    print("plot failed", ex)

# review clips (not trained on): what does the fine-tuned model hear?
try:
    rmeta = pd.read_csv(Path(args.data) / "review" / "metadata.csv")
    rv = split_ds(rmeta, Path(args.data) / "review")
    rv = rv.map(lambda b: featurize(load_audio(b["audio"]), b["transcription"]), remove_columns=rv.column_names)
    trainer.evaluate(rv, metric_key_prefix="review")
    rmeta["finetuned_prediction"] = LAST_PRED["pred"]
    rmeta[["annotation_id", "speaker", "brand_name", "transcription", "asr_hyp", "large_v3_hyp", "finetuned_prediction",
           "review_reason"]].to_csv(OUT / "results" / "review_clips_finetuned_predictions.csv", index=False)
except Exception as ex:
    print("review prediction failed", ex)

json.dump(res, open(OUT / "results" / "metrics.json", "w"), indent=2, default=str)
b, f = res["baseline_test"], res["finetuned_test"]
with open(OUT / "results" / "REPORT.md", "w") as fh:
    fh.write(f"# Whisper large-v3 QLoRA: MedVoice results\n\nTraining time: {res['train_minutes']} min, best checkpoint: `{res['best_checkpoint']}`\n\n")
    fh.write("| Test set (105 clips) | Baseline large-v3 | Fine-tuned |\n|---|---|---|\n")
    for k in ("exact_match", "cer", "wer"):
        fh.write(f"| {k} | {b['baseline_test_'+k]:.3f} | {f['finetuned_test_'+k]:.3f} |\n")
    fh.write("\n## Per speaker (exact match, test)\n\n" + sp.round(3).to_markdown() + "\n")
print("TRAINING_DONE", flush=True)
