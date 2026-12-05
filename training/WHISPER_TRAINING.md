# Whisper model for MedFlow: what it is and how it was fine-tuned

Every number below comes from the local copy of the training outputs in `training/outputs/`.

## 1. The deployed model

| Item | Value |
|---|---|
| **Name of the fine-tuned model** | `whisper-large-v3-urdu-medicine-qlora` |
| Server folder | `~/medvoice_ft/runs/whisper-large-v3-urdu-medicine-qlora/` |
| Weights used by the app | `.../ct2-fp16/` (CTranslate2, float16, 2.9 GB), loaded by faster-whisper in the `medflow-speech` service |
| Other exports | `.../merged/` (full Hugging Face model) and `.../adapter/` (the LoRA adapter on its own, 224 MB) |
| Local copy | `training/outputs/run2_large-v3-urdu_medicine-in-urdu/` |
| Base (starting) model | **Whisper large-v3-urdu**: Whisper large-v3 (about 1.55 B parameters) already fine-tuned for Urdu. On the server it is at `~/FYP-project/FYP_Repo/backend/.cache/whisper/whisper-large-v3-urdu` |
| Language / task | Urdu (`ur`), `transcribe` |
| Output style | Urdu text, with medicine names kept in English letters (e.g. "مریض کو Augmentin 625 دیں") |

## 2. Why this model (run 2) and not the first one (run 1)

| | Run 1 (older, replaced) | Run 2 (deployed) |
|---|---|---|
| Base model | `openai/whisper-large-v3` | Whisper large-v3-urdu |
| Language | English | Urdu |
| Training data | Real recorded names only | Real names + synthetic speech + general Urdu |
| Epochs / LR | 5 epochs, LR 3e-4 | 2 epochs, LR 2.5e-4 |
| Result | Good at single names, but cannot write Urdu sentences | Writes Urdu sentences with English drug names and keeps general Urdu working |

Run 1 was trained in `runs/whisper-large-v3-medvoice-qlora` and finished in 100.7 min, with its best checkpoint at step 128. On real test names its exact match went from 13.3% to 34.3%. The app needs Urdu sentences, so run 2 replaced it.

## 3. Fine-tuning method: QLoRA

QLoRA = **4-bit quantised base model + small trainable LoRA adapters**. The 1.55 B original weights stay frozen; only the small adapter matrices are trained, which is why it fits on one GPU.

| Setting | Value |
|---|---|
| Quantisation | 4-bit **NF4**, double quantisation, compute in bfloat16 (bitsandbytes) |
| LoRA rank `r` | 32 |
| LoRA alpha | 64 (= 2 × r) |
| LoRA dropout | 0.05 |
| Bias | none |
| Layers adapted | `q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2` (attention + feed-forward, encoder and decoder) |
| Gradient checkpointing | on |
| Optimiser | `paged_adamw_8bit`, weight decay 0.01, gradient clip 1.0 |
| Learning rate | 2.5e-4, cosine schedule, 6% warm-up |
| Batch size | 8 per step × 2 accumulation = **16 effective** |
| Epochs | 2 (1,436 steps) |
| Precision | bf16 |
| Evaluation / saving | every 250 steps; best checkpoint chosen by **lowest CER on the real validation set** |
| Seed | 0 |
| Max label length | 440 tokens; audio cut to 30 s |
| Training time | **226.7 min** (about 3 h 47 min) |
| Best checkpoint | `checkpoint-1250` |

Code: `training/train_urdu.py`. Pipeline: `training/run_urdu_pipeline.sh` (generate synthetic data, then train, then merge and export).

## 4. Training data (11,478 clips)

| Part | Clips | What it is | Why |
|---|---|---|---|
| Real recordings | 2,037 | Doctors and students reading Pakistani medicine names (MedVoice train split) | The real task |
| Synthetic speech | 7,941 (6.6 h) | OmniVoice TTS: 4,549 single names + 3,392 Urdu clinical sentences with a medicine name | Teaches Urdu sentences with English names and many voices |
| FLEURS Urdu (replay) | 1,500 | Google FLEURS `ur_pk` human Urdu speech | Stops the model forgetting general Urdu |

**How the synthetic data was made** (`training/gen_synth.py`, 86.8 min):
- 33 training voices: designed voices (age, gender, pitch) plus voices cloned from real training speakers.
- Every generated clip was transcribed by stock Whisper large-v3 as a quality check. 582 unclear clips were dropped.
- The synthetic test set (577 clips) uses **7 voices and 300 names never seen in training**.

**Audio augmentation during training** (random, per clip):
- Volume change −10 to +6 dB (50% of clips)
- Speed change 0.9–1.1× (30%)
- Added noise at 10–30 dB SNR (30%)
- Low-quality phone effect: down- and up-sampling (15%)

## 5. Progress during training (real validation set)

| Step | CER | Exact match |
|---|---|---|
| 250 | 23.6% | 27.6% |
| 500 | 22.6% | 31.4% |
| 750 | 22.1% | 32.4% |
| 1000 | 20.9% | 35.2% |
| **1250 (best)** | **19.8%** | **36.2%** |
| 1436 (end) | 20.1% | 36.2% |

## 6. Results: before vs after fine-tuning

The "before" column is the starting Whisper large-v3-urdu model. "+ correction" means the output name was snapped to the closest entry in the 8,499-name medicine catalogue (similarity ≥ 80).

| Test set | Metric | Before | After |
|---|---|---|---|
| Real test names (105) | Exact match | 0.0% | 36.2% |
| | Exact match + correction | 0.0% | **63.8%** |
| | CER | 113.5% | 17.2% |
| Real validation names (105) | Exact match + correction | 0.0% | **67.6%** |
| | CER | 118.7% | 19.8% |
| Synthetic names, new voices (279) | Exact match + correction | 0.0% | **81.7%** |
| | CER | 108.7% | 10.4% |
| Urdu sentences with a medicine name (298) | Name correct | 0.0% | 59.1% |
| | Name correct + correction | 0.0% | **83.2%** |
| | WER | 21.6% | **6.0%** |
| General Urdu, FLEURS (300) | WER | 21.2% | **18.9%** (better, nothing forgotten) |

The base model scored 0% on names because it writes brand names in Urdu script. Fine-tuning taught it to keep them in English letters.

## 7. Export and deployment

1. `merge_export.py` merged the LoRA adapter into the full-precision base weights, which gave `merged/`.
2. The merged model was converted to CTranslate2 float16 with `ct2-transformers-converter`, which gave `ct2-fp16/`.
3. The `medflow-speech` service loads `ct2-fp16` with faster-whisper on the GPU, language `ur`.
4. The app then applies catalogue correction to the drug names in the transcript.

## 8. Known limits

- About one in three single names is still wrong even after correction, so the doctor must confirm drug names.
- Spoken numbers (e.g. "625") are the main remaining weakness.
- Recordings from the real test speakers also appear in training, although the test names never do. New-voice testing used synthetic speech only.
