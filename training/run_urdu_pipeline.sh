#!/usr/bin/env bash
# Unattended Urdu-medicine STT pipeline (systemd --user job; survives SSH disconnects).
# Progress: cat ~/medvoice_ft/logs/STAGE ; tail ~/medvoice_ft/logs/urdu_pipeline.log
set -uo pipefail
cd ~/medvoice_ft
RUN=runs/whisper-large-v3-urdu-medicine-qlora
BASE=~/FYP-project/FYP_Repo/backend/.cache/whisper/whisper-large-v3-urdu
stage() { echo "=== [$(date '+%F %T')] $*"; echo "$*" > logs/STAGE; }

stage "U1/4 MedFlow services stay stopped (GPU free)"
systemctl --user stop medflow-llm.service medflow-speech.service
nvidia-smi --query-gpu=memory.used,memory.total --format=csv

if ! grep -q SYNTH_DONE logs/synth.log 2>/dev/null; then
  stage "U2/4 generating multi-speaker synthetic medicine speech (OmniVoice) + Whisper QC"
  rm -rf synth
  HF_HOME=~/medflow-models/hf ~/medflow-models/venv-speech/bin/python gen_synth.py > logs/synth.log 2>&1 \
    || { stage "FAILED synth (logs/synth.log)"; tail -30 logs/synth.log; exit 1; }
fi
grep SYNTH_DONE logs/synth.log

stage "U3/4 QLoRA training on whisper-large-v3-urdu (checkpoints every 250 steps, auto-resume)"
export HF_HOME=~/medvoice_ft/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
for attempt in 1 2 3; do
  .venv/bin/python train_urdu.py --out $RUN >> logs/train_urdu.log 2>&1 && break
  echo "training exited with error (attempt $attempt), resuming in 30s"; sleep 30
done
grep -q TRAINING_DONE logs/train_urdu.log || { stage "FAILED training (logs/train_urdu.log)"; exit 1; }

stage "U4/4 merging adapter + exporting HF and CTranslate2 weights"
.venv/bin/python merge_export.py $RUN $BASE ur > logs/export_urdu.log 2>&1 || stage "export failed (adapter still saved)"
stage "URDU DONE"
cat $RUN/results/REPORT.md
echo "MedFlow services are still STOPPED. Restart: systemctl --user start medflow-speech.service medflow-llm.service"
