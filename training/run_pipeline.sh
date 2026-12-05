#!/usr/bin/env bash
# Full unattended pipeline on the GPU server (runs as a systemd --user job, survives SSH disconnects).
# Progress: tail -f ~/medvoice_ft/logs/pipeline.log
set -uo pipefail
cd ~/medvoice_ft
export HF_HOME=~/medvoice_ft/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
RUN=runs/whisper-large-v3-medvoice-qlora
stage() { echo "=== [$(date '+%F %T')] $*"; echo "$*" > logs/STAGE; }

stage "1/6 stopping MedFlow speech + LLM services to free VRAM"
systemctl --user stop medflow-llm.service medflow-speech.service
sleep 10; nvidia-smi --query-gpu=memory.used,memory.total --format=csv

if [ "${SKIP_SETUP:-0}" != "1" ]; then   # SKIP_SETUP=1: install + speed test already done
stage "2/6 installing packages"
~/.local/bin/uv pip install --python .venv torch transformers peft bitsandbytes accelerate datasets evaluate \
  jiwer soundfile scipy pandas matplotlib tensorboard tabulate ctranslate2 || { stage "FAILED install"; exit 1; }
.venv/bin/python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"

stage "3/6 speed test (15 steps)"
.venv/bin/python train_qlora.py --data dataset --out runs/speedtest --max_steps 15 > logs/speedtest.log 2>&1 \
  || { stage "FAILED speedtest (see logs/speedtest.log)"; tail -40 logs/speedtest.log; exit 1; }
grep "\[progress\]" logs/speedtest.log | tail -2; rm -rf runs/speedtest
fi

stage "4/6 training (QLoRA, checkpoint every epoch, auto-resume)"
for attempt in 1 2 3; do
  .venv/bin/python train_qlora.py --data dataset --out $RUN >> logs/train.log 2>&1 && break
  echo "training exited with error (attempt $attempt), resuming from last checkpoint in 30s"; sleep 30
done
grep -q TRAINING_DONE logs/train.log || { stage "FAILED training (see logs/train.log)"; exit 1; }

stage "5/6 merging adapter + exporting HF and CTranslate2 weights"
.venv/bin/python merge_export.py $RUN > logs/export.log 2>&1 || stage "export failed (adapter still saved)"

stage "6/6 DONE"
cat $RUN/results/REPORT.md
echo "Services are still STOPPED. Restart with: systemctl --user start medflow-speech.service medflow-llm.service"
