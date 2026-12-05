"""Merge the best LoRA adapter into its base Whisper model (fp16) and export:
   <run>/merged      Hugging Face model (transformers pipeline / further training)
   <run>/ct2-fp16    CTranslate2 model (drop-in for faster-whisper / the MedFlow services)

usage: python merge_export.py <run_dir> <base_model_path_or_id> <language>
"""
import shutil, subprocess, sys, torch
from pathlib import Path
from transformers import WhisperForConditionalGeneration, WhisperProcessor, WhisperFeatureExtractor
from peft import PeftModel

run = Path(sys.argv[1]); base = sys.argv[2]; lang = sys.argv[3] if len(sys.argv) > 3 else "en"
merged, ct2 = run / "merged", run / "ct2-fp16"
m = WhisperForConditionalGeneration.from_pretrained(base, dtype=torch.float16)
m = PeftModel.from_pretrained(m, run / "adapter").merge_and_unload()
m.generation_config.language = lang; m.generation_config.task = "transcribe"; m.generation_config.forced_decoder_ids = None
m.save_pretrained(merged, safe_serialization=True)
proc = WhisperProcessor.from_pretrained(run / "adapter")
proc.save_pretrained(merged)
proc.tokenizer.save_pretrained(merged)
WhisperFeatureExtractor.from_pretrained(base).save_pretrained(merged)   # writes preprocessor_config.json
if not (merged / "preprocessor_config.json").exists() and (Path(base) / "preprocessor_config.json").exists():
    shutil.copy2(Path(base) / "preprocessor_config.json", merged)
print("merged saved:", sorted(p.name for p in merged.iterdir()), flush=True)
subprocess.run([str(Path(sys.executable).with_name("ct2-transformers-converter")), "--model", str(merged),
                "--output_dir", str(ct2), "--quantization", "float16",
                "--copy_files", "tokenizer.json", "preprocessor_config.json", "--force"], check=True)
print("EXPORT_DONE", flush=True)
