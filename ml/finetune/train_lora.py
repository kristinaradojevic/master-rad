"""Local LoRA fine-tuning with MLX, replacing OpenAI's fine-tuning API
(shut down for self-serve use in 2026 — see the README's Fine-tuning
section). Runs entirely on this Mac's GPU via Apple's MLX framework;
requires Apple Silicon and the extra dependency in ml/requirements.txt.

Base model: mlx-community/gemma-3-12b-it-qat-4bit — an open-weight,
already MLX-quantized instruct model, so it works with the app's existing
chat-style prompts (backend/app/services/prompt.py) unchanged. Downloaded
automatically from Hugging Face on first run (~8 GB). Switched from Qwen2.5-7B after three runs gave unusable Serbian (see ml/evaluation/results/finetune_qwen7b_run3.md).

Trains on ml/data/finetune/train.jsonl / valid.jsonl (built by
prepare_finetune_data.py — already in the exact {"messages": [...]} format
mlx_lm.lora expects, no conversion needed).

Hyperparameters below are a starting point sized for this dataset and this
machine's memory (M-series, 24GB unified memory):
- max_seq_length=4096: both 16384 and 8192 were tried first and both
  crashed on the very first training step — 16384 hit Metal's ~14.3GB
  per-buffer ceiling, 8192 then hit a true GPU out-of-memory during the
  backward pass, so --grad-checkpoint alone isn't enough headroom on this
  machine at those lengths. Rather than let mlx_lm.lora truncate long
  verdicts against this cap (an earlier run showed 87% of examples cut,
  keeping ~40% of the verdict text on average), prepare_finetune_data.py
  now pre-splits long verdicts into several chunked examples that each fit
  within it — see that script's module docstring. If training still
  crashes with an out-of-memory error, drop this further (e.g. to 2048)
  and rerun prepare_finetune_data.py + this script.
- batch_size=1 avoids wasting memory padding very unevenly-sized examples.
- iters=1250 is roughly 3 epochs over the ~413 chunked training examples (Gemma tokenizes Cyrillic more compactly, so fewer chunks than with Qwen).
- lora_rank=8 (mlx_lm's own default), set via the generated YAML config
  below — rank isn't exposed as its own CLI flag, only through --config.
  History: a first run at rank 8 (1500 iters) and a second at rank 16
  (2000 iters) both produced unfaithful, incoherent output, and rank 16
  was worse (overfitting to memorized fragments). Both were trained on
  data that was itself flawed (missing defense attorney, wrong case
  numbers, thin defendant details, multi-defendant verdicts, Latin text
  inside a Cyrillic prompt). This run reuses rank 8 on the cleaned data
  to separate "bad data" from "weak base model" as the cause. Expect
  several hours; run overnight or somewhere the Mac won't sleep.

Usage:
    python ml/finetune/train_lora.py
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "ml" / "data" / "finetune"
ADAPTER_DIR = DATA_DIR / "adapters"
FUSED_DIR = DATA_DIR / "fused_model"
RUN_RECORD = DATA_DIR / "lora_run.json"
LORA_CONFIG_FILE = DATA_DIR / "lora_config.yaml"

BASE_MODEL = "mlx-community/gemma-3-12b-it-qat-4bit"

HYPERPARAMS = {
    "fine_tune_type": "lora",
    "num_layers": 8,
    "batch_size": 1,
    "iters": 1250,
    "max_seq_length": 4096,
    "lora_rank": 8,
}


def _mlx_bin(name: str) -> str:
    # Console scripts installed by pip live alongside the interpreter
    # that ran `pip install` — this finds the venv's copy rather than
    # relying on PATH.
    candidate = Path(sys.executable).parent / name
    return str(candidate) if candidate.exists() else name


def main():
    train_file = DATA_DIR / "train.jsonl"
    if not train_file.exists():
        sys.exit(f"{train_file} not found — run prepare_finetune_data.py first.")

    try:
        import mlx_lm  # noqa: F401
    except ImportError:
        sys.exit(
            "mlx-lm is not installed. Run:\n"
            "  backend/.venv/bin/pip install -r ml/requirements.txt\n"
            "(Apple Silicon only.)"
        )

    # lora_rank isn't its own CLI flag — only settable via --config YAML
    # (see module docstring). The config's lora_parameters *replaces* the
    # whole dict rather than merging keys, so dropout/scale have to be
    # spelled out here too (mlx_lm's own defaults) or training crashes with
    # a KeyError partway through startup — caught by a smoke test before
    # committing to a multi-hour run.
    LORA_CONFIG_FILE.write_text(
        yaml.safe_dump(
            {"lora_parameters": {"rank": HYPERPARAMS["lora_rank"], "dropout": 0.0, "scale": 20.0}}
        ),
        encoding="utf-8",
    )

    lora_cmd = [
        _mlx_bin("mlx_lm.lora"),
        "--model", BASE_MODEL,
        "--train",
        "--data", str(DATA_DIR),
        "--adapter-path", str(ADAPTER_DIR),
        "--config", str(LORA_CONFIG_FILE),
        "--fine-tune-type", HYPERPARAMS["fine_tune_type"],
        "--num-layers", str(HYPERPARAMS["num_layers"]),
        "--batch-size", str(HYPERPARAMS["batch_size"]),
        "--iters", str(HYPERPARAMS["iters"]),
        "--max-seq-length", str(HYPERPARAMS["max_seq_length"]),
        "--mask-prompt",
        "--grad-checkpoint",
    ]
    print("Starting LoRA training (this can take a while — progress prints below):")
    print(" ".join(lora_cmd), "\n")
    start = time.time()
    subprocess.run(lora_cmd, check=True)
    train_seconds = round(time.time() - start)

    # mlx_lm.fuse resolves the base model with local_files_only=True and
    # fails on a cache missing README/.gitattributes (happened on both the
    # Qwen and Gemma runs), after hours of training. Complete the snapshot first.
    from huggingface_hub import snapshot_download

    snapshot_download(BASE_MODEL)

    fuse_cmd = [
        _mlx_bin("mlx_lm.fuse"),
        "--model", BASE_MODEL,
        "--adapter-path", str(ADAPTER_DIR),
        "--save-path", str(FUSED_DIR),
    ]
    print("\nFusing the adapter into a standalone model:")
    print(" ".join(fuse_cmd), "\n")
    subprocess.run(fuse_cmd, check=True)

    RUN_RECORD.write_text(
        json.dumps(
            {"base_model": BASE_MODEL, **HYPERPARAMS, "train_seconds": train_seconds},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nDone in {train_seconds}s. Fused model saved to {FUSED_DIR}")
    print("\nServe it with:")
    print(f"  backend/.venv/bin/mlx_lm.server --model {FUSED_DIR} --port 8081 --max-tokens 8000")
    print("\nThen add to backend/.env:")
    print("  LOCAL_MLX_BASE_URL=http://localhost:8081/v1")


if __name__ == "__main__":
    main()
