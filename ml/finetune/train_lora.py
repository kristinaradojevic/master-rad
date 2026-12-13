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
- iters=1400 is roughly 2 epochs over the 691 training examples (introductions
  and reasoning chunks) made by prepare_finetune_data.py.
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
    python ml/finetune/train_lora.py --resume-from 900

--resume-from N continues an interrupted run from the checkpoint saved at
cumulative iteration N (also one produced by an earlier resumed run),
training only the remaining iterations. It writes to a separate
adapters_from_N/ directory so the original checkpoints stay untouched. Only
the weights carry over: the optimizer state and data order start fresh, and
iteration numbers in the log restart at 1.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "ml" / "data" / "finetune"
RUN_DIR = DATA_DIR
ADAPTER_DIR = RUN_DIR / "adapters"
RUN_RECORD = RUN_DIR / "lora_run.json"
LORA_CONFIG_FILE = DATA_DIR / "lora_config.yaml"

BASE_MODEL = "mlx-community/gemma-3-12b-it-qat-4bit"

HYPERPARAMS = {
    "fine_tune_type": "lora",
    "num_layers": 8,
    "batch_size": 1,
    "iters": 1400,
    "max_seq_length": 4096,
    "lora_rank": 8,
}


def _mlx_bin(name: str) -> str:
    # Console scripts installed by pip live alongside the interpreter
    # that ran `pip install` — this finds the venv's copy rather than
    # relying on PATH.
    candidate = Path(sys.executable).parent / name
    return str(candidate) if candidate.exists() else name


# Runs mlx_lm.lora with MLX's "wired memory" request disabled. Its trainer
# pins up to ~19 of this Mac's 24 GB as non-swappable GPU memory, and two
# runs here ended in a macOS kernel panic in the GPU driver ("completeMemory()
# prepare count underflow", IOGPUMemory.cpp). Public MLX issue reports of the
# same panic point at wired memory / memory pressure; this is a precaution
# based on those reports, not a confirmed fix.
_LORA_NO_WIRED = (
    "import mlx.core as mx; mx.set_wired_limit = lambda *a, **k: 0; "
    "from mlx_lm.lora import main; main()"
)


def _find_checkpoint(done: int) -> Path | None:
    """Checkpoint for cumulative iteration `done`: either from the original
    run, or from a resumed one, whose file numbers restart at its offset."""
    dirs = [(0, ADAPTER_DIR)] + [
        (int(d.name.rsplit("_", 1)[1]), d) for d in RUN_DIR.glob("adapters_from_*")
    ]
    for offset, directory in dirs:
        candidate = directory / f"{done - offset:07d}_adapters.safetensors"
        if done > offset and candidate.exists():
            return candidate
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-from", type=int, default=0, metavar="N")
    done = parser.parse_args().resume_from

    adapter_dir = ADAPTER_DIR
    iters = HYPERPARAMS["iters"]
    resume_args = []
    if done:
        checkpoint = _find_checkpoint(done)
        if checkpoint is None or done >= iters:
            sys.exit(f"Can't resume: need a checkpoint for iteration {done}, with N < {iters}.")
        adapter_dir = RUN_DIR / f"adapters_from_{done}"
        iters -= done
        resume_args = ["--resume-adapter-file", str(checkpoint)]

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
        sys.executable, "-c", _LORA_NO_WIRED,
        "--model", BASE_MODEL,
        "--train",
        "--data", str(DATA_DIR),
        "--adapter-path", str(adapter_dir),
        "--config", str(LORA_CONFIG_FILE),
        "--fine-tune-type", HYPERPARAMS["fine_tune_type"],
        "--num-layers", str(HYPERPARAMS["num_layers"]),
        "--batch-size", str(HYPERPARAMS["batch_size"]),
        "--iters", str(iters),
        "--max-seq-length", str(HYPERPARAMS["max_seq_length"]),
        "--mask-prompt",
        "--grad-checkpoint",
        "--save-every", "50",
        *resume_args,
    ]
    print("Starting LoRA training (this can take a while — progress prints below):")
    print(" ".join(lora_cmd), "\n")
    start = time.time()
    subprocess.run(lora_cmd, check=True)
    train_seconds = round(time.time() - start)

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    RUN_RECORD.write_text(
        json.dumps(
            {
                "base_model": BASE_MODEL,
                **HYPERPARAMS,
                "resumed_from_iter": done,
                "train_seconds": train_seconds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    # The adapter is served on top of the base model, never fused into it:
    # fusing into a 4-bit model re-quantizes the weights and rounds the small
    # LoRA changes away (tested: the fused model wrote like the untrained one,
    # base + adapter wrote like the training verdicts).
    print(f"\nDone in {train_seconds}s. Adapter saved to {adapter_dir}")
    print("\nServe the base model with:")
    print(f"  backend/.venv/bin/mlx_lm.server --model {BASE_MODEL} --port 8081 --max-tokens 8000 --prompt-cache-size 0")
    print("\nThen set in backend/.env:")
    print("  LOCAL_MLX_BASE_URL=http://localhost:8081/v1")
    print(f"  LOCAL_MLX_ADAPTER={adapter_dir}")


if __name__ == "__main__":
    main()
