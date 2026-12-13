"""Build the fine-tuning dataset (mlx_lm.lora "messages" JSONL) from the
rich structured fields (extract_structured_fields.py) and the original verdict
texts.

The model is trained on only what it writes in the app (see
backend/app/services/llm/local_mlx_provider.py), two kinds of example per
verdict:
  1. introduction — the target is the template letterhead followed by the
     verdict's real introduction paragraph;
  2. reasoning — the target is the heading "О б р а з л о ж е њ е" followed by
     the real reasoning. Reasoning is far longer than one example fits
     (max_seq_length 4096, after out-of-memory errors at higher values), so it
     is split into consecutive chunks; chunks after the first get the tail of
     the previous one via CONTINUATION_TEMPLATE, as the generation loop does.
The operative part, signatures and legal-remedy notice are NOT in the targets:
the app builds them from the judge's input (verdict_template.py).

The input is the app's real system prompt and user prompt (prompt.py) with
use_rag=False and num_examples=0. Chunk sizes are measured with Gemma 3's own
tokenizer and chat template, so mlx_lm.lora never has to truncate anything.
Documents that aren't judgments (rulings) are skipped. A verdict's examples
stay together in the train or validation split.

Requires ml/data/split.json and ml/data/structured/*.json.

Usage:
    python ml/preprocess/prepare_finetune_data.py
"""

import json
import random
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.schemas import VerdictInput  # noqa: E402
from app.services import verdict_template  # noqa: E402
from app.services.prompt import (  # noqa: E402
    CONTINUATION_TEMPLATE,
    SYSTEM_PROMPT,
    build_user_prompt,
)

EXTRACTED_DIR = REPO_ROOT / "ml" / "data" / "extracted"
STRUCTURED_DIR = REPO_ROOT / "ml" / "data" / "structured"
SPLIT_FILE = REPO_ROOT / "ml" / "data" / "split.json"
OUT_DIR = REPO_ROOT / "ml" / "data" / "finetune"

VALIDATION_FRACTION = 0.1
SEED = 42

# Must match train_lora.py's BASE_MODEL — only the tokenizer config gets
# downloaded here (a few MB), not the full model weights.
BASE_MODEL = "mlx-community/gemma-3-12b-it-qat-4bit"

# mlx_lm.lora trains at max_seq_length=4096 (see train_lora.py). Leaving a
# small margin below that absorbs rounding at chunk boundaries (decoding
# then re-encoding a token slice isn't always perfectly length-stable) and
# whatever separator mlx_lm's own chat-template formatting adds beyond what
# we measure below.
MAX_SEQ_LENGTH = 4096
SAFETY_MARGIN_TOKENS = 64
HARD_CAP_TOKENS = MAX_SEQ_LENGTH - SAFETY_MARGIN_TOKENS
# Tail of the previous chunk repeated as context so continuation chunks
# don't start from nothing.
CONTEXT_OVERLAP_TOKENS = 500

TOKENIZER = AutoTokenizer.from_pretrained(BASE_MODEL)


_INTRO_END = re.compile(r"П\s*Р\s*Е\s*С\s*У\s*Д\s*У")
_NAROD = re.compile(r"У\s*И\s*М\s*Е\s+Н\s*А\s*Р\s*О\s*Д\s*А\s*!?")
_HEADING = re.compile(r"О\s*б\s*р\s*а\s*з\s*л\s*о\s*ж\s*е\s*њ\s*е", re.I)
# Where the reasoning ends and the parts produced by the template begin.
_REASONING_END = re.compile(
    r"\n[ \t]*(Записничар|ЗАПИСНИЧАР|ПОУКА|Поука\s+о|С ?У ?Д ?И ?Ј ?А\b|Судија\s*:|Зто\b|ЗТО\b)"
)


def _tidy(text: str) -> str:
    """Removes Word field codes left over from docx extraction ("PAGE PAGE 7")
    and layout whitespace, so the model doesn't learn them as signal."""
    text = re.sub(r"[ \t]*\bPAGE\b(?:[ \t]+PAGE\b)?(?:[ \t]+\d+)?", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _split_verdict(text: str) -> tuple[str, str]:
    """(introduction, reasoning) of a real verdict. The letterhead, operative
    part, signatures and legal-remedy notice are left out: the app assembles
    them from the judge's input (verdict_template.py), the model never writes
    them. Raises ValueError for anything that isn't a full judgment."""
    end_intro = _INTRO_END.search(text)
    if not end_intro:
        raise ValueError("no 'П Р Е С У Д У' — not a judgment")
    narod = _NAROD.search(text[: end_intro.start()])
    if not narod:
        raise ValueError("no 'У ИМЕ НАРОДА' before the operative part")
    heading = _HEADING.search(text, end_intro.end())
    if not heading:
        raise ValueError("no reasoning heading after the operative part")
    end = _REASONING_END.search(text, heading.end())
    reasoning = text[heading.end(): end.start() if end else len(text)]
    intro = text[narod.end(): end_intro.start()]
    return _tidy(intro), _tidy(reasoning)


def _chat_template_tokens(system_prompt: str, user_prompt: str) -> int:
    """Exact token count for everything except the assistant's own content
    — the real system/user text plus whatever role markers and separators
    Gemma's chat template adds around them."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    # add_generation_prompt appends the marker that would normally open the
    # assistant's turn, so this counts everything the assistant's content
    # budget actually has to fit after.
    # apply_chat_template returns a BatchEncoding (dict-like, with
    # "input_ids"/"attention_mask" keys) by default — len() on it counts
    # keys, not tokens. Pull out input_ids explicitly.
    return len(TOKENIZER.apply_chat_template(messages, add_generation_prompt=True)["input_ids"])


def _chunk(
    base_user_prompt: str, tokens: list[int], first_chunk_has_no_tail: bool = True
) -> list[tuple[str, str]]:
    """Splits `tokens` into (user_prompt, target_text) pairs that each fit
    max_seq_length. Chunks after the first get the tail of the previous one
    via CONTINUATION_TEMPLATE, exactly as the app's generation loop does."""
    out = []
    pos = 0
    tail_tokens: list[int] = []
    while pos < len(tokens):
        if pos == 0:
            user_prompt = base_user_prompt
        else:
            user_prompt = base_user_prompt + CONTINUATION_TEMPLATE.format(
                tail=TOKENIZER.decode(tail_tokens)
            )
        overhead = _chat_template_tokens(SYSTEM_PROMPT, user_prompt)
        if overhead >= HARD_CAP_TOKENS:
            raise ValueError(
                f"prompt alone is {overhead} tokens, >= the {HARD_CAP_TOKENS} budget"
            )
        budget = max(200, HARD_CAP_TOKENS - overhead)
        chunk_tokens = tokens[pos: pos + budget]
        chunk_text = TOKENIZER.decode(chunk_tokens)
        # Decode/re-encode isn't perfectly length-stable: re-check for real.
        while True:
            total = len(
                TOKENIZER.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": chunk_text},
                    ]
                )["input_ids"]
            )
            if total <= MAX_SEQ_LENGTH or len(chunk_tokens) <= 1:
                break
            chunk_tokens = chunk_tokens[: -max(1, total - MAX_SEQ_LENGTH)]
            chunk_text = TOKENIZER.decode(chunk_tokens)
        out.append((user_prompt, chunk_text))
        pos += len(chunk_tokens)
        tail_tokens = tokens[max(0, pos - CONTEXT_OVERLAP_TOKENS): pos]
    return out


def _example(user_prompt: str, target: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": target},
        ]
    }


def _build_examples(name: str) -> dict[str, list[dict]]:
    """Two kinds of examples per verdict, matching how the app uses the model
    (local_mlx_provider.py): the introduction (continuing the template
    letterhead) and the reasoning (continuing the heading)."""
    stem = Path(name).stem
    fields = json.loads((STRUCTURED_DIR / f"{stem}.json").read_text(encoding="utf-8"))
    # model_construct: no strict validation (e.g. JMBG of exactly 13 digits);
    # that exists for the live form, not for old verdicts with gaps.
    verdict_input = VerdictInput.model_construct(**fields)
    intro, reasoning = _split_verdict((EXTRACTED_DIR / name).read_text(encoding="utf-8"))
    base_user_prompt = build_user_prompt(verdict_input, use_rag=False, num_examples=0)

    intro_target = verdict_template.letterhead(verdict_input) + intro
    # No special tokens: otherwise "<bos>" ends up in the target as text.
    reasoning_tokens = TOKENIZER.encode(
        verdict_template.REASONING_HEADING + "\n\n" + reasoning, add_special_tokens=False
    )
    return {
        "intro": [_example(base_user_prompt, intro_target)],
        "reasoning": [_example(u, t) for u, t in _chunk(base_user_prompt, reasoning_tokens)],
    }


def main():
    if not SPLIT_FILE.exists():
        sys.exit(f"{SPLIT_FILE} not found — run split_corpus.py first.")
    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    finetune_files = split["finetune"]

    # Grouped by source verdict so a verdict's chunks all land in the same
    # train/valid split — otherwise a model validated on a chunk it saw the
    # neighboring chunk of during training would look better than it is.
    examples_by_file: dict[str, list[dict]] = {}
    kinds = {"intro": 0, "reasoning": 0}
    missing = []
    for name in finetune_files:
        stem = Path(name).stem
        if not (STRUCTURED_DIR / f"{stem}.json").exists():
            missing.append(name)
            continue
        try:
            built = _build_examples(name)
            examples_by_file[name] = built["intro"] + built["reasoning"]
            for kind in kinds:
                kinds[kind] += len(built[kind])
        except Exception as e:
            print(f"SKIPPED: {name} ({e})")

    if missing:
        print(f"{len(missing)} file(s) have no extracted structured fields yet — "
              "run extract_structured_fields.py first. Skipping them:")
        for name in missing:
            print(f"  - {name}")

    if not examples_by_file:
        sys.exit("No usable training examples — nothing to write.")

    print(f"{len(examples_by_file)} verdicts -> {sum(len(r) for r in examples_by_file.values())} "
          f"training examples (introductions: {kinds['intro']}, reasoning chunks: {kinds['reasoning']})")

    names = list(examples_by_file.keys())
    rng = random.Random(SEED)
    rng.shuffle(names)
    cutoff = max(1, round(len(names) * (1 - VALIDATION_FRACTION)))
    train_names, valid_names = names[:cutoff], names[cutoff:]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split_name, split_names in [("train", train_names), ("valid", valid_names)]:
        rows = [row for name in split_names for row in examples_by_file[name]]
        rng.shuffle(rows)
        out_path = OUT_DIR / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{len(rows)} examples ({len(split_names)} verdicts) -> {out_path}")


if __name__ == "__main__":
    main()
