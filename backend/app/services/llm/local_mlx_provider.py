"""Provider for the locally fine-tuned model served by `mlx_lm.server`
(see ml/finetune/train_lora.py and the README's Fine-tuning section).

Unlike the API providers this one doesn't ask for a whole verdict in one
call. The parts with a legally fixed form are assembled from the judge's
input (services/verdict_template.py) and the model is asked to continue that
text twice: for the introduction and for the reasoning. Results from this
provider are therefore "fine-tuned model + template", not raw model output.
"""

import re
from pathlib import Path

from openai import OpenAI

from .base import LLMProvider
from .. import verdict_template
from ..prompt import CONTINUATION_TEMPLATE
from ...schemas import VerdictInput

# mlx_lm.server defaults to greedy decoding (temperature=0.0) with no
# repetition penalty. On this model (LoRA on ~91 highly formulaic real
# verdicts) that combination reliably collapses into repeating a short
# phrase verbatim dozens or hundreds of times (seen in practice: e.g.
# "када је окривљени лишен слободе" ~100x, then after adding only a
# repetition penalty, "Republike Srbije" ~300x instead) — greedy decoding
# has no randomness to escape the loop once it starts, so the penalty alone
# wasn't enough. 0.7 went too far the other way: the model drifted into
# incoherent text, including an unrelated block in Chinese at one point —
# this LoRA (rank 8, ~3 epochs over ~460 chunked examples) doesn't seem
# trained enough to stay on-distribution at that temperature. 0.3 was the
# best of what was tried: no loops, stays in Serbian, coherent structure,
# though still not fully faithful to the input (invents incidental details
# like a date) — a real limitation of this fine-tuning run worth noting as
# such, not something sampling alone fixes. Set here rather than as server
# launch flags so it's visible/tunable in one place close to the problem.
_TEMPERATURE = 0.3
_TOP_P = 0.9
# Re-tuned for the Gemma 3 12B model: the 1.3 used earlier for Qwen (which
# looped) made Gemma misspell names it copies from the input (tested:
# "Марковић" -> "Мариковић" 5x, 0 correct) and skip the closing section.
# 1.0 and 1.1 both kept names intact and finished with the legal-remedy
# notice; 1.1 keeps a little protection against loops.
_REPETITION_PENALTY = 1.1
_REPETITION_CONTEXT_SIZE = 64

# The reasoning ends where the model starts on a part the template provides.
_REASONING_STOPS = [
    "Записничар", "ЗАПИСНИЧАР", "ПОУКА", "Поука о", "Против ове пресуде",
    "О б р а з л о ж е њ е", "<end_of_turn>",
]
# A signature line of the source verdicts ("Судија:", "С У Д И Ј А", "Зто:").
# Many training targets ended with these, so the model writes them; the real
# signature block comes from the template.
_SIGNATURE_LINE = re.compile(
    r"\n[ \t]*(С ?У ?Д ?И ?Ј ?А|Судија|Зто|ЗТО|За тачност)[^\n]{0,60}(?=\n|$)"
)
_REASONING_TOKENS_PER_CALL = 1000
# Real reasoning runs ~8000 tokens; training chunks were 700-1200 tokens.
_REASONING_ROUNDS = 8
# ~500 tokens, the overlap used for the continuation training examples.
_CONTEXT_TAIL_CHARS = 1500


class LocalMLXProvider(LLMProvider):
    provider_name = "local-mlx"
    # Trained on prompts without any example verdicts (see
    # prepare_finetune_data.py), at most 4096 tokens long — so neither the
    # static few-shot set nor RAG examples may be added for this model.
    uses_examples = False

    def __init__(self, model: str, base_url: str, adapter_path: str, intro_adapter_path: str):
        """adapter_path writes the reasoning, intro_adapter_path the
        introduction: two checkpoints of the same training run. The later one
        wrote better-formed introductions, the one with the lowest validation
        loss better reasoning."""
        # A wrong path must fail loudly, not fall back to the base model.
        for path in (adapter_path, intro_adapter_path):
            if not (Path(path) / "adapters.safetensors").exists():
                raise FileNotFoundError(f"No LoRA adapter in {path}")
        self.model = model
        self.adapter_path = adapter_path
        self.intro_adapter_path = intro_adapter_path
        self.client = OpenAI(base_url=base_url, api_key="not-needed")

    def generate_verdict(
        self, data: VerdictInput, system_prompt: str, user_prompt: str
    ) -> str:
        """Fixed-form parts come from verdict_template; the model writes the
        introduction paragraph and the reasoning. Both calls use the same
        prompt shape as the training examples (prepare_finetune_data.py):
        the model's turn starts with the template letterhead (introduction)
        or with the reasoning heading; longer reasoning is continued in new
        calls that carry the tail of the text so far, as CONTINUATION_TEMPLATE."""
        head = verdict_template.letterhead(data)

        introduction, finish = self._complete(
            self._prompt(system_prompt, user_prompt) + head,
            ["П Р Е С У Д", "ПРЕСУД", "<end_of_turn>"], 600,
            adapter=self.intro_adapter_path,
        )
        # Ran on without reaching the operative part, or produced next to nothing.
        if finish == "length" or len(introduction) < 80:
            introduction = verdict_template.default_introduction(data)

        text = (
            head + introduction + "\n\n" + verdict_template.operative_part(data)
            + "\n\n" + verdict_template.REASONING_HEADING + "\n\n"
        )
        heading = verdict_template.REASONING_HEADING + "\n\n"
        reasoning = ""
        finish = "length"
        for round_no in range(_REASONING_ROUNDS):
            if round_no == 0:
                prompt = self._prompt(system_prompt, user_prompt) + heading
            else:
                tail = (heading + reasoning)[-_CONTEXT_TAIL_CHARS:]
                prompt = self._prompt(
                    system_prompt, user_prompt + CONTINUATION_TEMPLATE.format(tail=tail)
                )
            piece, finish = self._complete(
                prompt, _REASONING_STOPS, _REASONING_TOKENS_PER_CALL,
                adapter=self.adapter_path, strip=False,
            )
            reasoning += piece
            if finish != "length":
                break
        signature = _SIGNATURE_LINE.search(reasoning)
        if signature:
            reasoning, finish = reasoning[: signature.start()], "stop"
        reasoning = reasoning.strip()
        if finish == "length":
            # Never end the reasoning mid-sentence without saying so.
            reasoning += " [НЕДОВРШЕНО ОБРАЗЛОЖЕЊЕ]"
        return text + reasoning + "\n\n" + verdict_template.closing(data)

    @staticmethod
    def _prompt(system_prompt: str, user_prompt: str) -> str:
        """Gemma's chat format, up to the start of the model's turn."""
        return (
            f"<start_of_turn>user\n{system_prompt.strip()}\n\n{user_prompt.strip()}"
            "<end_of_turn>\n<start_of_turn>model\n"
        )

    def _complete(
        self, prompt: str, stop: list[str], max_tokens: int, adapter: str, strip: bool = True
    ) -> tuple[str, str]:
        response = self.client.completions.create(
            model=self.model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=_TEMPERATURE,
            top_p=_TOP_P,
            stop=stop,
            extra_body={
                "adapters": adapter,
                "repetition_penalty": _REPETITION_PENALTY,
                "repetition_context_size": _REPETITION_CONTEXT_SIZE,
            },
        )
        choice = response.choices[0]
        text = (choice.text or "").replace("<bos>", "")
        # Depending on the server version the stop string may be included.
        for marker in stop:
            text = text.split(marker)[0]
        return (text.strip() if strip else text), choice.finish_reason

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError("Use generate_verdict: this model needs the case data.")
