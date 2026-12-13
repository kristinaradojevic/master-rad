"""Prompt building for verdict generation.

This is where most of the experimentation for the thesis will happen:
system prompt wording, and few-shot examples from real verdicts — either a
static hand-picked set, or retrieved by embedding similarity (RAG, see
services/rag.py), selectable per request via GenerateRequest.use_rag.
"""

from datetime import date
from pathlib import Path

from . import rag
from ..schemas import VerdictInput

SYSTEM_PROMPT = """\
Ти си искусан судија у Републици Србији који саставља пресуде у кривичном поступку.
Пишеш ИСКЉУЧИВО на српском језику, ћириличним писмом, формалним правним стилом
који се користи у српским судовима. Никада не користи латиницу, ни речи,
наставке, падеже или правопис других језика (нпр. руског, македонског) — ако
ниси сигур/на како се нека реч пише на српском, користи једноставнију, сигурно
исправну формулацију.

Пресуда мора да садржи следеће делове, овим редоследом:
1. Увод (назив суда, судија, подаци о окривљеном, кривично дело, датум)
2. ИЗРЕКУ (осуђујућа/ослобађајућа/одбијајућа одлука, јасно и прецизно формулисана,
   укључујући изречену казну или меру ако је осуђујућа)
3. Образложење (ток поступка, утврђено чињенично стање, оцена доказа,
   правна квалификација дела, разлози за одлуку о казни или ослобађању)
4. Поуку о правном леку

Користи искључиво податке које ти је судија доставио. Не измишљај чињенице,
имена, датуме ни износе који нису наведени. Ако неки податак недостаје,
означи место са [НЕДОСТАЈЕ ПОДАТАК].

Додатна правила:
- Утврђено чињенично стање и оцену доказа преформулиши правничким језиком;
  не преписуј дословно текст који је судија унео.
- У изреци опиши дело (време, место, начин извршења), а код ослобађајуће
  пресуде наведи од које се оптужбе окривљени ослобађа.
- Не наводи личне податке окривљеног (школа, брачно стање, имовно стање,
  ранија осуђиваност) нити олакшавајуће и отежавајуће околности, сведоке и
  доказе који нису наведени у достављеним подацима.
- Не наводи чланове закона осим оних који су достављени и оних који
  неопходно следе из врсте одлуке.
- Поука о правном леку: наведи тачно онај рок за жалбу и онај суд који су
  достављени у подацима.
"""

# Shared between ml/preprocess/prepare_finetune_data.py (training) and
# llm/local_mlx_provider.py (serving) — the locally fine-tuned model's
# training data splits long verdicts into chunks using this exact
# continuation prompt, so generation has to request continuations the same
# way to match what the model actually learned. Keep the wording identical
# in both places.
CONTINUATION_TEMPLATE = """

Пресуда је делимично написана. Ово је крај текста који је већ написан:

{tail}

[Настави тачно од овог места. Не понављај претходни текст.]"""

# Up to a few hand-reviewed real verdicts used as few-shot style examples.
# Loaded from disk (never hardcoded here) so real verdict text never ends up
# committed to git — see ml/data/fewshot/ (git-ignored) and the README
# section on working with real verdicts.
_FEWSHOT_DIR = Path(__file__).resolve().parents[3] / "ml" / "data" / "fewshot"
DEFAULT_NUM_EXAMPLES = 3


def _load_static_fewshot_examples(k: int) -> list[str]:
    if not _FEWSHOT_DIR.exists():
        return []
    files = sorted(_FEWSHOT_DIR.glob("*.txt"))[:k]
    return [f.read_text(encoding="utf-8") for f in files]


def count_static_examples() -> int:
    """How many verdicts the fixed few-shot set currently holds."""
    return len(list(_FEWSHOT_DIR.glob("*.txt"))) if _FEWSHOT_DIR.exists() else 0


def _format_serbian_date(value: str) -> str:
    """The frontend's date picker submits ISO 'YYYY-MM-DD'; verdicts are
    written in the Serbian 'DD.MM.GGGG.' style. Values not in ISO form
    (e.g. hand-typed dates from older callers) pass through unchanged."""
    try:
        d = date.fromisoformat(value)
    except ValueError:
        return value
    return f"{d.day:02d}.{d.month:02d}.{d.year}."


def build_user_prompt(
    data: VerdictInput, use_rag: bool = False, num_examples: int = DEFAULT_NUM_EXAMPLES
) -> str:
    additional_info_line = (
        f"Додатни подаци о окривљеном: {data.defendant_additional_info}\n"
        if data.defendant_additional_info
        else ""
    )
    defense_attorney_line = (
        f"Бранилац: {data.defense_attorney_name}\n"
        if data.defense_attorney_name
        else "Бранилац: окривљени се брани сам — не наводи браниоца нити измишљај име адвоката.\n"
    )
    # Always filled in the app; a few old verdicts in the fine-tuning data
    # don't state one of them.
    appeal_lines = ""
    if data.appeal_deadline:
        appeal_lines += f"Рок за жалбу: {data.appeal_deadline} дана\n"
    if data.appeal_court:
        appeal_lines += f"О жалби одлучује: {data.appeal_court}\n"
    examples = (
        rag.retrieve_similar(data, k=num_examples)
        if use_rag
        else _load_static_fewshot_examples(num_examples)
    )
    examples_block = ""
    if examples:
        joined = "\n\n---\n\n".join(examples)
        examples_block = f"""\
Примери стварних пресуда (користи их само као узор за стил, структуру и
формални језик — не за чињенице). Помињи само особе и улоге (нпр. судије
поротнике, записничара) које су изричито наведене у подацима испод; не
измишљај додатне особе да би пратио структуру примера:

{joined}

---

"""

    return f"""\
{examples_block}Састави пресуду на основу следећих података:

Суд: {data.court_name}
Број предмета: {data.case_number}
Судија: {data.judge_name}
Записничар: {data.court_reporter_name}
Датум доношења пресуде: {_format_serbian_date(data.verdict_date)}
Окривљени: {data.defendant_name}
ЈМБГ: {data.defendant_jmbg}
Пребивалиште: {data.defendant_residence}
{defense_attorney_line}{additional_info_line}Кривично дело: {data.criminal_offense}

Главни претрес и учесници:
{data.hearing_info}

Опис дела из оптужног акта:
{data.charge_description}

Утврђено чињенично стање:
{data.established_facts}

Врста одлуке: {data.decision_type}

Казна/мера или образложење одлуке:
{data.sentence}

{appeal_lines}"""
