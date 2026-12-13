"""The parts of a verdict whose form is fixed by the Criminal Procedure Code
(ZKP), assembled from the judge's input instead of being left to a model:

- letterhead and "У ИМЕ НАРОДА" (art. 428(2): the introduction)
- the operative part, "изрека" (art. 428(3)-(5) and 424: personal data, the
  decision, description and legal name of the offence, the sentence/costs)
- signatures of the judge and the court reporter (art. 427(4))
- the legal-remedy notice

Used for the locally fine-tuned model (see llm/local_mlx_provider.py), which
writes only the introduction paragraph and the reasoning. Everything here
repeats what the judge typed; nothing is inferred beyond grammatical gender.
Article numbers checked against the consolidated ZKP text up to Sl. glasnik
RS 55/14 — verify against the version in force.
"""

import re

from ..schemas import VerdictInput
from .prompt import _format_serbian_date

REASONING_HEADING = "О б р а з л о ж е њ е"


def _is_female(jmbg: str) -> bool:
    # Digits 10-12 of a JMBG are 500-999 for women.
    return len(jmbg) == 13 and jmbg[9:12].isdigit() and int(jmbg[9:12]) >= 500


def _sentence_end(text: str) -> str:
    return text.strip().rstrip(".,;") + "."


def letterhead(data: VerdictInput) -> str:
    date = _format_serbian_date(data.verdict_date).rstrip(".")
    return (
        "РЕПУБЛИКА СРБИЈА\n"
        f"{data.court_name.upper()}\n"
        f"{data.case_number}\n"
        f"{date}. године\n\n"
        "У ИМЕ НАРОДА\n\n"
    )


def default_introduction(data: VerdictInput) -> str:
    """Used only if the model's own introduction can't be used."""
    attorney = (
        f", кога брани {data.defense_attorney_name}" if data.defense_attorney_name else ""
    )
    date = _format_serbian_date(data.verdict_date).rstrip(".")
    return (
        f"{data.court_name}, судија {data.judge_name}, уз учешће записничара "
        f"{data.court_reporter_name}, у кривичном поступку против окривљеног "
        f"{data.defendant_name}{attorney}, за {data.criminal_offense}, "
        f"донео је дана {date}. године"
    )


def offence_description(charge: str) -> str:
    """The act itself, without the "the defendant is charged that he ..."
    framing of the indictment. Falls back to the whole text."""
    match = re.search(r"на\s+терет\s+да\s+је\s+|терети\s+да\s+је\s+", charge)
    text = charge[match.end():] if match else charge
    text = text.strip().rstrip(".,;")
    if re.match(r"\d", text):
        text = "дана " + text
    return text + ","


def _split_sentences(text: str) -> list[str]:
    return re.split(r"(?<=[а-яђјљњћџ)]\.)\s+(?=[А-ЯЂЈЉЊЋЏ])", text.strip())


def operative_part(data: VerdictInput) -> str:
    female = _is_female(data.defendant_jmbg)
    accused = "Окривљена" if female else "Окривљени"
    committed = "извршила" if female else "извршио"
    defendant = (
        f"{accused} {data.defendant_name}, ЈМБГ: {data.defendant_jmbg}, "
        f"пребивалиште: {_sentence_end(data.defendant_residence)} "
        f"{_sentence_end(data.defendant_additional_info)}"
    )
    offence = re.sub(r"^\s*кривично\s+дело\s+", "", data.criminal_offense, flags=re.I)
    offence = offence.strip().rstrip(".,;")
    description = offence_description(data.charge_description)
    parts = ["П Р Е С У Д У", defendant]

    if data.decision_type == "осуђујућа":
        sentence = re.sub(
            r"^\s*окривљен\w*\s+се\s+осуђује\s+", "", data.sentence, flags=re.I
        )
        parts += [
            "КРИВА ЈЕ" if female else "КРИВ ЈЕ",
            "што је:",
            description,
            f"чиме је {committed} кривично дело {offence}.",
            "Суд је зато, применом наведених законских одредаба, окривљену"
            if female
            else "Суд зато, применом наведених законских одредаба, окривљеног",
            "ОСУЂУЈЕ",
            _sentence_end(sentence),
        ]
    else:
        acquittal = data.decision_type == "ослобађајућа"
        # Reasons belong in the reasoning; what is left of the judge's text
        # (typically the costs decision) belongs here.
        rest = [
            s for s in _split_sentences(data.sentence)
            if not re.match(r"(окривљен\w*\s+се\s+ослобађа|оптужба\s+се\s+одбија)", s, re.I)
        ]
        parts += [
            "На основу члана "
            + ("423" if acquittal else "422")
            + " Законика о кривичном поступку",
            "ОСЛОБАЂА СЕ ОД ОПТУЖБЕ" if acquittal else "ОДБИЈА СЕ ОПТУЖБА",
            "да је:",
            description,
            f"чиме би {committed} кривично дело {offence}.",
        ]
        if rest:
            parts.append(_sentence_end(" ".join(rest)))
    return "\n\n".join(parts)


def closing(data: VerdictInput) -> str:
    """Signature lines and the legal-remedy notice."""
    days = {"8": "8 (осам)", "15": "15 (петнаест)"}[data.appeal_deadline]
    court = {"Виши суд": "Вишем суду", "Апелациони суд": "Апелационом суду"}[data.appeal_court]
    return (
        "Записничар                              Судија\n"
        f"{data.court_reporter_name}                              {data.judge_name}\n\n"
        "ПОУКА О ПРАВНОМ ЛЕКУ:\n"
        f"Против ове пресуде дозвољена је жалба у року од {days} дана од дана "
        f"достављања преписа пресуде. Жалба се подноси {court}, а путем овог суда."
    )
