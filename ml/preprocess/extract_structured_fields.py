"""Reverse-extract structured VerdictInput-like fields from real verdict
texts, for the fine-tuning set only (see split_corpus.py).

Real verdicts exist only as full text (ml/data/extracted/*.txt) — there's no
record of the structured facts a judge would have typed into the form. To
build (input -> full verdict) training pairs for fine-tuning, an LLM reads
each verdict and extracts the fields back out. This introduces some
extraction noise, but is the only way to get pairs at all without manually
re-keying ~90 verdicts.

Requires ml/data/split.json (run split_corpus.py first). Writes one JSON
file per verdict to ml/data/structured/, skipping files already extracted
so a failed or interrupted run can be resumed cheaply — pass --force to
redo everything.

Usage:
    python ml/preprocess/extract_structured_fields.py [--force]
"""

import json
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(REPO_ROOT / "backend" / ".env")

EXTRACTED_DIR = REPO_ROOT / "ml" / "data" / "extracted"
STRUCTURED_DIR = REPO_ROOT / "ml" / "data" / "structured"
SPLIT_FILE = REPO_ROOT / "ml" / "data" / "split.json"
EXTRACTION_MODEL = "gpt-4o-mini"

EXTRACTION_SYSTEM_PROMPT = """\
Iz teksta srpske krivične presude izvuci tražena polja u JSON formatu.
Koristi isključivo podatke koji su izričito navedeni u tekstu — ne izmišljaj
i ne dopunjuj ništa. Ako neko polje zaista nije navedeno u presudi (osim
defendant_additional_info i defense_attorney_name, koja smeju biti prazan
string), upiši najbolju razumnu vrednost izvedenu iz konteksta presude,
nikad izmišljenu osobu ili događaj.

Ova presuda je napisana ćirilicom. Sve tekstualne vrednosti u JSON-u upiši
TAKOĐE ćirilicom, tačno onako kako se pojavljuju u tekstu — ne prevodi ih na
latinicu (npr. "Светлана Томић-Јокић", ne "Svetlana Tomić-Jokić").

Sva lična imena (sudija, zapisničar, okrivljeni, branilac) upiši u
NOMINATIVU (osnovni oblik imena i prezimena), bez obzira na gramatički
padež u kom se ime pojavljuje u rečenici — npr. ako tekst kaže "sa
zapisničarom Stanom Medić", upiši "Stana Medić", ne "Stanom Medić"."""

VERDICT_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "court_name": {"type": "string", "description": "Naziv suda, npr. 'Osnovni sud u Novom Sadu'"},
        "case_number": {
            "type": "string",
            "description": (
                "Broj predmeta SUDA, obično na samom početku dokumenta (npr. "
                "'K 45/2026' ili 'K.213/23'). NIJE isto što i broj iz optužnog "
                "predloga/akta tužilaštva, koji često ima oznaku 'KT' (npr. "
                "'KT 58/23') i pominje se tek u tekstu uvoda — taj broj ne uzimaj."
            ),
        },
        "judge_name": {"type": "string", "description": "Ime i prezime sudije koji je izrekao presudu"},
        "court_reporter_name": {"type": "string", "description": "Ime i prezime zapisničara"},
        "verdict_date": {
            "type": "string",
            "description": "Datum donošenja presude u ISO obliku YYYY-MM-DD",
        },
        "defendant_name": {"type": "string", "description": "Ime i prezime okrivljenog"},
        "defendant_jmbg": {
            "type": "string",
            "description": "JMBG okrivljenog, tačno 13 cifara, bez razmaka i crtica",
        },
        "defendant_residence": {"type": "string", "description": "Prebivalište okrivljenog"},
        "defense_attorney_name": {
            "type": "string",
            "description": (
                "Ime i prezime branioca (advokata) okrivljenog, ako ga presuda pominje "
                "(npr. 'kog brani ... advokat iz ...'), inače prazan string ako se "
                "okrivljeni brani sam"
            ),
        },
        "defendant_additional_info": {
            "type": "string",
            "description": (
                "SVI dodatni lični podaci o okrivljenom pomenuti u uvodnom delu "
                "presude, spojeni u jedan tekst — ne samo jedna ili dve stavke. "
                "Uključi (kad su navedeni): nadimak, imena roditelja, mesto i "
                "datum rođenja, državljanstvo, maternji jezik, zanimanje, stepen "
                "obrazovanja, bračno stanje, da li ima decu, imovinsko stanje "
                "(nepokretnosti, vozila i sl.), raniju osuđivanost, da li se "
                "protiv njega vodi drugi postupak, i da li se brani sa slobode "
                "ili je u pritvoru. Prazan string samo ako baš ništa od ovoga "
                "nije navedeno."
            ),
        },
        "criminal_offense": {
            "type": "string",
            "description": "Krivično delo i zakonska kvalifikacija, npr. 'čl. 246a st. 1 KZ'",
        },
        "charge_description": {
            "type": "string",
            "description": "Činjenični opis dela iz optužnog akta, kako je naveden u presudi",
        },
        "established_facts": {
            "type": "string",
            "description": "Utvrđeno činjenično stanje i ocena dokaza iz obrazloženja presude",
        },
        "decision_type": {
            "type": "string",
            "enum": ["осуђујућа", "ослобађајућа", "одбијајућа"],
        },
        "sentence": {
            "type": "string",
            "description": "Izrečena kazna/mera, ili obrazloženje oslobađanja/odbijanja",
        },
    },
    "required": [
        "court_name",
        "case_number",
        "judge_name",
        "court_reporter_name",
        "verdict_date",
        "defendant_name",
        "defendant_jmbg",
        "defendant_residence",
        "defense_attorney_name",
        "defendant_additional_info",
        "criminal_offense",
        "charge_description",
        "established_facts",
        "decision_type",
        "sentence",
    ],
    "additionalProperties": False,
}


# The court's own case number (as opposed to the prosecutor's KT reference,
# which the running text almost always states instead) often isn't printed
# anywhere in a verdict's body at all — in that one real example checked,
# only "КТ.58/23" (the prosecutor's number) appears in the text, never the
# court's own "К 213/23". But the filename reliably starts with it (111/114
# files in this corpus, checked directly) — the court's own filing
# convention — so it's parsed from there instead of trusting the LLM to
# find a number that frequently isn't in the text to begin with.
_FILENAME_CASE_NUMBER = re.compile(r"^К[\s.]*(\d+)[\s\-]+(\d{2,4})\b")


def _case_number_from_filename(name: str) -> str | None:
    m = _FILENAME_CASE_NUMBER.match(name)
    if not m:
        return None
    number, year = m.groups()
    return f"К {number}/{year[-2:]}"


# Despite the explicit Cyrillic-only instruction above, the model still
# occasionally slips in a visually-identical Latin letter inside an
# otherwise-Cyrillic word (seen in practice: "Станa Медић" and "ЂУРA" —
# the final letter is Latin 'a'/'A', not Cyrillic 'а'/'А'; invisible to the
# eye, a real Unicode mismatch). Not reliably fixable by asking the model
# more firmly — it's a tokenizer-level quirk — so swap known look-alikes
# back deterministically wherever they sit inside a Cyrillic word.
_LATIN_TO_CYRILLIC_LOOKALIKE = str.maketrans(
    "aAeEoOpPcCxXyHKMTBJj", "аАеЕоОрРсСхХуНКМТВЈј"
)
_CYRILLIC_RANGE = re.compile(r"[А-Яа-яЂђЈјЉљЊњЋћЧчЏџШш]")


def _fix_homoglyphs(value: str) -> str:
    if not _CYRILLIC_RANGE.search(value):
        return value  # genuinely non-Cyrillic (e.g. empty) — leave as is
    return value.translate(_LATIN_TO_CYRILLIC_LOOKALIKE)


# Only short identity-type fields — never the free-text narrative ones
# (established_facts, charge_description, sentence, defendant_additional_info).
# Those legitimately contain real Latin content the homoglyph fix must not
# touch (foreign brand names, VIN numbers, license plates — e.g. a car
# described as "BMW" "330D" with chassis number "WBAAL91030FS10018" got
# mangled into "ВМW"/"WВААL91030FS10018" when the fix was first applied to
# every field; confirmed the raw extraction itself was already correct
# there, only this post-processing step broke it).
_HOMOGLYPH_FIELDS = [
    "court_name",
    "case_number",
    "judge_name",
    "court_reporter_name",
    "defendant_name",
    "defendant_residence",
    "defense_attorney_name",
]


def _extract_one(client: OpenAI, text: str) -> dict:
    response = client.chat.completions.create(
        model=EXTRACTION_MODEL,
        messages=[
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "verdict_input", "schema": VERDICT_INPUT_SCHEMA, "strict": True},
        },
    )
    return json.loads(response.choices[0].message.content)


def main():
    force = "--force" in sys.argv

    if not SPLIT_FILE.exists():
        sys.exit(f"{SPLIT_FILE} not found — run split_corpus.py first.")
    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    finetune_files = split["finetune"]

    STRUCTURED_DIR.mkdir(parents=True, exist_ok=True)
    client = OpenAI()  # reads OPENAI_API_KEY from the environment
    failed = []
    skipped = 0

    for name in finetune_files:
        out_path = STRUCTURED_DIR / (Path(name).stem + ".json")
        if out_path.exists() and not force:
            skipped += 1
            continue
        try:
            text = (EXTRACTED_DIR / name).read_text(encoding="utf-8")
            fields = _extract_one(client, text)
            for key in _HOMOGLYPH_FIELDS:
                fields[key] = _fix_homoglyphs(fields[key])
            from_filename = _case_number_from_filename(name)
            if from_filename:
                fields["case_number"] = from_filename
            out_path.write_text(json.dumps(fields, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{name} -> {out_path.name}")
        except Exception as e:
            print(f"FAILED: {name} ({e})")
            failed.append(name)

    print(f"\n{len(finetune_files) - len(failed) - skipped} extracted, {skipped} skipped (already done)")
    if failed:
        print(f"{len(failed)} file(s) failed to extract:")
        for name in failed:
            print(f"  - {name}")


if __name__ == "__main__":
    main()
