"""Reverse-extract the form fields a judge would have filled in, from real
verdict texts, for the fine-tuning set only (see split_corpus.py).

Real verdicts exist only as full text (ml/data/extracted/*.txt). To build
(input -> verdict) training pairs, an LLM reads each verdict and extracts
the input back out. The narrative fields (indictment, hearing, defence,
evidence, assessment, circumstances, costs) are written to hold everything
the verdict's reasoning relies on, in the same shape as
ml/evaluation/test_cases.json: the model must not be trained to write
reasoning whose facts are missing from its input, or it learns to invent
them.

Verdicts that are not judgments (rulings, orders) are skipped. Each result
is checked for dates and article numbers that don't occur in the source
text; these are printed for inspection.

Requires ml/data/split.json. Writes one JSON file per verdict to
ml/data/structured/, skipping existing files (--force redoes them).

Usage:
    python ml/preprocess/extract_structured_fields.py [--force]
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(REPO_ROOT / "backend" / ".env")

EXTRACTED_DIR = REPO_ROOT / "ml" / "data" / "extracted"
STRUCTURED_DIR = REPO_ROOT / "ml" / "data" / "structured"
SPLIT_FILE = REPO_ROOT / "ml" / "data" / "split.json"
EXTRACTION_MODEL = "gpt-6.1-terra"
# The prompt has to leave room for the target text inside the 4096-token
# training limit (see prepare_finetune_data.py), so this can't grow.
MAX_FACTS_CHARS = 1800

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
zapisničarom Stanom Medić", upiši "Stana Medić", ne "Stanom Medić".

Narativna polja (charge_description, established_facts, sentence) pišu se
ćirilicom i sadrže sve što obrazloženje presude koristi, ništa više:

hearing_info: datum(i) glavnog pretresa; da li je pretres bio javan; ime i
funkcija tužioca; ko je bio prisutan (okrivljeni, branilac, oštećeni,
punomoćnik); članovi veća i da li je odluka doneta jednoglasno; datum
objavljivanja ako se razlikuje od datuma donošenja. Samo ono što presuda
izričito navodi — za ono što ne piše (npr. javnost) ne piši ništa, ni da nije
navedeno. Imena u nominativu.

appeal_deadline i appeal_court: rok za žalbu u danima i sud koji o žalbi
odlučuje, tačno kako piše u pouci o pravnom leku, čak i ako deluje pogrešno.
Prazan string ako presuda to ne navodi.

charge_description: jedna do tri rečenice u obliku "Optužnim predlogom (ili
optužnicom) [tužilaštvo] [broj] od [datum] okrivljenom se stavlja na teret da
je [datum, vreme, mesto i način izvršenja]." — na ćirilici. Ako je akt
izmenjen na pretresu, navedi kada.

established_facts: sažet ali potpun pregled svega na šta se obrazloženje
poziva, ovim redom: stav tužioca; odbrana okrivljenog; izjašnjenje
oštećenog, uključujući o preuzimanju gonjenja; izvedeni dokazi i šta svaki pokazuje (imena svedoka i veštaka);
ocena dokaza i utvrđene činjenice; članovi zakona na koje se sud poziva i
zašto; olakšavajuće i otežavajuće okolnosti. Najviše 1800 znakova.

sentence: cela odluka iz izreke: kazna ili mera (ili od čega se oslobađa i
zašto, odnosno zašto se optužba odbija), sa članom i tačkom zakona ako su
navedeni, uračunavanje pritvora, mere bezbednosti, oduzimanje imovinske
koristi, imovinskopravni zahtev i troškovi postupka sa iznosima."""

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
            "description": "Opis optužbe: tužilaštvo, broj i datum akta, činjenični opis dela",
        },
        "established_facts": {
            "type": "string",
            "description": "Sve na šta se obrazloženje poziva: pretres, odbrana, dokazi, ocena, članovi, okolnosti",
        },
        "hearing_info": {
            "type": "string",
            "description": "Glavni pretres i učesnici: datum, javnost, tužilac, prisutni, veće",
        },
        "appeal_deadline": {"type": "string", "enum": ["8", "15", ""]},
        "appeal_court": {"type": "string", "enum": ["Виши суд", "Апелациони суд", ""]},
        "decision_type": {
            "type": "string",
            "enum": ["осуђујућа", "ослобађајућа", "одбијајућа"],
        },
        "sentence": {
            "type": "string",
            "description": "Cela odluka iz izreke: kazna/mera ili razlog oslobađanja/odbijanja, imovinskopravni zahtev, troškovi",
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
        "hearing_info",
        "appeal_deadline",
        "appeal_court",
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


def _is_judgment(text: str) -> bool:
    """False for rulings and orders: only a judgment pronounces "П Р Е С У Д У"
    (the same test prepare_finetune_data.py applies)."""
    return re.search(r"П\s*Р\s*Е\s*С\s*У\s*Д\s*У", text) is not None


def _unsupported(value: str, source: str) -> list[str]:
    """Dates and cited article numbers in `value` that the source lacks."""
    flat = re.sub(r"\s+", "", source)
    found = []
    for day, month, year in re.findall(r"\b(\d{1,2})\.\s?(\d{1,2})\.\s?(\d{4})", value):
        if not re.search(rf"0?{int(day)}\.0?{int(month)}\.{year}", flat) and year not in flat:
            found.append(f"{day}.{month}.{year}")
    for article in re.findall(r"(?:чл\.|члана?|чланом)\s*(\d+[а-я]?)", value):
        if not re.search(rf"(?<!\d){article}(?!\d)", source):
            found.append(f"чл. {article}")
    return found


def main():
    force = "--force" in sys.argv

    if not SPLIT_FILE.exists():
        sys.exit(f"{SPLIT_FILE} not found — run split_corpus.py first.")
    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    finetune_files = split["finetune"]

    STRUCTURED_DIR.mkdir(parents=True, exist_ok=True)
    client = OpenAI()  # reads OPENAI_API_KEY from the environment
    failed = []
    not_judgments = []
    todo = []
    skipped = 0
    for name in finetune_files:
        if (STRUCTURED_DIR / (Path(name).stem + ".json")).exists() and not force:
            skipped += 1
        else:
            todo.append(name)

    def process(name: str) -> tuple[str, str, str]:
        out_path = STRUCTURED_DIR / (Path(name).stem + ".json")
        try:
            text = (EXTRACTED_DIR / name).read_text(encoding="utf-8")
            if not _is_judgment(text):
                return name, "not_judgment", "NOT A JUDGMENT, skipped"
            fields = _extract_one(client, text)
            for key in _HOMOGLYPH_FIELDS:
                fields[key] = _fix_homoglyphs(fields[key])
            from_filename = _case_number_from_filename(name)
            if from_filename:
                fields["case_number"] = from_filename
            out_path.write_text(json.dumps(fields, ensure_ascii=False, indent=2), encoding="utf-8")
            odd = _unsupported(
                " ".join(
                    fields[k]
                    for k in ("hearing_info", "charge_description", "established_facts", "sentence")
                ),
                text,
            )
            note = f" | not found in source: {', '.join(odd)}" if odd else ""
            return name, "ok", f"facts {len(fields['established_facts'])} chars{note}"
        except Exception as e:
            return name, "failed", f"FAILED ({e})"

    # One call takes ~25 s; a few in parallel.
    with ThreadPoolExecutor(max_workers=6) as pool:
        for name, status, message in pool.map(process, todo):
            print(f"{name[:60]}: {message}", flush=True)
            if status == "failed":
                failed.append(name)
            elif status == "not_judgment":
                not_judgments.append(name)

    done = len(finetune_files) - len(failed) - skipped - len(not_judgments)
    print(f"\n{done} extracted, {skipped} skipped (already done), {len(not_judgments)} not judgments")
    if failed:
        print(f"{len(failed)} file(s) failed to extract:")
        for name in failed:
            print(f"  - {name}")


if __name__ == "__main__":
    main()
