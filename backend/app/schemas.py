"""Pydantic schemas shared by the API.

VerdictInput holds the structured data the judge enters in the UI.
The exact set of sections is still being decided — extend this model
as the requirements become clear; the prompt builder and the PDF
template read from it.
"""

from pydantic import BaseModel, Field


class VerdictInput(BaseModel):
    court_name: str = Field(..., description="Naziv suda, npr. 'Osnovni sud u Novom Sadu'")
    case_number: str = Field(..., description="Broj predmeta, npr. 'K 45/2026'")
    judge_name: str = Field(..., description="Ime i prezime sudije")
    court_reporter_name: str = Field(..., description="Ime i prezime zapisničara")
    verdict_date: str = Field(..., description="Datum donošenja presude")
    defendant_name: str = Field(..., description="Ime i prezime okrivljenog")
    defendant_jmbg: str = Field(
        ..., pattern=r"^\d{13}$", description="JMBG okrivljenog (13 cifara)"
    )
    defendant_residence: str = Field(..., description="Prebivalište okrivljenog")
    defense_attorney_name: str = Field(
        default="",
        description=(
            "Ime i prezime branioca (advokata) okrivljenog, ili prazan string ako se "
            "okrivljeni brani sam"
        ),
    )
    defendant_additional_info: str = Field(
        default="",
        description=(
            "Dodatni lični podaci o okrivljenom (npr. zanimanje, mesto rođenja, "
            "porodično stanje, ranija osuđivanost) — po potrebi"
        ),
    )
    criminal_offense: str = Field(
        ..., description="Krivično delo i zakonska kvalifikacija, npr. 'čl. 246a st. 1 KZ'"
    )
    charge_description: str = Field(..., description="Činjenični opis dela iz optužnog akta")
    established_facts: str = Field(..., description="Utvrđeno činjenično stanje i ocena dokaza")
    decision_type: str = Field(
        ..., description="Vrsta odluke: 'осуђујућа', 'ослобађајућа' ili 'одбијајућа'"
    )
    sentence: str = Field(
        ..., description="Izrečena kazna/mera, ili obrazloženje oslobađanja/odbijanja"
    )


class GenerateRequest(BaseModel):
    input: VerdictInput
    model: str = Field(..., description="Model key from /api/models")
    use_rag: bool = Field(
        default=False,
        description=(
            "If true, pick few-shot examples by embedding similarity to this case "
            "instead of the static example set — requires ml/data/embeddings.json."
        ),
    )
    num_examples: int = Field(
        default=3, ge=1, le=10, description="How many few-shot verdict examples to include."
    )


class GenerateResponse(BaseModel):
    model: str
    text: str
    used_rag: bool


class ModelInfo(BaseModel):
    key: str
    provider: str
    label: str


class PdfRequest(BaseModel):
    input: VerdictInput
    # The generated (and possibly judge-edited) verdict body text.
    verdict_text: str
