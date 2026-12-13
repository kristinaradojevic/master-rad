"""Pydantic schemas shared by the API.

VerdictInput holds the structured data the judge enters in the UI.
The exact set of sections is still being decided — extend this model
as the requirements become clear; the prompt builder and the PDF
template read from it.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class VerdictInput(BaseModel):
    # Every field except the defense attorney is mandatory and may not be
    # blank: a model asked to write a verdict with data missing tends to
    # invent it.
    model_config = ConfigDict(str_strip_whitespace=True)

    court_name: str = Field(..., min_length=1, description="Naziv suda, npr. 'Osnovni sud u Novom Sadu'")
    case_number: str = Field(..., min_length=1, description="Broj predmeta, npr. 'K 45/2026'")
    judge_name: str = Field(..., min_length=1, description="Ime i prezime sudije")
    court_reporter_name: str = Field(..., min_length=1, description="Ime i prezime zapisničara")
    verdict_date: str = Field(..., min_length=1, description="Datum donošenja presude")
    defendant_name: str = Field(..., min_length=1, description="Ime i prezime okrivljenog")
    defendant_jmbg: str = Field(
        ..., pattern=r"^\d{13}$", description="JMBG okrivljenog (13 cifara)"
    )
    defendant_residence: str = Field(..., min_length=1, description="Prebivalište okrivljenog")
    defense_attorney_name: str = Field(
        default="",
        description=(
            "Ime i prezime branioca (advokata) okrivljenog, ili prazan string ako se "
            "okrivljeni brani sam"
        ),
    )
    defendant_additional_info: str = Field(
        ...,
        min_length=1,
        description=(
            "Dodatni lični podaci o okrivljenom (npr. zanimanje, mesto rođenja, "
            "porodično stanje, ranija osuđivanost)"
        ),
    )
    criminal_offense: str = Field(
        ..., min_length=1, description="Krivično delo i zakonska kvalifikacija, npr. 'čl. 246a st. 1 KZ'"
    )
    charge_description: str = Field(..., min_length=1, description="Činjenični opis dela iz optužnog akta")
    established_facts: str = Field(..., min_length=1, description="Utvrđeno činjenično stanje i ocena dokaza")
    hearing_info: str = Field(
        ...,
        min_length=1,
        description=(
            "Glavni pretres i učesnici: datum, da li je bio javan, tužilac, ko je "
            "bio prisutan, članovi veća i način glasanja"
        ),
    )
    decision_type: str = Field(
        ..., min_length=1, description="Vrsta odluke: 'осуђујућа', 'ослобађајућа' ili 'одбијајућа'"
    )
    sentence: str = Field(
        ..., min_length=1, description="Izrečena kazna/mera, ili obrazloženje oslobađanja/odbijanja"
    )
    # Legal-remedy notice: chosen by the judge, never inferred by the app.
    appeal_deadline: Literal["8", "15"] = Field(..., description="Rok za žalbu u danima")
    appeal_court: Literal["Виши суд", "Апелациони суд"] = Field(
        ..., description="Sud koji odlučuje o žalbi"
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
        default=3,
        ge=0,
        le=10,
        description="How many few-shot verdict examples to include; 0 means none.",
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
