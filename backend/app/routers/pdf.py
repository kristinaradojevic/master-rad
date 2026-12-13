from urllib.parse import quote

from fastapi import APIRouter, Response

from ..schemas import PdfRequest
from ..services.pdf import render_verdict_pdf

router = APIRouter(prefix="/api", tags=["pdf"])


@router.post("/pdf")
def download_pdf(request: PdfRequest):
    pdf_bytes = render_verdict_pdf(request.input, request.verdict_text)
    filename = f"presuda_{request.input.case_number.replace('/', '-').replace(' ', '_')}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        # HTTP headers are Latin-1 only and case numbers are Cyrillic ("К 45"),
        # so the real name goes in the UTF-8 form, with a plain fallback.
        headers={
            "Content-Disposition": (
                'attachment; filename="presuda.pdf"; '
                f"filename*=UTF-8''{quote(filename)}"
            )
        },
    )
