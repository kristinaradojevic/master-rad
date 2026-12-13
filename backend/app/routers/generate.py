from fastapi import APIRouter, HTTPException

from ..schemas import GenerateRequest, GenerateResponse, ModelInfo
from ..services.llm.registry import available_models, get_provider
from ..services.prompt import SYSTEM_PROMPT, build_user_prompt, count_static_examples
from ..services.rag import RagUnavailable

router = APIRouter(prefix="/api", tags=["generate"])


@router.get("/models", response_model=list[ModelInfo])
def list_models():
    return available_models()


@router.get("/fixed-examples")
def fixed_examples():
    return {"count": count_static_examples()}


@router.post("/generate", response_model=GenerateResponse)
def generate_verdict(request: GenerateRequest):
    try:
        provider = get_provider(request.model)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown model: {request.model}")

    # Models that don't take example verdicts (the fine-tuned one) get none,
    # whatever the request says.
    uses_examples = getattr(provider, "uses_examples", True)
    use_rag = request.use_rag and uses_examples
    num_examples = request.num_examples if uses_examples else 0

    try:
        user_prompt = build_user_prompt(
            request.input, use_rag=use_rag, num_examples=num_examples
        )
    except RagUnavailable as e:
        raise HTTPException(status_code=400, detail=str(e))

    text = provider.generate_verdict(request.input, SYSTEM_PROMPT, user_prompt)
    return GenerateResponse(model=request.model, text=text, used_rag=use_rag)
