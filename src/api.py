import io
import tempfile
from threading import BoundedSemaphore
from src.experimental_inference import get_service, get_manual_service
from src.profile_confirmation import ConfirmProfile, issue_proposal, confirm_profile

from pathlib import Path

from PIL import Image, UnidentifiedImageError

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException
)

from fastapi.middleware.cors import CORSMiddleware

from src.outfit_engine import OutfitRequest, OutfitResponse, generate_outfits
from src.feedback import FeedbackRequest, FeedbackReceipt, store_feedback
from src.pipeline import analyze_image
from fastapi import Depends
from src.product_matcher import (
    CatalogueResponse, MatchResponse, MatchRequest, ProductFilters,
    load_catalogue, filter_products, match_products,
)



BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "final"
    / "skin_tone_model.joblib"
)

MAX_FILE_SIZE = 10 * 1024 * 1024

MAX_PIXELS = 20_000_000
ANALYSIS_CAPACITY = BoundedSemaphore(2)

ALLOWED_FORMATS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp"
}


app = FastAPI(
    title="Match Me! API — Skin AI",
    description="Match Me! consumer prototype, powered by the Skin AI academic technical project. Your colours. Your style. Your match. Provisional name pending trademark and domain clearance.",
    version="1.0.0"
)


# Allow the local React development server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)


@app.get("/")
def root():

    return {
        "application": "Match Me!",
        "technical_project": "Skin AI",
        "status": "running"
    }


@app.get("/api/health")
def health():

    return {
        "status": "healthy",
        "model_file_available": MODEL_PATH.is_file(),
        "manual_mode_available": True,
        "experimental_model": get_service().status()
    }


@app.post("/api/analyze")
def analyze(
    image: UploadFile = File(...),
    mst: int | None = Form(None),
    undertone: str | None = Form(None),
    visualize: bool = Form(False),
    analysis_mode: str = Form("legacy")
):

    if analysis_mode not in ('legacy','manual','experimental'):
        raise HTTPException(status_code=400, detail='Unknown analysis mode.')
    if analysis_mode == 'manual' and mst is None:
        raise HTTPException(status_code=400, detail='Select an MST level for manual analysis.')
    if analysis_mode == 'experimental' and mst is not None:
        raise HTTPException(status_code=400, detail='Experimental analysis proposes MST; use profile confirmation to correct it.')
    if analysis_mode == 'experimental':
        status=get_service().status()
        if not status['available']:
            raise HTTPException(status_code=503, detail=status['reason'])
    if mst is not None and not 1 <= mst <= 10:

        raise HTTPException(
            status_code=400,
            detail="MST level must be between 1 and 10."
        )

    if undertone not in [
        None, "warm", "cool", "neutral", "unknown"
    ]:

        raise HTTPException(
            status_code=400,
            detail="Invalid undertone."
        )

    if analysis_mode != "experimental" and mst is None and not MODEL_PATH.is_file():

        raise HTTPException(
            status_code=503,
            detail=(
                "Trained model unavailable. "
                "Please select an MST level manually."
            )
        )

    # Read at most the allowed size plus one byte
    raw = image.file.read(MAX_FILE_SIZE + 1)

    if len(raw) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 10 MB limit."
        )

    # Validate actual image format and dimensions
    try:

        with Image.open(io.BytesIO(raw)) as img:

            image_format = img.format

            if image_format not in ALLOWED_FORMATS:
                raise ValueError("Unsupported image format.")

            if img.width * img.height > MAX_PIXELS:
                raise ValueError("Image dimensions are too large.")

            img.verify()

    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        ValueError
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid, oversized or unsupported image."
        )

    if not ANALYSIS_CAPACITY.acquire(blocking=False):
        raise HTTPException(status_code=429,detail='Analysis capacity reached. Please retry shortly.')
    try:
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/('upload'+ALLOWED_FORMATS[image_format])
            path.write_bytes(raw)
            if analysis_mode=='experimental':
                result=get_service().analyze(path,visualize)
            elif analysis_mode=='manual':
                result=get_manual_service().analyze(path,visualize,mst,undertone)
            else:
                # Backward-compatible original contract for existing clients.
                result=analyze_image(image_path=path,model_path=MODEL_PATH if mst is None else None,
                    manual_mst=mst,manual_undertone=undertone,visualize=visualize)
    finally:
        ANALYSIS_CAPACITY.release()

    if not result["success"]:

        raise HTTPException(
            status_code={"busy":429,"timeout":504,"model_unavailable":503,"inference_failure":503}.get(result.get("error_code"),422),
            detail=result["error"]
        )

    result["proposal_token"]=issue_proposal(result)
    return result


@app.post("/api/profile/confirm")
def confirm(request: ConfirmProfile):
    try: return confirm_profile(request)
    except ValueError as error: raise HTTPException(status_code=422,detail=str(error))

# Catalogue matching is independent of image analysis and model availability.


def catalogue_or_error():
    try:
        return load_catalogue()
    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(status_code=503, detail="Demonstration catalogue is temporarily unavailable.")


@app.get("/api/products", response_model=CatalogueResponse)
def products(filters: ProductFilters = Depends()):
    return CatalogueResponse(products=list(filter_products(catalogue_or_error(), filters)))


@app.post("/api/products/match", response_model=MatchResponse)
def product_matches(request: MatchRequest):
    return MatchResponse(max_distance=request.max_distance,
                         products=match_products(catalogue_or_error(), request))


@app.post("/api/products/outfits", response_model=OutfitResponse)
def product_outfits(request: OutfitRequest):
    return generate_outfits(catalogue_or_error(), request)


@app.post("/api/feedback", response_model=FeedbackReceipt)
def submit_feedback(request: FeedbackRequest):
    try:
        return store_feedback(request)
    except ValueError:
        raise HTTPException(status_code=409, detail="Submission reference already used or storage requires local review.")
    except OSError:
        raise HTTPException(status_code=503, detail="Local feedback storage unavailable. Please retry.")
