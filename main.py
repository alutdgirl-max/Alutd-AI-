import os
import pickle
import numpy as np
from enum import Enum
import asyncio
import httpx
from contextlib import asynccontextmanager
from typing import List, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Query, Request, Header, Depends
from auth import AuthUser, require_user, AuthMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from sklearn.neighbors import NearestNeighbors
from database import init_db, close_db, get_pool

from models import ChatRequest, ChatResponse, BrandIdentificationResponse, SellerChatRequest, SellerChatResponse, ImageAnalysisResponse, SpeechToTextResponse, TryOnResponse
from chatbot.openai_functions.buyer import generate_chat_response, get_last_assistant_message
from chatbot.openai_functions.generate_classification import call_openai as classify_message
from chatbot.openai_functions.generate_inappropriate import call_openai as handle_inappropriate_message

# Cheap pre-filter so we don't pay for an LLM appropriateness check on every
# message. Obviously on-topic (fashion/shopping) or trivially short messages
# (greetings, one-word browses, yes/no answers) skip the classifier entirely;
# only ambiguous longer messages fall through to the model.
_ON_TOPIC_HINTS = (
    "dress", "jacket", "coat", "bag", "purse", "shoe", "heel", "boot", "sandal",
    "jean", "pant", "trouser", "skirt", "top", "blouse", "shirt", "jumpsuit",
    "romper", "swimwear", "bikini", "lingerie", "scarf", "jewel", "necklace",
    "earring", "outfit", "look", "wear", "style", "size", "colour", "color",
    "budget", "price", "cheap", "brand", "fashion", "party", "wedding", "casual",
    "formal", "date", "summer", "winter", "gift", "buy", "shop", "recommend", "show",
)


def _needs_appropriateness_check(message: str) -> bool:
    """True only for ambiguous messages worth an LLM classification call."""
    m = (message or "").strip().lower()
    if len(m.split()) <= 4:                       # greetings / short browses / yes-no
        return False
    if any(hint in m for hint in _ON_TOPIC_HINTS):  # clearly fashion / shopping
        return False
    return True
from chatbot.openai_functions.enhance_description import call_openai as enhance_product_description
from chatbot.openai_functions.identify_brand import call_openai as identify_brand_from_image
from chatbot.openai_functions.seller_response import call_seller_openai
from chatbot.openai_functions.image_analyzer import analyze_product_image

# Video generation — provider-selectable (same fn signature across backends).
# VIDEO_PROVIDER=replicate (default, temporary while Veo billing is blocked) | veo
from services.video.veo_service import upload_file_to_s3
_VIDEO_PROVIDER = os.getenv("VIDEO_PROVIDER", "replicate").lower()
if _VIDEO_PROVIDER in ("veo", "vertex"):
    from services.video.veo_service import generate_video_from_images as sora_generate_video
elif _VIDEO_PROVIDER in ("gemini", "aistudio", "genai"):
    from services.video.gemini_veo_service import generate_video_from_images as sora_generate_video
else:
    from services.video.replicate_video_service import generate_video_from_images as sora_generate_video
print(f"[video] provider = {_VIDEO_PROVIDER}")

# Background removal
import uuid
import io
from PIL import Image, ImageOps

# Global session for rembg to avoid re-initializing on every request. It will be loaded on the first API call.
rembg_session = None

# Background-removal model. Default to isnet-general-use for speed on CPU
# (~0.4s/image). birefnet-general is higher quality but ~54s/image on CPU.
# Override with REMBG_MODEL:
#   isnet-general-use   — sharp edges, ~0.4s on CPU, ~350 MB (default)
#   birefnet-general    — best quality, ~54s/image on CPU; use CUDA GPU for speed
#   u2net               — standard, ~340 MB
#   u2netp              — lightweight fallback, ~170 MB
REMBG_MODEL = os.getenv("REMBG_MODEL", "isnet-general-use")


def _rembg_providers(model_name: str = "") -> list[str]:
    """
    Pick the fastest *working* onnxruntime execution provider for a given model.

    Preference: CUDA (NVIDIA) → CoreML (Apple NPU/GPU) → CPU, with CPU always
    last so unsupported ops fall back instead of erroring.

    IMPORTANT: CoreML is EXCLUDED for BiRefNet models. CoreML cannot compile
    birefnet (it hangs for 5+ minutes during model compilation, then I/O-errors),
    which freezes the first /remove-bg request. birefnet runs on CUDA (fast) or
    CPU (slow but reliable). Lighter models (u2net, isnet, etc.) DO benefit from
    CoreML, so they keep it.

    Override entirely with REMBG_PROVIDERS="CUDAExecutionProvider,CPUExecutionProvider".
    """
    import onnxruntime as ort

    override = os.getenv("REMBG_PROVIDERS", "").strip()
    if override:
        return [p.strip() for p in override.split(",") if p.strip()]

    available = set(ort.get_available_providers())
    is_birefnet = "birefnet" in (model_name or "").lower()

    providers: list[str] = []
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    if "ROCMExecutionProvider" in available:
        providers.append("ROCMExecutionProvider")
    if not is_birefnet and "CoreMLExecutionProvider" in available:
        providers.append("CoreMLExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def _load_rembg_session():
    """Build a rembg session for REMBG_MODEL, degrading gracefully.

    Tries the configured model on accelerated providers, then the same
    model CPU-only, then the lightweight u2netp fallback. Called once at
    startup (preload) and lazily as a safety net.
    """
    from rembg import new_session

    providers = _rembg_providers(REMBG_MODEL)
    print(f"Initializing rembg model '{REMBG_MODEL}' on providers={providers} ...")
    try:
        return new_session(REMBG_MODEL, providers=providers)
    except Exception as acc_err:
        # birefnet can hard-error on CoreML instead of falling back — retry CPU.
        print(f"'{REMBG_MODEL}' failed on {providers} ({str(acc_err)[:120]}); retrying CPU-only.")
        try:
            return new_session(REMBG_MODEL, providers=["CPUExecutionProvider"])
        except Exception as cpu_err:
            print(f"'{REMBG_MODEL}' unloadable ({str(cpu_err)[:120]}); falling back to 'u2netp'.")
            return new_session("u2netp", providers=["CPUExecutionProvider"])


# birefnet needs ~1 GB+ RAM per inference. Running several at once on a small
# box multiplies memory and OOM-kills the worker (clients see the connection
# drop). Serialize heavy inference so overlapping requests queue instead of
# crashing. Raise REMBG_MAX_CONCURRENCY only on a box with headroom / a GPU.
REMBG_MAX_CONCURRENCY = int(os.getenv("REMBG_MAX_CONCURRENCY", "1"))
_rembg_semaphore = asyncio.Semaphore(REMBG_MAX_CONCURRENCY)

# birefnet runs inference at the input's full resolution, so a 4000px phone
# photo can push a single CPU inference past 10 GB and OOM-kill the process.
# Cap the longest side before inference — the segmentation mask is downscaled
# internally anyway, so quality is unaffected. Set to 0 to disable.
REMBG_MAX_INPUT_PX = int(os.getenv("REMBG_MAX_INPUT_PX", "1500"))


def _downscale_for_rembg(image_bytes: bytes) -> bytes:
    """Shrink an oversized input before background removal.

    Returns the original bytes when already within the cap, when the cap
    is disabled, or if the image can't be decoded (let rembg surface it).
    """
    if REMBG_MAX_INPUT_PX <= 0:
        return image_bytes
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes)))
        longest = max(img.size)
        if longest <= REMBG_MAX_INPUT_PX:
            return image_bytes

        scale = REMBG_MAX_INPUT_PX / longest
        new_size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
        resized = img.resize(new_size, Image.LANCZOS)

        has_alpha = img.mode in ("RGBA", "LA", "P")
        buf = io.BytesIO()
        if has_alpha:
            resized.convert("RGBA").save(buf, format="PNG")
        else:
            resized.convert("RGB").save(buf, format="JPEG", quality=95)
        print(f"[remove-bg] downscaled input {img.size} -> {new_size}")
        return buf.getvalue()
    except Exception as e:
        print(f"[remove-bg] downscale skipped ({e})")
        return image_bytes


def _remove_bg_sync(image_bytes: bytes, session) -> bytes:
    """Downscale then run background removal — the blocking work for a thread."""
    from rembg import remove

    return remove(_downscale_for_rembg(image_bytes), session=session)

# ---------------------------------------------------------------------------
# Recommendation index — loaded once at startup from pkl files
# ResNet50 model is lazy-loaded on the first /recommend call
# ---------------------------------------------------------------------------
_rec_embeddings = None
_rec_filenames = None
_rec_product_ids = None
_rec_knn = None
_rec_model = None

# Backend API base URL — set ALUTD_API_BASE_URL in your .env to enable live product details
_API_BASE_URL = os.getenv("ALUTD_API_BASE_URL")  # e.g. "https://api.alutd.com"

OPENAPI_TAGS = [
    {
        "name": "General",
        "description": "Core application routes and the main web interface.",
    },
    {
        "name": "Chat",
        "description": "Buyer-facing fashion recommendation chat endpoints.",
    },
    {
        "name": "Seller Chat",
        "description": (
            "Seller add-item chat flow, image pre-analysis, and conversation history endpoints. "
            "Use these routes together to start a listing chat, upload images, review AI-detected "
            "fields, and continue or revisit prior conversations."
        ),
    },
    {
        "name": "Recommendations",
        "description": "Visual similarity search and product recommendation helpers.",
    },
    {
        "name": "Image Analysis",
        "description": "Brand identification and other image understanding endpoints.",
    },
    {
        "name": "Video Generation",
        "description": "Marketing video generation from product images.",
    },
    {
        "name": "Text Processing",
        "description": "AI text generation and rewriting endpoints.",
    },
    {
        "name": "Image Processing",
        "description": "Image transformation utilities such as background removal.",
    },
    {
        "name": "Speech",
        "description": "Audio transcription endpoints.",
    },
    {
        "name": "Virtual Try-On",
        "description": "Virtual try-on generation routes.",
    },
]

# Image base URL — prepended to relative paths stored in filenames.pkl
# Auto-constructed from S3 config if IMAGE_BASE_URL is not set explicitly
def _build_image_base_url() -> str:
    explicit = os.getenv("IMAGE_BASE_URL", "").rstrip("/")
    if explicit:
        return explicit
    bucket = os.getenv("AWS_S3_BUCKET", "")
    region = os.getenv("AWS_REGION", "us-east-1")
    if bucket:
        return f"https://{bucket}.s3.{region}.amazonaws.com"
    return ""

_IMAGE_BASE_URL = _build_image_base_url()
print(f"[recommend] Image base URL: {_IMAGE_BASE_URL or '(none — filenames used as-is)'}")


def _resolve_image_url(path: str) -> str:
    """
    Resolve an image path from filenames.pkl to a serveable URL.
    - S3 URL  → strip the bucket prefix, serve from local /images mount
    - Relative path → return as-is (frontend will prefix with API_BASE)
    """
    if 'amazonaws.com' in path:
        # https://bucket.s3.region.amazonaws.com/images/19341.jpg  →  images/19341.jpg
        return path.split('.amazonaws.com/')[-1]
    if path.startswith("http://") or path.startswith("https://"):
        return path          # non-S3 external URL — use as-is
    return path              # already a relative path


def _with_listing_id(products):
    """Ensure each product dict has listingId (same UUID as id / Listing.id)."""
    if not isinstance(products, list):
        return products
    out = []
    for p in products:
        if isinstance(p, dict):
            listing_id = p.get("listingId") or p.get("id")
            out.append({**p, "listingId": listing_id} if listing_id else p)
        else:
            out.append(p)
    return out


def _get_rec_model():
    """Load ResNet50 once, cache it for all future /recommend calls."""
    global _rec_model
    if _rec_model is None:
        import tensorflow as tf
        from tensorflow.keras.applications.resnet50 import ResNet50
        from tensorflow.keras.layers import GlobalAveragePooling2D
        print("[recommend] Loading ResNet50 model (first call)...")
        base = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        base.trainable = False
        _rec_model = tf.keras.Sequential([base, GlobalAveragePooling2D()])
        print("[recommend] ResNet50 model loaded and cached.")
    return _rec_model

def _fetch_product_details_sync(product_id: str, token: str = None) -> dict | None:
    """Fetch full product details from the backend listings API (sync, run in thread)."""
    if not _API_BASE_URL:
        return None
    import requests as _requests
    url = f"{_API_BASE_URL}/api/v1/listings/{product_id}"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        resp = _requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"[recommend] Could not fetch details for {product_id}: {e}")
        return None


def _build_product_from_api(details: dict, image_url: str, product_id: str) -> dict:
    """Map backend API response fields to the ChatResponse product shape."""
    return {
        "id": details.get("id") or product_id,
        "name": details.get("name") or details.get("title") or "Similar Product",
        "color": details.get("color"),
        "type": details.get("type") or details.get("categoryName"),
        "category": details.get("category") or details.get("leafCategoryName"),
        "style": details.get("style") or details.get("brandName"),
        "season": details.get("season"),
        "price": float(details.get("price") or 0.0),
        "stock": details.get("stock") or ("in stock" if details.get("status") == "active" else "in stock"),
        "image_url": image_url,   # always use the real indexed image URL
    }


# Speech-to-text model — OpenAI Audio API (gpt-4o-mini family).
# Plain gpt-4o-mini is chat-only; transcription uses gpt-4o-mini-transcribe.
STT_MODEL = os.getenv("STT_MODEL", "gpt-4o-mini-transcribe")

# ---------------- LIFESPAN ----------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await init_db()
    except Exception as _db_err:
        print(f"⚠️  DB connection failed at startup (non-fatal): {_db_err}")
        print("   Endpoints that require the database will return 503 until the DB is reachable.")
    else:
        # Seed the built-in video prompt presets (idempotent — keeps DB edits).
        try:
            from video_prompts import seed_video_prompts
            await seed_video_prompts()
        except Exception as _vp_err:
            print(f"⚠️  Video-prompt seeding failed (non-fatal): {_vp_err}")

        # Seed the built-in buyer "shop the look" presets (idempotent).
        try:
            from look_prompts import seed_looks
            await seed_looks()
        except Exception as _lk_err:
            print(f"⚠️  Looks seeding failed (non-fatal): {_lk_err}")

        # Seed the built-in buyer quick-prompt cards by category (idempotent).
        try:
            from buyer_prompts import seed_buyer_prompts
            await seed_buyer_prompts()
        except Exception as _bp_err:
            print(f"⚠️  Buyer-prompt seeding failed (non-fatal): {_bp_err}")

    # Preload the background-removal model once, off the event loop. Doing it
    # here (not lazily on the first request) avoids a slow cold-load disconnect
    # and the load race that OOM-kills the worker when several first requests
    # arrive together. Non-fatal: the endpoint still lazy-loads as a fallback.
    global rembg_session
    try:
        rembg_session = await asyncio.to_thread(_load_rembg_session)
        print("Rembg session preloaded and ready.")
    except Exception as _bg_err:
        print(f"⚠️  Rembg preload failed (non-fatal, will lazy-load): {_bg_err}")

    # Load the visual-search index (needs the DB pool from init_db above).
    try:
        await load_recommendation_index()
    except Exception as _idx_err:
        print(f"[recommend] index load failed (non-fatal): {_idx_err}")

    yield
    await close_db()


# ---------------- APP ----------------
app = FastAPI(lifespan=lifespan,
    title="ALUTD AI Fashion & Video API",
    description="""
    A comprehensive AI-powered platform for fashion recommendations, video generation, and image processing.

    ## Features
    - **Chat API**: Get fashion recommendations with product suggestions
    - **Seller Chat API**: Start, continue, and review the seller add-item listing flow
    - **Video Generation**: Create marketing videos from product images using AI
    - **Image Processing**: Remove backgrounds from images using MODNet
    - **Text Processing**: Enhance product descriptions using AI (with optional image context)
    - **Multi-Provider Support**: Gemini and Sora video generation
    - **S3 Integration**: Automatic video upload to cloud storage

    ## Authentication
    **All endpoints require a Bearer access token** (except `/docs`, `/openapi.json`,
    static files, and the `/` health check). Send it on every request:

        Authorization: Bearer <accessToken>

    The token is the backend-issued JWT (verified against the backend JWKS, RS256).
    The authenticated user is taken from the token — endpoints never accept a
    client-supplied `user_id`. Click **Authorize** above and paste your token to try
    the endpoints here.

    ## Documentation
    - Interactive API docs: `/docs`
    - Alternative docs: `/redoc`
    """,
    version="2.1",
    contact={
        "name": "ALUTD Team",
        "url": "https://alutd.com",
    },
    license_info={
        "name": "MIT",
    },
    openapi_tags=OPENAPI_TAGS,
)

# ── Auth — every request needs a valid access token (except docs/static/health).
# Registered BEFORE CORS so CORS stays the outermost layer: preflight (OPTIONS)
# requests and CORS headers on 401 responses keep working for browser clients.
app.add_middleware(AuthMiddleware)

# ── CORS — allow Live Server (5500) and any local dev origin ──────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- EXCEPTION HANDLERS ----------------
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    # Log the exact validation error to the console to help debug 422 errors
    print(f"\n--- 422 VALIDATION ERROR on {request.method} {request.url.path} ---")
    print(f"Details: {exc.errors()}")
    print(f"--------------------------------------------------\n")
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors()}
    )

# Ensure video and image static folders exist first
os.makedirs(os.path.join("static", "videos"), exist_ok=True)
os.makedirs(os.path.join("static", "images"), exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/videos", StaticFiles(directory="static/videos"), name="videos")

# Mount the recommendation image index folder (local product images)
if os.path.exists("images"):
    app.mount("/images", StaticFiles(directory="images"), name="rec_images")


# ── OpenAPI: declare the global Bearer auth so Swagger shows an "Authorize"
# button and a lock on every endpoint (auth is enforced by AuthMiddleware).
from fastapi.openapi.utils import get_openapi

# Paths that don't require a token (match the middleware allowlist).
_OPENAPI_PUBLIC_PATHS = {"/"}


def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
        tags=OPENAPI_TAGS,
    )
    schema.setdefault("components", {}).setdefault("securitySchemes", {})["bearerAuth"] = {
        "type": "http",
        "scheme": "bearer",
        "bearerFormat": "JWT",
        "description": "Backend-issued access token. Format: Bearer <accessToken>.",
    }
    # Apply it to every operation except the public allowlist.
    for path, methods in schema.get("paths", {}).items():
        for operation in methods.values():
            if path in _OPENAPI_PUBLIC_PATHS:
                continue
            operation.setdefault("security", [{"bearerAuth": []}])
    app.openapi_schema = schema
    return schema


app.openapi = custom_openapi


from fastapi.responses import JSONResponse, FileResponse

# ... earlier imports

# ---------------------------------------------------------------------------
# Startup — load recommendation index into memory once
# ---------------------------------------------------------------------------
async def load_recommendation_index():
    global _rec_embeddings, _rec_filenames, _rec_product_ids, _rec_knn

    # Preferred: load the index from the chatbot_visual_index DB table
    # (kept in sync by sync_visual_index.py). No pickle files to ship.
    try:
        import visual_index
        loaded = await visual_index.load_index()
    except Exception as e:
        print(f"[recommend] DB index load failed ({e}); trying pickle fallback.")
        loaded = None

    if loaded is not None:
        _rec_embeddings, _rec_product_ids, _rec_filenames = loaded
        _rec_knn = NearestNeighbors(n_neighbors=5, algorithm="brute", metric="euclidean")
        _rec_knn.fit(_rec_embeddings)
        print(f"[recommend] Index loaded from DB: {len(_rec_embeddings)} products indexed.")
        return

    # Fallback: legacy pickle files (older deployments / offline builds).
    if not os.path.exists("embeddings.pkl"):
        print("[recommend] No DB index and no embeddings.pkl — /recommend returns 503 until sync_visual_index.py is run.")
        return
    with open("embeddings.pkl", "rb") as f:
        _rec_embeddings = np.array(pickle.load(f))
    with open("filenames.pkl", "rb") as f:
        _rec_filenames = pickle.load(f)
    if os.path.exists("product_ids.pkl"):
        with open("product_ids.pkl", "rb") as f:
            _rec_product_ids = pickle.load(f)
    _rec_knn = NearestNeighbors(n_neighbors=5, algorithm="brute", metric="euclidean")
    _rec_knn.fit(_rec_embeddings)
    print(f"[recommend] Index loaded from pickle: {len(_rec_embeddings)} products indexed.")


# ---------------- ROOT ----------------
@app.get(
    "/",
    tags=["General"],
    summary="Serve the main web interface",
    description="Returns the HTML interface for the ALUTD AI Fashion & Video platform."
)
async def root():
    return FileResponse("static/index.html")


# ---------------- CHAT API ----------------
@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
    summary="Get personalized fashion recommendations",
    description="""
Send a message (and optionally an image) to get AI-powered personalized clothing recommendations
sourced directly from the live product database.

## How it works
1. **First-time user** — bot asks 3 profiling questions one at a time (style vibe → color preference → budget)
2. **Returning user with history** — bot references past activity and gives immediate personalized picks
3. **Returning user, new occasion** — bot uses saved profile to recommend without asking again

## Input
Send as **multipart/form-data**:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `message` | string | ✅ Yes | The user's chat message (e.g. "I want a jacket under $300") |
| `conversation_id` | string | ❌ No | UUID of an existing conversation — omit to start a new one |
| `image` | file | ❌ No | Photo of an outfit the user likes (JPG / PNG) |

**Authentication:** send `Authorization: Bearer <accessToken>`. The user is taken from the token — no `user_id` field is accepted.

## Product search
Products are queried from the real `Listing` database with smart filter relaxation:
- **Round 1** — exact match: clothing type + style + color + category + max price
- **Round 2** — relax style/color, keep clothing type + category + price
- **Round 3** — keep clothing type keyword only (drops category/price) to avoid unrelated results

## Image behaviour
When an image is provided, GPT-4o Vision analyzes clothing style, color, and occasion —
this context is merged into the DB recommendation query automatically.

## Notes
- Vague or short messages ("any one", "show me something") are treated as valid browsing requests
- Off-topic messages (weather, sports, etc.) receive a polite redirect
- Conversations and messages are persisted to the database
    """,
    responses={
        200: {
            "description": "Successful recommendation response",
            "model": ChatResponse,
            "content": {
                "application/json": {
                    "schema": {"$ref": "#/components/schemas/ChatResponse"},
                    "examples": {
                        "profiling_question": {
                            "summary": "New user — bot asks style profiling question",
                            "value": {
                                "reply": "What's your signature style vibe? Minimalist / Bohemian / Streetwear / Classic / Glam",
                                "conversation_id": "d67df44b-46ef-49e0-a0b1-10609046e947",
                                "products": None
                            }
                        },
                        "product_recommendations": {
                            "summary": "Recommendations with full product data from DB",
                            "value": {
                                "reply": "Here are some fantastic jacket options for you!",
                                "conversation_id": "d67df44b-46ef-49e0-a0b1-10609046e947",
                                "products": [
                                    {
                                        "id": "6c4c3dab-56e8-44f8-9b4e-44903344d2ba",
                                        "listingId": "6c4c3dab-56e8-44f8-9b4e-44903344d2ba",
                                        "name": "Louis Vuitton Leather Jacket",
                                        "title": "Louis Vuitton Leather Jacket",
                                        "description": "Elevate your style with this stunning Louis Vuitton leather jacket...",
                                        "price": 580.0,
                                        "currency": "USD",
                                        "conditionNote": None,
                                        "isVisible": True,
                                        "brand": {"id": "496bb90b-f44d-41bb-b918-321ce2663006", "name": "Louis Vuitton"},
                                        "category": {"id": "e3c3209f-ff59-4eaa-8db6-148d8256cdad", "name": "Leather Jackets"},
                                        "condition": {"id": "d450356b-48bf-430a-bb8b-f7e4dbeaf99e", "name": "Perfect"},
                                        "image_url": "https://alutd-media-storage.s3.us-west-1.amazonaws.com/listings/6c4c3dab-56e8-44f8-9b4e-44903344d2ba/image.png",
                                        "coverImage": "https://alutd-media-storage.s3.us-west-1.amazonaws.com/listings/6c4c3dab-56e8-44f8-9b4e-44903344d2ba/image.png",
                                        "createdAt": "2026-06-13T12:05:27.096000",
                                        "updatedAt": "2026-06-13T12:05:27.536000"
                                    }
                                ]
                            }
                        },
                        "off_topic_message": {
                            "summary": "Off-topic message — polite redirect",
                            "value": {
                                "reply": "I'm a fashion assistant — I can't help with that, but I'd love to find you the perfect outfit! What are you looking for?",
                                "conversation_id": "d67df44b-46ef-49e0-a0b1-10609046e947",
                                "products": None
                            }
                        }
                    }
                }
            }
        },
        500: {
            "description": "Server error — missing API key or internal failure",
            "content": {
                "application/json": {
                    "example": {"detail": "OPENAI_API_KEY environment variable is not set."}
                }
            }
        }
    }
)
async def chat_endpoint(
    message: str = Form(..., description="The user's chat message", example="I want something for a party"),
    conversation_id: Optional[str] = Form(
        None,
        description=(
            "Optional UUID of an existing buyer chat. Omit (or empty) to start a "
            "fresh conversation — the server generates a new id and returns it. "
            "Echo this value back on every later call to keep messages in the "
            "same conversation."
        ),
    ),
    image: Optional[UploadFile] = File(None, description="Optional photo — an outfit for visual search, or the user's own photo for try-on"),
    try_on_product_id: Optional[str] = Form(None, description="If set with a user photo, run virtual try-on of this product on the uploaded photo"),
    user: AuthUser = Depends(require_user),
):
    user_id = user.user_id  # authenticated user — never trust a client-supplied id
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="OPENAI_API_KEY environment variable is not set."
        )

    # ── Resolve / create buyer conversation_id (best-effort persistence) ──
    from chatbot.openai_functions import buyer_history_db as _bhdb
    conv_uuid = _bhdb.parse_conversation_id(conversation_id)
    if conv_uuid is not None:
        try:
            owns = await _bhdb.conversation_belongs_to_user(conv_uuid, user_id)
        except Exception as e:
            print(f"[buyer-history] ownership check failed: {e}")
            owns = False
        if not owns:
            conv_uuid = None
    if conv_uuid is None:
        try:
            conv_uuid = await _bhdb.create_conversation(user_id)
            print(f"[buyer-history] new conversation {conv_uuid} for user {user_id}")
        except Exception as e:
            print(f"[buyer-history] create_conversation failed: {e}")
            conv_uuid = None

    # Persist the incoming user message before doing any work — so even if the
    # model call fails we don't lose the user's text.
    if conv_uuid is not None:
        try:
            await _bhdb.append_message(conv_uuid, "user", message or "")
        except Exception as e:
            print(f"[buyer-history] append user message failed: {e}")

    try:
        image_bytes = await image.read() if image else None

        # ── Virtual try-on in chat: user photo + a product to try on ──
        # The product comes from try_on_product_id, or from the one the user
        # picked conversationally ("the second one") via select_tryon_product.
        from chatbot.openai_functions.buyer.tryon_state import pop_pending as _pop_tryon
        pid = (try_on_product_id or "").strip() or (_pop_tryon(user_id) if image_bytes else None)
        if image_bytes and pid:
            import visual_index
            garment_url = await visual_index.fetch_cover_image(pid)
            if not garment_url:
                reply = "I couldn't find that product to try on. Want to pick another?"
            else:
                try:
                    async with httpx.AsyncClient(timeout=30) as _c:
                        g = await _c.get(garment_url); g.raise_for_status()
                    result = await run_virtual_tryon(
                        image_bytes, g.content, user_id=user_id, product_id=pid
                    )
                    url = result.image_url
                    reply = "Here's how it looks on you! ✨"
                    # Return the SAME product-card shape as recommendations, with the
                    # try-on result swapped in as the image — no frontend change needed.
                    from outfit.repository import get_product as _get_product
                    card = await _get_product(pid) or {"id": pid, "listingId": pid, "name": "Your try-on"}
                    card = {**card, "listingId": card.get("listingId") or card.get("id") or pid, "image_url": url, "coverImage": url}
                    if conv_uuid is not None:
                        try:
                            await _bhdb.append_message(conv_uuid, "assistant", reply, products_json=[card])
                        except Exception:
                            pass
                    return ChatResponse(
                        reply=reply,
                        conversation_id=str(conv_uuid) if conv_uuid else None,
                        products=[card],
                        try_on_image=url,
                    )
                except Exception as e:
                    print(f"[chat/try-on] failed: {e}")
                    reply = "Sorry, the try-on didn't work this time. Try another photo?"
            return ChatResponse(reply=reply, conversation_id=str(conv_uuid) if conv_uuid else None)

        # Skip classifier if user is answering a profiling question
        # (last bot message was asking about style / color / budget)
        PROFILING_TRIGGERS = [
            # style questions
            "fashion personality", "style vibe", "fashion tribe",
            "minimalist", "bohemian", "streetwear", "classic", "glam",
            "signature style", "wardrobe", "friends describe",
            # color questions
            "color palette", "preferred colors", "colors you'd",
            "color obsession", "color story", "bold colors", "neutrals",
            "make you feel", "hard no",
            # budget questions
            "budget", "spending range", "price range", "under $50",
            "invest in this", "splurge", "numbers",
        ]
        last_bot_message = get_last_assistant_message(user_id).lower()
        in_profiling = any(trigger in last_bot_message for trigger in PROFILING_TRIGGERS)

        if not in_profiling and _needs_appropriateness_check(message):
            classification = await classify_message(message)
            if classification.get("response") == "Not Appropriate":
                result = await handle_inappropriate_message(message)
                return ChatResponse(
                    reply=result.get("reply", "I'm unable to help with that."),
                    conversation_id=str(conv_uuid) if conv_uuid else None,
                )

        # ── Visual similarity search when image is uploaded and index is ready ──
        visual_matches = None
        if image_bytes and _rec_knn is not None:
            try:
                def _extract_and_search():
                    from tensorflow.keras.preprocessing import image as keras_image
                    from tensorflow.keras.applications.resnet50 import preprocess_input
                    import io as _io
                    model = _get_rec_model()
                    img = keras_image.load_img(_io.BytesIO(image_bytes), target_size=(224, 224))
                    arr = keras_image.img_to_array(img)
                    arr = np.expand_dims(arr, axis=0)
                    arr = preprocess_input(arr)
                    features = model.predict(arr, verbose=0).flatten()
                    query_features = features / np.linalg.norm(features)
                    n_neighbors = min(5, len(_rec_embeddings))
                    distances, indices = _rec_knn.kneighbors([query_features], n_neighbors=n_neighbors)
                    return indices[0], distances[0]

                indices, distances = await asyncio.to_thread(_extract_and_search)

                visual_matches = []
                for rank, (file_idx, dist) in enumerate(zip(indices, distances), start=1):
                    image_url = _resolve_image_url(_rec_filenames[file_idx])
                    pid = str(_rec_product_ids[file_idx]) if _rec_product_ids else str(file_idx)
                    print(f"[chat/visual] Rank {rank} | product_id={pid} | dist={dist:.4f} | image={image_url}")
                    visual_matches.append({
                        "id": pid,
                        "listingId": pid,
                        "name": "Similar Product",
                        "price": 0.0,
                        "image_url": image_url,
                    })

                if not visual_matches:
                    visual_matches = None

            except Exception as vis_err:
                print(f"[chat] Visual similarity search failed (non-fatal): {vis_err}")
                visual_matches = None

        reply = await generate_chat_response(message, user_id, image_bytes=image_bytes, visual_matches=visual_matches)

        reply_str = ""
        products = None

        if isinstance(reply, dict):
            reply_str = reply.get("reply", "")
            products = _with_listing_id(reply.get("products", None))
        else:
            reply_str = str(reply)

        # ── Persist the assistant reply + touch the conversation ──
        if conv_uuid is not None:
            try:
                products_payload = None
                if isinstance(products, list):
                    products_payload = [
                        p.model_dump() if hasattr(p, "model_dump") else (dict(p) if isinstance(p, dict) else p)
                        for p in products
                    ]
                await _bhdb.append_message(
                    conv_uuid, "assistant", reply_str, products_json=products_payload,
                )
            except Exception as e:
                print(f"[buyer-history] append assistant message failed: {e}")
            try:
                auto_title = _bhdb.auto_title_from_message(message)
                await _bhdb.touch_conversation(conv_uuid, title=auto_title)
            except Exception as e:
                print(f"[buyer-history] touch_conversation failed: {e}")

        return ChatResponse(
            reply=reply_str,
            conversation_id=str(conv_uuid) if conv_uuid else None,
            products=products,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------- BUYER CHAT HISTORY APIs ----------------

@app.get(
    "/chat/conversations",
    tags=["Chat"],
    summary="List a buyer's chat history",
    description="""
Returns this buyer's past `/chat` conversations, newest-first.

## Authentication
- Send `Authorization: Bearer <accessToken>`. Results are scoped to the token's user — no `user_id` is accepted.

## Optional
- `limit` — page size, 1–100, default 20.
- `offset` — page offset, default 0.

## Item fields

| Field | Description |
|---|---|
| `id` | UUID of the conversation. Pass to `/chat` as `conversation_id` to keep chatting in it, or to `GET /chat/conversations/{id}` to read the transcript. |
| `title` | Auto-generated from the first user message (first 60 chars). May be `null` for very new chats. |
| `created_at` / `updated_at` | ISO 8601 timestamps. The list is sorted by `updated_at DESC`. |
| `message_count` | Total user+assistant messages stored for the chat. |
| `last_preview` | First 160 chars of the most recent message — useful for the sidebar preview. |

## Status codes
- `200` — list returned (may be empty).
- `400` — `user_id` query parameter is missing or empty.
- `422` — `user_id` query parameter is missing (auto-generated by FastAPI when the field is absent).
""",
    responses={
        200: {
            "description": "List of conversations (newest-first).",
            "content": {
                "application/json": {
                    "example": {
                        "items": [
                            {
                                "id":            "3f4b2a9c-1234-4abc-9876-abcdef012345",
                                "title":         "I want something for a party",
                                "created_at":    "2026-06-10T09:00:00+00:00",
                                "updated_at":    "2026-06-10T09:05:12+00:00",
                                "message_count": 6,
                                "last_preview":  "Since you loved the Midnight Sparkle Gown last time, here are similar party picks!"
                            },
                            {
                                "id":            "c1d2e3f4-aaaa-bbbb-cccc-1234567890ab",
                                "title":         "Need a dress for a wedding",
                                "created_at":    "2026-06-09T18:00:00+00:00",
                                "updated_at":    "2026-06-09T18:11:45+00:00",
                                "message_count": 4,
                                "last_preview":  "Here's a romantic floral midi dress — perfect for a daytime wedding!"
                            }
                        ],
                        "limit":  20,
                        "offset": 0,
                        "count":  2
                    }
                }
            }
        },
        400: {
            "description": "user_id query parameter missing or empty.",
            "content": {"application/json": {"example": {"detail": "user_id query parameter is required."}}}
        },
    },
)
async def chat_list_conversations(
    limit: int = 20,
    offset: int = 0,
    user: AuthUser = Depends(require_user),
):
    from chatbot.openai_functions import buyer_history_db as _bhdb

    uid = user.user_id  # from the token, not the client
    limit  = max(1, min(int(limit), 100))
    offset = max(0, int(offset))

    rows = await _bhdb.list_conversations(uid, limit=limit, offset=offset)
    items = [
        {
            "id":            str(r["id"]),
            "title":         r["title"],
            "created_at":    r["created_at"].isoformat() if r.get("created_at") else None,
            "updated_at":    r["updated_at"].isoformat() if r.get("updated_at") else None,
            "message_count": r["message_count"],
            "last_preview":  (r["last_preview"][:160] if r.get("last_preview") else None),
        }
        for r in rows
    ]
    return {"items": items, "limit": limit, "offset": offset, "count": len(items)}


@app.get(
    "/chat/conversations/{conversation_id}",
    tags=["Chat"],
    summary="Get one buyer chat with all its messages",
    description="""
Loads the full transcript for one buyer chat so the frontend can re-render
the past conversation in the chat pane.

## Required
- `conversation_id` (path) — UUID returned from `/chat` or `/chat/conversations`.
- `user_id` (query) — owner of the chat; the lookup is scoped by this value.
  **Use the same `user_id` the frontend sends to `/chat`** — otherwise the row will
  not be found and you'll get `404`.

## Message fields

| Field | Description |
|---|---|
| `id` | Monotonic message id (BIGSERIAL). |
| `role` | `"user"` or `"assistant"`. |
| `content` | Plain-text message body. |
| `products_json` | Array of `ProductResponse`-shaped objects the assistant returned that turn, or `null`. Each product includes `id` and `listingId` (listing UUID). Use to re-render product cards exactly as they appeared. |
| `created_at` | ISO 8601 timestamp. |

Messages are returned oldest-first so the frontend can render them top-to-bottom.

## Status codes
- `200` — conversation + messages returned.
- `400` — `conversation_id` is not a valid UUID **or** `user_id` is missing.
- `404` — no conversation with that `id` owned by this `user_id`.
""",
    responses={
        200: {
            "description": "Full transcript of one conversation.",
            "content": {
                "application/json": {
                    "example": {
                        "conversation": {
                            "id":         "3f4b2a9c-1234-4abc-9876-abcdef012345",
                            "title":      "I want something for a party",
                            "created_at": "2026-06-10T09:00:00+00:00",
                            "updated_at": "2026-06-10T09:05:12+00:00"
                        },
                        "messages": [
                            {
                                "id":            1,
                                "role":          "user",
                                "content":       "I want something for a party",
                                "products_json": None,
                                "created_at":    "2026-06-10T09:00:00+00:00"
                            },
                            {
                                "id":            2,
                                "role":          "assistant",
                                "content":       "Here are some party outfit picks for you!",
                                "products_json": [
                                    {
                                        "id":        "6c4c3dab-56e8-44f8-9b4e-44903344d2ba",
                                        "listingId": "6c4c3dab-56e8-44f8-9b4e-44903344d2ba",
                                        "name":      "Midnight Sparkle Gown",
                                        "color":     "black",
                                        "type":      "dress",
                                        "category":  "party",
                                        "style":     "glam",
                                        "season":    "all-season",
                                        "price":     150.0,
                                        "stock":     "in stock",
                                        "image_url": "https://images.unsplash.com/photo-1566160980482"
                                    }
                                ],
                                "created_at": "2026-06-10T09:00:02+00:00"
                            }
                        ]
                    }
                }
            }
        },
        400: {
            "description": "Invalid input.",
            "content": {"application/json": {"examples": {
                "missing_user_id":   {"value": {"detail": "user_id query parameter is required."}},
                "invalid_uuid":      {"value": {"detail": "conversation_id must be a valid UUID."}}
            }}}
        },
        404: {
            "description": "No conversation with that id owned by this user.",
            "content": {"application/json": {"example": {"detail": "Conversation not found."}}}
        },
    },
)
async def chat_get_conversation(
    conversation_id: str,
    user: AuthUser = Depends(require_user),
):
    from chatbot.openai_functions import buyer_history_db as _bhdb

    uid = user.user_id  # from the token, not the client
    conv_id = _bhdb.parse_conversation_id(conversation_id)
    if conv_id is None:
        raise HTTPException(status_code=400, detail="conversation_id must be a valid UUID.")

    conv = await _bhdb.get_conversation(conv_id, uid)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    msgs = await _bhdb.get_messages(conv_id)
    return {
        "conversation": {
            "id":         str(conv["id"]),
            "title":      conv["title"],
            "created_at": conv["created_at"].isoformat() if conv.get("created_at") else None,
            "updated_at": conv["updated_at"].isoformat() if conv.get("updated_at") else None,
        },
        "messages": [
            {
                "id":            m["id"],
                "role":          m["role"],
                "content":       m["content"],
                "products_json": _with_listing_id(m.get("products_json")),
                "created_at":    m["created_at"].isoformat() if m.get("created_at") else None,
            }
            for m in msgs
        ],
    }


@app.delete(
    "/chat/conversations/{conversation_id}",
    tags=["Chat"],
    status_code=204,
    summary="Delete one buyer chat and all its messages",
    description="""
Permanently deletes a buyer conversation and every message belonging to it
(via `ON DELETE CASCADE`).

## Required
- `conversation_id` (path) — UUID of the chat to delete.
- `user_id` (query) — the chat must belong to this user. The delete is
  owner-scoped — a wrong `user_id` returns `404` and changes nothing.

## Status codes
- `204` — deleted (no body returned).
- `400` — `conversation_id` is not a valid UUID **or** `user_id` is missing.
- `404` — no conversation with that `id` owned by this `user_id`.
""",
    responses={
        204: {"description": "Conversation deleted (no body)."},
        400: {
            "description": "Invalid input.",
            "content": {"application/json": {"examples": {
                "missing_user_id":   {"value": {"detail": "user_id query parameter is required."}},
                "invalid_uuid":      {"value": {"detail": "conversation_id must be a valid UUID."}}
            }}}
        },
        404: {
            "description": "No conversation with that id owned by this user.",
            "content": {"application/json": {"example": {"detail": "Conversation not found."}}}
        },
    },
)
async def chat_delete_conversation(
    conversation_id: str,
    user: AuthUser = Depends(require_user),
):
    from chatbot.openai_functions import buyer_history_db as _bhdb

    uid = user.user_id  # from the token, not the client
    conv_id = _bhdb.parse_conversation_id(conversation_id)
    if conv_id is None:
        raise HTTPException(status_code=400, detail="conversation_id must be a valid UUID.")

    deleted = await _bhdb.delete_conversation(conv_id, uid)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return None


# ---------------- VISUAL RECOMMENDATION API ----------------
@app.post(
    "/recommend",
    tags=["Recommendations"],
    summary="Camera search — find similar products by image or product id",
    description="""
Find the most visually similar products from the live catalog, returned as full
product cards. Query by **an uploaded photo** or by **an existing product's id**.

## Two ways to query (send exactly one)
| Field | Type | Use |
|-------|------|-----|
| `image` | file | Upload a photo — matched via ResNet50 fingerprint |
| `product_id` | text | "More like this" — reuses the product's stored fingerprint |
| `n` | int | How many results (default 5) |

Sending **both** or **neither** returns `400`.

## How it works
1. **Image query** → the photo is passed through ResNet50 to build a 2048-dim visual
   fingerprint. **product_id query** → the product's fingerprint is read straight from
   the index (no inference), so results match an image query and the response is instant.
2. The fingerprint is compared against every indexed product (nearest-neighbor search).
3. For a `product_id` query, the query product is **excluded from its own results**.
4. Matched ids are enriched with **fresh** database data, so prices/details are current
   and any product hidden or deleted since indexing is dropped automatically.

## Authentication
Requires `Authorization: Bearer <accessToken>`.

## Index
Built by the offline job `python sync_visual_index.py`, which stores each product's
fingerprint in the `chatbot_visual_index` table and keeps it in sync with the catalog.
The API loads it into memory at startup — restart the server after a sync.
""",
    responses={
        200: {
            "description": "Similar products found (nearest first)",
            "content": {
                "application/json": {
                    "example": {
                        "success": True,
                        "count": 2,
                        "results": [
                            {
                                "rank": 1,
                                "distance": 0.1234,
                                "product": {
                                    "id": "6c4c3dab-...",
                                    "name": "Louis Vuitton Leather Jacket",
                                    "price": 580.0,
                                    "currency": "USD",
                                    "brand": "Louis Vuitton",
                                    "category": "Leather Jackets",
                                    "image_url": "https://alutd-media-storage.s3.../image.png"
                                }
                            },
                            {"rank": 2, "distance": 0.2101, "product": {"id": "…", "name": "…", "price": 320.0}}
                        ]
                    }
                }
            }
        },
        400: {
            "description": "Invalid query — provide exactly one of image/product_id, or file is not an image",
            "content": {
                "application/json": {
                    "examples": {
                        "wrong_query": {"value": {"detail": "Provide exactly one of: an 'image' file OR a 'product_id'."}},
                        "not_an_image": {"value": {"detail": "File must be an image (JPEG, PNG, WebP)."}},
                    }
                }
            },
        },
        401: {"description": "Missing, invalid, or expired access token"},
        404: {
            "description": "product_id not found",
            "content": {"application/json": {"example": {"detail": "Product 'abc' not found."}}},
        },
        503: {"description": "Index not built yet — run 'python sync_visual_index.py' first"},
    }
)
async def recommend_endpoint(
    image: Optional[UploadFile] = File(None, description="Query image to find visually similar products"),
    product_id: Optional[str] = Form(None, description="Alternative to image — find products similar to this indexed product"),
    n: int = Form(5, description="Number of similar products to return (default: 5)"),
):
    if _rec_knn is None:
        raise HTTPException(
            status_code=503,
            detail="Recommendation index not loaded. Run 'python sync_visual_index.py' first, then restart the server."
        )

    # Exactly one query source: an uploaded image, or an indexed product id.
    has_image = image is not None and (image.filename or "").strip() != ""
    has_pid = bool((product_id or "").strip())
    if has_image == has_pid:  # neither, or both
        raise HTTPException(
            status_code=400,
            detail="Provide exactly one of: an 'image' file OR a 'product_id'.",
        )

    def _extract_features(img_bytes: bytes):
        from tensorflow.keras.preprocessing import image as keras_image
        from tensorflow.keras.applications.resnet50 import preprocess_input
        import io as _io
        model = _get_rec_model()
        img = keras_image.load_img(_io.BytesIO(img_bytes), target_size=(224, 224))
        arr = keras_image.img_to_array(img)
        arr = np.expand_dims(arr, axis=0)
        arr = preprocess_input(arr)
        features = model.predict(arr, verbose=0).flatten()
        return features / np.linalg.norm(features)

    exclude_pid = None
    if has_image:
        if not image.content_type or not image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="File must be an image (JPEG, PNG, WebP).")
        img_bytes = await image.read()
        # Run CPU-heavy ResNet50 inference in a thread so the async server stays responsive.
        query_features = await asyncio.to_thread(_extract_features, img_bytes)
    else:
        # product_id path — reuse the stored fingerprint; if the product isn't
        # indexed yet, extract one on the fly from its cover image.
        product_id = product_id.strip()
        exclude_pid = product_id  # don't return the query product as its own match
        import visual_index
        stored = await visual_index.fetch_embedding(product_id)
        if stored is not None:
            query_features = stored
        else:
            cover = await visual_index.fetch_cover_image(product_id)
            if not cover:
                raise HTTPException(status_code=404, detail=f"Product '{product_id}' not found.")
            try:
                async with httpx.AsyncClient(timeout=15) as _c:
                    resp = await _c.get(cover)
                    resp.raise_for_status()
            except Exception:
                raise HTTPException(status_code=502, detail="Could not fetch the product's image.")
            query_features = await asyncio.to_thread(_extract_features, resp.content)
            # Cache it so the next query for this product is instant (no download/inference).
            try:
                await visual_index.save_embedding(product_id, cover, query_features)
            except Exception as _e:
                print(f"[recommend] embedding cache failed (non-fatal): {_e}")

    # Ask for one extra when excluding the query product, so we still return n.
    want = n + (1 if exclude_pid else 0)
    actual_n = min(want, len(_rec_embeddings))
    distances, indices = _rec_knn.kneighbors([query_features], n_neighbors=actual_n)

    # Legacy pickle index without product ids — return image URLs only.
    if not _rec_product_ids:
        results = [
            {
                "rank": rank,
                "image_url": _resolve_image_url(_rec_filenames[file_idx]),
                "distance": round(float(dist), 4),
            }
            for rank, (file_idx, dist) in enumerate(zip(indices[0], distances[0]), start=1)
        ]
        return JSONResponse({"results": results})

    # Matched product ids in nearest-first order, dropping the query product
    # itself (a product_id query would otherwise return itself as the top hit).
    ordered = []
    for file_idx, dist in zip(indices[0], distances[0]):
        pid = str(_rec_product_ids[file_idx])
        if exclude_pid and pid == exclude_pid:
            continue
        ordered.append((pid, round(float(dist), 4)))
    ordered = ordered[:n]

    # Enrich with FRESH product data from the DB. Products hidden or deleted
    # since indexing simply won't come back and are dropped from the results.
    import visual_index
    cards = await visual_index.fetch_product_cards([pid for pid, _ in ordered])

    results = []
    rank = 1
    for pid, dist in ordered:
        card = cards.get(pid)
        if card is None:
            continue  # no longer visible — skip
        results.append({"rank": rank, "distance": dist, "product": card})
        rank += 1

    return JSONResponse({"success": True, "count": len(results), "results": results})


@app.post(
    "/recommend/reload",
    tags=["Recommendations"],
    summary="Reload the visual-search index from the DB (after a sync)",
    description="""
Reloads the in-memory visual-search index from the `chatbot_visual_index`
table — so a nightly `sync_visual_index.py` run becomes live **without
restarting** the server.

Call this right after the sync job finishes. Returns the number of
products now indexed.

Requires a valid Bearer token (should be restricted to an admin/service
account in production).
""",
    responses={
        200: {
            "content": {"application/json": {"example": {"success": True, "indexed": 12}}}
        }
    },
)
async def recommend_reload(user: AuthUser = Depends(require_user)):
    try:
        await load_recommendation_index()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Index reload failed: {e}")

    count = len(_rec_embeddings) if _rec_embeddings is not None else 0
    print(f"[recommend] Index reloaded via API: {count} products indexed.")
    return JSONResponse({"success": True, "indexed": count})


# ---------------- SELLER ADD-ITEM CHAT API (single unified endpoint) ----------------
@app.post(
    "/seller/chat",
    response_model=SellerChatResponse,
    tags=["Seller Chat"],
    summary="Seller add-item chatbot — full listing flow with image analysis",
    description="""
## Overview

Single endpoint that drives the **complete seller listing journey** conversationally.
Every turn returns a `reply` (chat bubble) and a `ui` block that tells the frontend
which interactive widget to render.

The seller's Bearer `token` is sent with every request and is used as the session key.

---

## Complete Flow — Step by Step

### STEP 0 — Start or Resume (first message)

**Trigger phrases (generic — shows drafts)**
> "I want to add an item", "help me sell", "I want to list something"

**What happens:** AI calls `check_draft_listings`

**Response `ui.type` → `draft_selection`**
```json
{
  "type": "draft_selection",
  "title": "Your Draft Listings",
  "items": [
    { "id": "<draftId>", "label": "Draft listing", "subtitle": "Step 3 — Jackets" },
    { "id": "new",       "label": "Start New Listing", "subtitle": "Upload new photos" }
  ]
}
```

**ui_selection to send when user taps:**
```json
// Tap an existing draft
{ "type": "draft_selected", "draftId": "<uuid>" }

// Tap "Start New Listing"
{ "type": "new_listing" }
```

---

### STEP 0b — Skip Drafts, Start New Immediately

**Trigger phrases (must contain "new" or "another")**
> "I want to add a NEW item", "list a new jacket", "add another item"

**What happens:** AI calls `start_new_item` → session is cleared

**Response `ui.type` → `image_upload`** (no draft list shown)

---

### STEP 1 — Upload Product Photos

**Response `ui.type` → `image_upload`**
```json
{
  "type": "image_upload",
  "title": "Upload Product Photos",
  "input": { "minFiles": 1, "maxFiles": 2, "accept": "image/*" }
}
```

**How to send images:**
Attach 1–2 images as multipart files in the `images` field on the SAME request.
Send `message = "here are my photos"` (or any text). No `ui_selection` needed.

---

### STEP 2 — AI Detection Preview

After images are uploaded, the backend runs GPT-4o Vision and saves
`create_draft → upload_images → save_category → save_brand → save_description`
automatically. The detected values are shown for review.

**Response `ui.type` → `confirmation_preview`**
```json
{
  "type": "confirmation_preview",
  "title": "AI Detected",
  "items": [
    { "id": "brand",       "label": "Brand",       "subtitle": "Gucci",   "value": "<brandId>",    "editable": true },
    { "id": "category",    "label": "Category",    "subtitle": "Jackets", "value": "<categoryId>", "editable": true },
    { "id": "description", "label": "Description", "subtitle": "...",     "value": "...",          "editable": true }
  ]
}
```

**ui_selection to send when user wants to change brand:**
```json
{ "type": "brand_selection", "brandId": "<uuid>" }
```
→ Response `ui.type` → `confirmation_preview` (updated values)

**ui_selection to send when user wants to change category:**
```json
{ "type": "category_selection", "categoryId": "<uuid>" }
```
→ Response `ui.type` → `confirmation_preview` (updated values)

**If seller says "looks good" / "correct" / any confirmation text:**
No `ui_selection` needed — send as plain `message`.
→ Response `ui.type` → `condition_selection`

---

### STEP 2b — Change Brand (fetch brand list)

If the seller asks to change the brand (e.g. "change brand", "wrong brand"):

**Response `ui.type` → `brand_selection`**
```json
{
  "type": "brand_selection",
  "title": "Select Brand",
  "items": [
    { "id": "<uuid>", "label": "Gucci",  "value": "<uuid>" },
    { "id": "<uuid>", "label": "Prada",  "value": "<uuid>" }
  ],
  "input": { "fieldName": "brandSearch", "inputType": "search", "placeholder": "Search brands..." }
}
```

**ui_selection to send when user taps a brand:**
```json
{ "type": "brand_selection", "brandId": "<uuid>" }
```
→ Response `ui.type` → `confirmation_preview`

---

### STEP 2c — Change Category (fetch category list)

If the seller asks to change the category:

**Response `ui.type` → `category_selection`**
```json
{
  "type": "category_selection",
  "title": "Select Category",
  "items": [
    { "id": "<leafId>", "label": "Jackets",  "subtitle": "Jacket & Coat" },
    { "id": "<leafId>", "label": "Sneakers", "subtitle": "Shoes" }
  ],
  "input": { "fieldName": "categorySearch", "inputType": "search" }
}
```

**ui_selection to send when user taps a category:**
```json
{ "type": "category_selection", "categoryId": "<leafCategoryId>" }
```
→ Response `ui.type` → `confirmation_preview`

---

### STEP 3 — Item Condition

**Response `ui.type` → `condition_selection`**
```json
{
  "type": "condition_selection",
  "title": "Item Condition",
  "items": [
    { "id": "new_with_tags", "label": "New with tags", "subtitle": "Never worn, original tags attached" },
    { "id": "like_new",      "label": "Like New",      "subtitle": "Worn once or twice, no visible defects" },
    { "id": "good",          "label": "Good",          "subtitle": "Minor signs of wear" },
    { "id": "fair",          "label": "Fair",          "subtitle": "Visible wear, priced accordingly" },
    { "id": "skip",          "label": "Skip",          "subtitle": "I'll add this later", "value": "skip" }
  ]
}
```

**How to respond:** Send the condition as plain `message` (e.g. "Like New") or
send a `ui_selection` if using chip UI (backend handles both).

→ Response `ui.type` → `text_input` (condition note prompt)

---

### STEP 3b — Condition Note (Optional)

**Response `ui.type` → `text_input`**
```json
{
  "type": "text_input",
  "title": "Condition Note (Optional)",
  "input": {
    "fieldName": "conditionNote",
    "inputType": "textarea",
    "placeholder": "e.g. Minor wear on sleeves",
    "hint": "Say 'skip' to leave blank"
  }
}
```

**How to respond:** Send typed note or "skip" as plain `message`.

---

### STEP 4 — Size (Optional)

**Response `ui.type` → `attribute_selection`**
```json
{
  "type": "attribute_selection",
  "title": "Select Size",
  "items": [
    { "id": "skip", "label": "Skip", "value": "skip" }
  ],
  "input": { "attributeId": "<uuid>", "attributeName": "Size" }
}
```

**How to respond:** Send size as plain `message` (e.g. "M", "38") or "skip".

---

### STEP 5 — Price

**Response `ui.type` → `text_input`**
```json
{
  "type": "text_input",
  "title": "Set Your Price",
  "input": {
    "fieldName": "price",
    "inputType": "number",
    "placeholder": "Enter price (e.g. 3200)",
    "hint": "Numbers only"
  }
}
```

**How to respond:** Send price as plain `message` (e.g. "3200").

---

### STEP 6 — Pickup Address

**Response `ui.type` → `address_selection`**
```json
{
  "type": "address_selection",
  "title": "Select Pickup Address",
  "items": [
    {
      "id": "<uuid>",    "label": "Jane Doe",
      "subtitle": "123 Market Street, New York",
      "value": "<uuid>", "editable": false,
      "fullName": "Jane Doe", "phoneNumber": "+1...",
      "addressLine1": "123 Market Street", "city": "New York",
      "state": "NY", "postalCode": "10001", "country": "US"
    },
    { "id": "add_new", "label": "Add New Address", "subtitle": "Save a new pickup address" },
    { "id": "skip",    "label": "Skip",            "subtitle": "I'll add this later" }
  ],
  "input": { "fieldName": "addressSearch", "inputType": "search", "placeholder": "Search your addresses..." }
}
```

**ui_selection — tap a saved address:**
```json
{ "type": "address_selection", "addressId": "<uuid>" }
```

**ui_selection — tap "Add New Address":**
```json
{ "type": "add_new_address" }
```
→ Response `ui.type` → `add_address_form`

**ui_selection — skip:**
```json
{ "type": "address_selection", "addressId": "skip" }
```

---

### STEP 6b — Add New Address Form

**Response `ui.type` → `add_address_form`**
```json
{
  "type": "add_address_form",
  "title": "Add New Address",
  "input": {
    "fields": [
      { "fieldName": "fullName",     "inputType": "text",   "placeholder": "Full Name",      "required": true },
      { "fieldName": "phoneNumber",  "inputType": "tel",    "placeholder": "Phone (+1...)",  "required": true },
      { "fieldName": "addressLine1", "inputType": "text",   "placeholder": "Street Address", "required": true },
      { "fieldName": "addressLine2", "inputType": "text",   "placeholder": "Apt, Suite",     "required": false },
      { "fieldName": "city",         "inputType": "text",   "placeholder": "City",           "required": true },
      { "fieldName": "state",        "inputType": "text",   "placeholder": "State / Province","required": true },
      { "fieldName": "postalCode",   "inputType": "text",   "placeholder": "Postal Code",    "required": true },
      { "fieldName": "country",      "inputType": "text",   "placeholder": "Country",        "required": true },
      { "fieldName": "isDefault",    "inputType": "toggle", "placeholder": "Set as default", "required": false }
    ]
  }
}
```

**ui_selection — submit new address form:**
```json
{
  "type": "address_created",
  "fullName":     "John Doe",
  "phoneNumber":  "+15551234567",
  "addressLine1": "456 Park Ave",
  "addressLine2": "Apt 7",
  "city":         "New York",
  "state":        "NY",
  "postalCode":   "10022",
  "country":      "US",
  "isDefault":    false
}
```

---

### STEP 7 — Pre-Submit Confirmation

When all fields are collected, AI asks "Ready to submit or save as draft?"

**Response `ui.type` → `submit_confirmation`**
```json
{
  "type": "submit_confirmation",
  "title": "What Next?",
  "items": [
    { "id": "submit", "label": "Submit Now",     "subtitle": "Send for review",  "value": "submit" },
    { "id": "draft",  "label": "Save as Draft",  "subtitle": "Submit it later",  "value": "draft"  }
  ]
}
```

**How to respond:** Send "submit" or "yes" as plain `message`.
The AI calls `submit_listing` only after explicit confirmation.

---

### STEP 8 — Post-Submit

After the listing is submitted:

**Response `ui.type` → `post_submit`**
```json
{
  "type": "post_submit",
  "title": "What would you like to do next?",
  "items": [
    { "id": "add_new_item", "label": "Add New Item",         "subtitle": "List another product",     "value": "add_new_item" },
    { "id": "view_drafts",  "label": "Continue with Drafts", "subtitle": "Pick up where you left off","value": "view_drafts"  }
  ]
}
```

**ui_selection — add another new item:**
```json
{ "type": "add_new_item" }
```
→ Session cleared → Response `ui.type` → `image_upload`

**ui_selection — go to drafts:**
```json
{ "type": "view_drafts" }
```
→ Session cleared → Response `ui.type` → `draft_selection`

---

## Error Case — Image Upload Failed

If `create_draft` or `upload_images` fails (network error, API 4xx/5xx):

**Response `ui.type` → `image_upload`** (retry prompt)
```json
{
  "reply": "Something went wrong uploading your photos. Please try again.",
  "current_step": 0,
  "ui": { "type": "image_upload", ... }
}
```

---

## ui_selection Reference Table

Send `ui_selection` only when the seller taps a chip/button in the UI widget.
For `text_input`, `attribute_selection`, and `submit_confirmation` the seller responds via plain **text `message`** — no `ui_selection` needed.

| ui.type shown         | User action                  | ui_selection payload to send                                        |
|-----------------------|------------------------------|---------------------------------------------------------------------|
| `draft_selection`     | Tap a draft                  | `{"type":"draft_selection","draftId":"<uuid>"}`                     |
| `draft_selection`     | Tap "Start New Listing"      | `{"type":"new_listing"}`                                            |
| `confirmation_preview`| Tap to change brand          | `{"type":"brand_selection","brandId":"<uuid>"}`                     |
| `confirmation_preview`| Tap to change category       | `{"type":"category_selection","categoryId":"<uuid>"}`               |
| `brand_selection`     | Tap a brand chip             | `{"type":"brand_selection","brandId":"<uuid>"}`                     |
| `category_selection`  | Tap a category chip          | `{"type":"category_selection","categoryId":"<uuid>"}`               |
| `condition_selection` | Tap a condition chip         | `{"type":"condition_selection","conditionId":"<uuid>"}`             |
| `address_selection`   | Tap a saved address          | `{"type":"address_selection","addressId":"<uuid>"}`                 |
| `address_selection`   | Tap "Add New Address"        | `{"type":"address_selection","addressId":"add_new"}`                |
| `address_selection`   | Tap "Skip"                   | `{"type":"address_selection","addressId":"skip"}`                   |
| `post_submit`         | Tap "Add New Item"           | `{"type":"add_new_item"}`                                           |
| `post_submit`         | Tap "Continue with Drafts"   | `{"type":"view_drafts"}`                                            |

> **Note — Add New Address flow:** Tapping "Add New Address" starts a conversational
> address collection. The backend asks one field at a time via `text_input` widgets
> (full name → phone → street → apt → city → state → postal code → country).
> The seller responds to each with a plain `message`. No form widget is shown.

---

## STEP 3 — Condition Selection (updated)

Condition chips are fetched live from the API. The real IDs must be sent back.

**Response `ui.type` → `condition_selection`**
```json
{
  "type": "condition_selection",
  "title": "Item Condition",
  "items": [
    { "id": "<uuid>", "label": "As Is",     "subtitle": "Heavily worn or damaged",    "value": "<uuid>" },
    { "id": "<uuid>", "label": "Fair",      "subtitle": "Visible wear, priced accordingly", "value": "<uuid>" },
    { "id": "<uuid>", "label": "Good",      "subtitle": "Minor signs of wear",        "value": "<uuid>" },
    { "id": "<uuid>", "label": "Very Good", "subtitle": "Light use, well maintained", "value": "<uuid>" },
    { "id": "<uuid>", "label": "Excellent", "subtitle": "Almost perfect condition",   "value": "<uuid>" },
    { "id": "<uuid>", "label": "Perfect",   "subtitle": "Never worn, perfect condition", "value": "<uuid>" }
  ]
}
```

**ui_selection when seller taps a chip:**
```json
{ "type": "condition_selection", "conditionId": "<uuid>" }
```
→ Response `ui.type` → `text_input` (condition note prompt, optional)

---

## STEP 6 — Add New Address (conversational flow)

When the seller taps "Add New Address" (`addressId: "add_new"`), the backend collects
address fields one at a time — no form widget. Each turn returns a `text_input` and
the seller replies with plain text.

**Turn sequence:**

| Turn | `ui.type`    | `ui.input.fieldName` | Question asked                                    |
|------|-------------|----------------------|---------------------------------------------------|
| 1    | `text_input` | `fullName`           | What's your full name?                            |
| 2    | `text_input` | `phoneNumber`        | What's your phone number?                         |
| 3    | `text_input` | `addressLine1`       | What's your street address?                       |
| 4    | `text_input` | `addressLine2`       | Apartment or suite number? (say "skip" to skip)   |
| 5    | `text_input` | `city`               | Which city?                                       |
| 6    | `text_input` | `state`              | State or province?                                |
| 7    | `text_input` | `postalCode`         | Postal code?                                      |
| 8    | `text_input` | `country`            | Country?                                          |
| done | `submit_confirmation` | —            | Address saved — submit now or save as draft?      |

---

## current_step Reference

| value | meaning                          |
|-------|----------------------------------|
| 0     | Start / draft check              |
| 1     | Waiting for photos               |
| 2     | Photos received / AI detection   |
| 3     | Collecting condition / details   |
| 4     | Collecting price / address       |
| 5     | Address collected                |
| 6     | Submitted                        |
    """,
    responses={
        200: {
            "description": "Successful chatbot turn — reply + UI widget",
            "content": {
                "application/json": {
                    "examples": {
                        "draft_selection": {
                            "summary": "Step 0 — Draft selection shown",
                            "value": {
                                "reply": "Looks like you've got a draft going — want to pick it up or start fresh?",
                                "listing_id": None,
                                "current_step": 0,
                                "pending_confirmation": None,
                                "ui": {
                                    "type": "draft_selection",
                                    "title": "Your Draft Listings",
                                    "items": [
                                        {"id": "abc-123", "label": "Draft listing", "subtitle": "Step 3 — Jackets", "imageUrl": None, "value": "abc-123", "editable": False},
                                        {"id": "new",     "label": "Start New Listing", "subtitle": "Upload new photos", "imageUrl": None, "value": "new", "editable": False}
                                    ],
                                    "input": None
                                }
                            }
                        },
                        "image_upload": {
                            "summary": "Step 1 — Image upload prompt",
                            "value": {
                                "reply": "Upload 1 or 2 clear photos of your item!",
                                "listing_id": None,
                                "current_step": 1,
                                "pending_confirmation": None,
                                "ui": {
                                    "type": "image_upload",
                                    "title": "Upload Product Photos",
                                    "items": [],
                                    "input": {"fieldName": None, "inputType": None, "placeholder": None, "hint": None, "minFiles": 1, "maxFiles": 2, "accept": "image/*", "attributeId": None, "attributeName": None}
                                }
                            }
                        },
                        "confirmation_preview": {
                            "summary": "Step 2 — AI detection preview",
                            "value": {
                                "reply": "Got your photos! Here's what I detected — does this look right?",
                                "listing_id": "abc-123",
                                "current_step": 2,
                                "pending_confirmation": None,
                                "ui": {
                                    "type": "confirmation_preview",
                                    "title": "AI Detected",
                                    "items": [
                                        {"id": "brand",       "label": "Brand",       "subtitle": "Gucci",   "imageUrl": None, "value": "1c99e145-...", "editable": True},
                                        {"id": "category",    "label": "Category",    "subtitle": "Jackets", "imageUrl": None, "value": "343619a8-...", "editable": True},
                                        {"id": "description", "label": "Description", "subtitle": "Classic Gucci leather jacket...", "imageUrl": None, "value": "Classic...", "editable": True}
                                    ],
                                    "input": None
                                }
                            }
                        },
                        "condition_selection": {
                            "summary": "Step 3 — Condition chips (live from API)",
                            "value": {
                                "reply": "What condition is the jacket in?",
                                "listing_id": "abc-123",
                                "current_step": 3,
                                "pending_confirmation": None,
                                "ui": {
                                    "type": "condition_selection",
                                    "title": "Item Condition",
                                    "items": [
                                        {"id": "440673e7-4a86-4973-a493-f2b0a092420a", "label": "As Is",     "subtitle": "Heavily worn or damaged",        "imageUrl": None, "value": "440673e7-4a86-4973-a493-f2b0a092420a", "editable": False},
                                        {"id": "e9b688c4-162a-42f9-9389-eed702088596", "label": "Fair",      "subtitle": "Visible wear, priced accordingly","imageUrl": None, "value": "e9b688c4-162a-42f9-9389-eed702088596", "editable": False},
                                        {"id": "b0d1378c-4940-4c87-9f5f-252e5eaf6e15", "label": "Good",      "subtitle": "Minor signs of wear",            "imageUrl": None, "value": "b0d1378c-4940-4c87-9f5f-252e5eaf6e15", "editable": False},
                                        {"id": "aed7f9b7-164e-43e7-9137-5339c1e4420b", "label": "Very Good", "subtitle": "Light use, well maintained",     "imageUrl": None, "value": "aed7f9b7-164e-43e7-9137-5339c1e4420b", "editable": False},
                                        {"id": "23651188-1295-4582-a4a9-b969641bbb45", "label": "Excellent", "subtitle": "Almost perfect condition",       "imageUrl": None, "value": "23651188-1295-4582-a4a9-b969641bbb45", "editable": False},
                                        {"id": "d450356b-48bf-430a-bb8b-f7e4dbeaf99e", "label": "Perfect",   "subtitle": "Never worn, perfect condition",  "imageUrl": None, "value": "d450356b-48bf-430a-bb8b-f7e4dbeaf99e", "editable": False}
                                    ],
                                    "input": None
                                }
                            }
                        },
                        "condition_note": {
                            "summary": "Step 3b — Condition note (after condition selected)",
                            "value": {
                                "reply": "Got it! Any condition notes you'd like to add? (e.g. minor wear on sleeves) — say 'skip' to leave blank.",
                                "listing_id": "abc-123",
                                "current_step": 3,
                                "pending_confirmation": None,
                                "ui": {
                                    "type": "text_input",
                                    "title": "Condition Note (Optional)",
                                    "items": [],
                                    "input": {"fieldName": "conditionNote", "inputType": "textarea", "placeholder": "e.g. Minor wear on sleeves", "hint": "Say 'skip' to leave blank", "minFiles": None, "maxFiles": None, "accept": None, "attributeId": None, "attributeName": None}
                                }
                            }
                        },
                        "add_new_address_step1": {
                            "summary": "Step 6a — Add new address (conversational, field 1 of 8)",
                            "value": {
                                "reply": "Sure! Let's add a new address. What's your full name?",
                                "listing_id": "abc-123",
                                "current_step": 4,
                                "pending_confirmation": None,
                                "ui": {
                                    "type": "text_input",
                                    "title": "Full Name",
                                    "items": [],
                                    "input": {"fieldName": "fullName", "inputType": "text", "placeholder": "e.g. John Doe", "hint": None, "minFiles": None, "maxFiles": None, "accept": None, "attributeId": None, "attributeName": None}
                                }
                            }
                        },
                        "price_input": {
                            "summary": "Step 5 — Price input",
                            "value": {
                                "reply": "What price would you like to list it at?",
                                "listing_id": "abc-123",
                                "current_step": 4,
                                "pending_confirmation": None,
                                "ui": {
                                    "type": "text_input",
                                    "title": "Set Your Price",
                                    "items": [],
                                    "input": {"fieldName": "price", "inputType": "number", "placeholder": "Enter price (e.g. 3200)", "hint": "Numbers only", "minFiles": None, "maxFiles": None, "accept": None, "attributeId": None, "attributeName": None}
                                }
                            }
                        },
                        "address_selection": {
                            "summary": "Step 6 — Address selection",
                            "value": {
                                "reply": "Which address should I use for pickup?",
                                "listing_id": "abc-123",
                                "current_step": 4,
                                "pending_confirmation": None,
                                "ui": {
                                    "type": "address_selection",
                                    "title": "Select Pickup Address",
                                    "items": [
                                        {"id": "b002485a-...", "label": "Jane Doe", "subtitle": "123 Market Street, New York", "imageUrl": None, "value": "b002485a-...", "editable": False},
                                        {"id": "add_new",     "label": "Add New Address", "subtitle": "Save a new pickup address", "imageUrl": None, "value": "add_new", "editable": False},
                                        {"id": "skip",        "label": "Skip",            "subtitle": "I'll add this later",       "imageUrl": None, "value": "skip",    "editable": False}
                                    ],
                                    "input": {"fieldName": "addressSearch", "inputType": "search", "placeholder": "Search your addresses...", "hint": "Type to filter by name or city", "minFiles": None, "maxFiles": None, "accept": None, "attributeId": None, "attributeName": None}
                                }
                            }
                        },
                        "submit_confirmation": {
                            "summary": "Step 7 — Pre-submit confirmation",
                            "value": {
                                "reply": "All set! Ready to submit your Gucci jacket at ₹3200, or save as a draft?",
                                "listing_id": "abc-123",
                                "current_step": 5,
                                "pending_confirmation": None,
                                "ui": {
                                    "type": "submit_confirmation",
                                    "title": "What Next?",
                                    "items": [
                                        {"id": "submit", "label": "Submit Now",    "subtitle": "Send for review",  "imageUrl": None, "value": "submit", "editable": False},
                                        {"id": "draft",  "label": "Save as Draft", "subtitle": "Submit it later",  "imageUrl": None, "value": "draft",  "editable": False}
                                    ],
                                    "input": None
                                }
                            }
                        },
                        "post_submit": {
                            "summary": "Step 8 — Post-submit options",
                            "value": {
                                "reply": "Your Gucci jacket has been submitted for review!",
                                "listing_id": "abc-123",
                                "current_step": 6,
                                "pending_confirmation": None,
                                "ui": {
                                    "type": "post_submit",
                                    "title": "What would you like to do next?",
                                    "items": [
                                        {"id": "add_new_item", "label": "Add New Item",         "subtitle": "List another product",      "imageUrl": None, "value": "add_new_item", "editable": False},
                                        {"id": "view_drafts",  "label": "Continue with Drafts", "subtitle": "Pick up where you left off", "imageUrl": None, "value": "view_drafts",  "editable": False}
                                    ],
                                    "input": None
                                }
                            }
                        },
                        "image_upload_error": {
                            "summary": "Error — image upload failed, retry prompt",
                            "value": {
                                "reply": "Something went wrong uploading your photos. Please try again.",
                                "listing_id": None,
                                "current_step": 0,
                                "pending_confirmation": None,
                                "ui": {
                                    "type": "image_upload",
                                    "title": "Upload Product Photos",
                                    "items": [],
                                    "input": {"minFiles": 1, "maxFiles": 2, "accept": "image/*"}
                                }
                            }
                        }
                    }
                }
            }
        },
        400: {"description": "Invalid image file", "content": {"application/json": {"example": {"detail": "front.jpg is not a valid image."}}}},
        401: {"description": "Missing token",      "content": {"application/json": {"example": {"detail": "token is required."}}}},
        500: {"description": "Server error",       "content": {"application/json": {"example": {"detail": "OPENAI_API_KEY not set."}}}}
    },
    openapi_extra={
        "requestBody": {
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["message", "token"],
                        "properties": {
                            "message": {
                                "type": "string",
                                "description": "Seller's text message to the chatbot.",
                                "example": "I want to add my jacket"
                            },
                            "token": {
                                "type": "string",
                                "description": "Seller Bearer token — used as session key and forwarded to all listing API calls."
                            },
                            "images": {
                                "type": "array",
                                "items": {"type": "string", "format": "binary"},
                                "minItems": 1,
                                "maxItems": 2,
                                "description": (
                                    "Optional. 1–2 product images (JPEG/PNG/WebP/HEIC). "
                                    "Only attach on the turn when the bot shows ui.type='image_upload'. "
                                    "Tip: front view + label/logo shot gives best brand detection."
                                )
                            },
                            "ui_selection": {
                                "type": "string",
                                "description": (
                                    "Optional JSON string. Send this when the seller taps a UI widget chip. "
                                    "The backend handles the selection directly — no AI involvement.\n\n"
                                    "All possible payloads:\n\n"
                                    "Draft tap:          {\"type\":\"draft_selection\",    \"draftId\":\"<uuid>\"}\n"
                                    "Start new listing:  {\"type\":\"new_listing\"}\n"
                                    "Brand tap:          {\"type\":\"brand_selection\",    \"brandId\":\"<uuid>\"}\n"
                                    "Category tap:       {\"type\":\"category_selection\", \"categoryId\":\"<uuid>\"}\n"
                                    "Condition tap:      {\"type\":\"condition_selection\", \"conditionId\":\"<uuid>\"}\n"
                                    "Address tap:        {\"type\":\"address_selection\",  \"addressId\":\"<uuid>\"}\n"
                                    "Add new address:    {\"type\":\"address_selection\",  \"addressId\":\"add_new\"}\n"
                                    "Skip address:       {\"type\":\"address_selection\",  \"addressId\":\"skip\"}\n"
                                    "Post-submit new:    {\"type\":\"add_new_item\"}\n"
                                    "Post-submit drafts: {\"type\":\"view_drafts\"}\n\n"
                                    "NOTE — Add New Address: sends one field at a time via text_input widgets. "
                                    "No form submission payload needed — the seller answers each question as a plain message."
                                ),
                                "example": "{\"type\":\"condition_selection\",\"conditionId\":\"b0d1378c-4940-4c87-9f5f-252e5eaf6e15\"}"
                            }
                        }
                    }
                }
            }
        }
    }
)
async def seller_chat_endpoint(
    message: str = Form(..., description="Seller's message"),
    user_id: Optional[str] = Form(None, description="Seller's user ID — used to fetch name via GET /api/v1/users/{id}"),
    conversation_id: Optional[str] = Form(
        None,
        description=(
            "Optional UUID of an existing chat. Omit (or leave empty) to start a fresh "
            "conversation — the server will generate a new id and return it in the response. "
            "On follow-up turns send back the value the server returned to keep messages "
            "in the same chat."
        ),
    ),
    images: Optional[List[UploadFile]] = File(None, description="Optional 1–2 product images"),
    authorization: Optional[str] = Header(None, description="Bearer token — format: 'Bearer <token>'"),
    ui_selection: Optional[str] = Form(
        None,
        description=(
            "Optional. JSON string sent when the seller taps a UI widget chip. "
            "The backend handles it directly — GPT never sees the option list.\n\n"
            "Payloads by widget type:\n"
            '  Draft tap:      {"type":"draft_selection",    "draftId":"<uuid>"}\n'
            '  New listing:    {"type":"new_listing"}\n'
            '  Brand tap:      {"type":"brand_selection",    "brandId":"<uuid>"}\n'
            '  Category tap:   {"type":"category_selection", "categoryId":"<uuid>"}\n'
            '  Condition tap:  {"type":"condition_selection","conditionId":"<uuid>"}\n'
            '  Address tap:    {"type":"address_selection",  "addressId":"<uuid>"}\n'
            '  Add new addr:   {"type":"address_selection",  "addressId":"add_new"}\n'
            '  Skip address:   {"type":"address_selection",  "addressId":"skip"}\n'
            '  Post-submit new:    {"type":"add_new_item"}\n'
            '  Post-submit drafts: {"type":"view_drafts"}'
        )
    )
):
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY environment variable is not set.")

    # Extract token from Authorization header: "Bearer <token>"
    if not authorization or not authorization.strip():
        raise HTTPException(status_code=401, detail="Authorization header is required. Format: 'Bearer <token>'")

    if authorization.strip().lower().startswith("bearer "):
        token = authorization.strip()[7:].strip()
    else:
        token = authorization.strip()

    if not token:
        raise HTTPException(status_code=401, detail="Bearer token is empty.")

    # ── Parse ui_selection JSON string (from widget tap) ──
    parsed_ui_selection = None
    if ui_selection and ui_selection.strip():
        try:
            import json as _json
            parsed_ui_selection = _json.loads(ui_selection)
        except Exception:
            raise HTTPException(status_code=400, detail="ui_selection must be valid JSON.")

    # ── If images were attached this turn, run analysis internally ──
    image_analysis = None
    image_tuples = None
    if images:
        # Filter out empty file slots (Swagger sends an empty UploadFile when no file chosen)
        real_images = [img for img in images if img and img.filename]

        if real_images:
            if len(real_images) > 2:
                raise HTTPException(
                    status_code=400,
                    detail="Maximum 2 images allowed per turn."
                )

            for img in real_images:
                if not img.content_type or not img.content_type.startswith("image/"):
                    raise HTTPException(
                        status_code=400,
                        detail=f"'{img.filename}' is not a valid image. Use JPEG, PNG, or WebP."
                    )

            try:
                image_tuples = []
                for img in real_images:
                    img_bytes = await img.read()
                    image_tuples.append((img_bytes, img.content_type))

                image_analysis = await analyze_product_image(
                    images=image_tuples,
                    token=token
                )

                if "error" in image_analysis:
                    raise HTTPException(status_code=500, detail=image_analysis["error"])

            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Image analysis failed: {str(e)}")

    # ── Run the chatbot (with or without image analysis) ──
    try:
        result = await call_seller_openai(
            user_message=message,
            token=token,
            user_id=user_id.strip() if user_id else None,
            image_analysis=image_analysis,
            images=image_tuples,
            ui_selection=parsed_ui_selection,
            conversation_id=conversation_id.strip() if conversation_id else None,
        )

        return SellerChatResponse(
            reply=result.get("reply", ""),
            conversation_id=result.get("conversation_id"),
            listing_id=result.get("listing_id"),
            current_step=result.get("current_step"),
            pending_confirmation=result.get("pending_confirmation"),
            ui=result.get("ui")
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------- SELLER CHAT HISTORY APIs ----------------

def _extract_bearer_token(authorization: Optional[str]) -> str:
    """Pull the Bearer token off the Authorization header. Raises 401 on failure."""
    if not authorization or not authorization.strip():
        raise HTTPException(status_code=401, detail="Authorization header is required. Format: 'Bearer <token>'")
    raw = authorization.strip()
    token = raw[7:].strip() if raw.lower().startswith("bearer ") else raw
    if not token:
        raise HTTPException(status_code=401, detail="Bearer token is empty.")
    return token


async def _resolve_seller_user_id(token: str, user_id_hint: Optional[str]) -> str:
    """
    Get the seller's user_id either from the explicit query param or by
    calling GET /api/v1/users/me with the token. 401 if neither works.
    """
    from chatbot.openai_functions.seller.handlers import fetch_user_info

    if user_id_hint and user_id_hint.strip():
        return user_id_hint.strip()
    try:
        info = await fetch_user_info(token, user_id=None)
        uid = (info or {}).get("user_id")
        if uid:
            return uid
    except Exception as e:
        print(f"[history-api] fetch_user_info failed: {e}")
    raise HTTPException(status_code=401, detail="Could not resolve user_id from token. Pass user_id explicitly.")


def _parse_conv_id_or_400(raw: str) -> uuid.UUID:
    from chatbot.openai_functions.seller import history_db as _hdb
    parsed = _hdb.parse_conversation_id(raw)
    if parsed is None:
        raise HTTPException(status_code=400, detail="conversation_id must be a valid UUID.")
    return parsed


@app.get(
    "/seller/conversations",
    tags=["Seller Chat"],
    summary="List a seller's chat history",
    description="""
Returns this seller's past `/seller/chat` conversations, newest-first.

## Required
- **Authorization** header — `Bearer <token>`. Results are scoped to the token's user — no `user_id` is accepted.

## Optional
- `limit` — page size, 1–100, default 20.
- `offset` — page offset, default 0.

## Item fields

| Field | Description |
|---|---|
| `id` | UUID of the conversation. Pass to `/seller/chat` as `conversation_id` to keep chatting in it, or to `GET /seller/conversations/{id}` to read the transcript. |
| `title` | Auto-generated from `brandName + leafCategoryName` once the image analysis detects them (e.g. `"Gucci Knitwear"`). May be `null` for brand-new chats. |
| `listing_id` | UUID of the draft listing produced by this chat, if any. `null` until the seller starts listing. |
| `created_at` / `updated_at` | ISO 8601 timestamps. The list is sorted by `updated_at DESC`. |
| `message_count` | Total user+assistant messages stored for the chat. |
| `last_preview` | First 160 chars of the most recent message — useful for the sidebar preview. |

## Status codes
- `200` — list returned (may be empty).
- `400` — `user_id` query parameter is missing or empty.
- `401` — Bearer token missing.
- `422` — `user_id` query parameter omitted entirely (FastAPI default).
""",
    responses={
        200: {
            "description": "List of conversations (newest-first).",
            "content": {
                "application/json": {
                    "example": {
                        "items": [
                            {
                                "id":            "e3256aeb-cbf4-4ab5-87e2-05fff36fcdea",
                                "title":         "Louis Vuitton Jackets",
                                "listing_id":    "2262fb36-dae4-461e-a9a1-bf736629e479",
                                "created_at":    "2026-06-10T09:44:40.445003+00:00",
                                "updated_at":    "2026-06-10T09:44:48.142302+00:00",
                                "message_count": 2,
                                "last_preview":  "Hey Jane! Just checking in — does everything look good with the details for your Louis Vuitton jacket?"
                            },
                            {
                                "id":            "0905c0ad-7c66-48d0-9f39-ea527ef5df23",
                                "title":         None,
                                "listing_id":    None,
                                "created_at":    "2026-06-10T09:41:16.751129+00:00",
                                "updated_at":    "2026-06-10T09:41:21.232492+00:00",
                                "message_count": 2,
                                "last_preview":  "Hey Jane! How's it going? Looking to list something today?"
                            }
                        ],
                        "limit":  20,
                        "offset": 0,
                        "count":  2
                    }
                }
            }
        },
        400: {
            "description": "user_id query parameter missing or empty.",
            "content": {"application/json": {"example": {"detail": "user_id query parameter is required."}}}
        },
        401: {
            "description": "Bearer token missing or empty.",
            "content": {"application/json": {"example": {"detail": "Authorization header is required. Format: 'Bearer <token>'"}}}
        },
    },
)
async def seller_list_conversations(
    limit: int = 20,
    offset: int = 0,
    user: AuthUser = Depends(require_user),
):
    from chatbot.openai_functions.seller import history_db as _hdb

    uid = user.user_id  # from the token, not the client
    if not uid:
        raise HTTPException(status_code=400, detail="user_id query parameter is required.")
    limit  = max(1, min(int(limit), 100))
    offset = max(0, int(offset))

    rows = await _hdb.list_conversations(uid, limit=limit, offset=offset)
    items = [
        {
            "id":            str(r["id"]),
            "title":         r["title"],
            "listing_id":    r["listing_id"],
            "created_at":    r["created_at"].isoformat() if r.get("created_at") else None,
            "updated_at":    r["updated_at"].isoformat() if r.get("updated_at") else None,
            "message_count": r["message_count"],
            "last_preview":  (r["last_preview"][:160] if r.get("last_preview") else None),
        }
        for r in rows
    ]
    return {"items": items, "limit": limit, "offset": offset, "count": len(items)}


@app.get(
    "/seller/conversations/{conversation_id}",
    tags=["Seller Chat"],
    summary="Get one chat conversation with all its messages",
    description="""
Loads the full transcript for one chat the seller owns so the frontend can
re-render the past conversation in the chat pane.

## Required
- **Authorization** header — `Bearer <token>`.
- `conversation_id` (path) — UUID returned from `/seller/chat` or `/seller/conversations`.
- `user_id` (query) — owner of the chat. **Use the same `user_id` the frontend sends to `/seller/chat`** — otherwise the row will not be found and you'll get `404`.

## Message fields

| Field | Description |
|---|---|
| `id` | Monotonic message id (BIGSERIAL). |
| `role` | `"user"` or `"assistant"`. |
| `content` | Plain-text message body. |
| `ui_json` | The full `ui` widget the assistant returned that turn (same shape as the `ui` field on `/seller/chat`). `null` for pure text turns. |
| `tool_calls_json` | Array of backend tool names that ran that turn (e.g. `["fetch_categories"]`). `null` if no tools ran. |
| `created_at` | ISO 8601 timestamp. |

Messages are returned oldest-first so the frontend can render them top-to-bottom.

## Status codes
- `200` — conversation + messages returned.
- `400` — `conversation_id` is not a valid UUID **or** `user_id` is missing.
- `401` — Bearer token missing.
- `404` — no conversation with that `id` owned by this `user_id`.
""",
    responses={
        200: {
            "description": "Full transcript of one conversation.",
            "content": {
                "application/json": {
                    "example": {
                        "conversation": {
                            "id":         "cfd371ca-14a6-4ac9-954c-03166a94f096",
                            "title":      "Louis Vuitton Jackets",
                            "listing_id": "2d353ec6-95b8-4157-afea-23be6e58223f",
                            "created_at": "2026-06-10T09:41:37.603682+00:00",
                            "updated_at": "2026-06-10T09:43:03.199322+00:00"
                        },
                        "messages": [
                            {
                                "id":              1,
                                "role":            "user",
                                "content":         "I want to list a new item",
                                "ui_json":         None,
                                "tool_calls_json": None,
                                "created_at":      "2026-06-10T09:41:37.603682+00:00"
                            },
                            {
                                "id":              2,
                                "role":            "assistant",
                                "content":         "Here are the condition options for your jacket: As Is, Fair, Good, Very Good, Excellent, and Perfect. Which one fits your jacket best?",
                                "ui_json":         {"type": "condition_selection", "title": "Item Condition", "items": [], "input": None},
                                "tool_calls_json": ["fetch_conditions"],
                                "created_at":      "2026-06-10T09:41:40.123456+00:00"
                            }
                        ]
                    }
                }
            }
        },
        400: {
            "description": "Invalid input.",
            "content": {"application/json": {"examples": {
                "missing_user_id":   {"value": {"detail": "user_id query parameter is required."}},
                "invalid_uuid":      {"value": {"detail": "conversation_id must be a valid UUID."}}
            }}}
        },
        401: {
            "description": "Bearer token missing or empty.",
            "content": {"application/json": {"example": {"detail": "Authorization header is required. Format: 'Bearer <token>'"}}}
        },
        404: {
            "description": "No conversation with that id owned by this user.",
            "content": {"application/json": {"example": {"detail": "Conversation not found."}}}
        },
    },
)
async def seller_get_conversation(
    conversation_id: str,
    user: AuthUser = Depends(require_user),
):
    from chatbot.openai_functions.seller import history_db as _hdb

    uid = user.user_id  # from the token, not the client
    conv_id = _parse_conv_id_or_400(conversation_id)

    conv = await _hdb.get_conversation(conv_id, uid)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    msgs = await _hdb.get_messages(conv_id)
    return {
        "conversation": {
            "id":          str(conv["id"]),
            "title":       conv["title"],
            "listing_id":  conv["listing_id"],
            "created_at":  conv["created_at"].isoformat() if conv.get("created_at") else None,
            "updated_at":  conv["updated_at"].isoformat() if conv.get("updated_at") else None,
        },
        "messages": [
            {
                "id":              m["id"],
                "role":            m["role"],
                "content":         m["content"],
                "ui_json":         m.get("ui_json"),
                "tool_calls_json": m.get("tool_calls_json"),
                "created_at":      m["created_at"].isoformat() if m.get("created_at") else None,
            }
            for m in msgs
        ],
    }


@app.delete(
    "/seller/conversations/{conversation_id}",
    tags=["Seller Chat"],
    status_code=204,
    summary="Delete one seller chat and all its messages",
    description="""
Permanently deletes a seller conversation and every message belonging to it
(via `ON DELETE CASCADE`).

## Required
- **Authorization** header — `Bearer <token>`.
- `conversation_id` (path) — UUID of the chat to delete.
- `user_id` (query) — the chat must belong to this user. The delete is
  owner-scoped — a wrong `user_id` returns `404` and changes nothing.

## Status codes
- `204` — deleted (no body returned).
- `400` — `conversation_id` is not a valid UUID **or** `user_id` is missing.
- `401` — Bearer token missing.
- `404` — no conversation with that `id` owned by this `user_id`.
""",
    responses={
        204: {"description": "Conversation deleted (no body)."},
        400: {
            "description": "Invalid input.",
            "content": {"application/json": {"examples": {
                "missing_user_id":   {"value": {"detail": "user_id query parameter is required."}},
                "invalid_uuid":      {"value": {"detail": "conversation_id must be a valid UUID."}}
            }}}
        },
        401: {
            "description": "Bearer token missing or empty.",
            "content": {"application/json": {"example": {"detail": "Authorization header is required. Format: 'Bearer <token>'"}}}
        },
        404: {
            "description": "No conversation with that id owned by this user.",
            "content": {"application/json": {"example": {"detail": "Conversation not found."}}}
        },
    },
)
async def seller_delete_conversation(
    conversation_id: str,
    user: AuthUser = Depends(require_user),
):
    from chatbot.openai_functions.seller import history_db as _hdb

    uid = user.user_id  # from the token, not the client
    conv_id = _parse_conv_id_or_400(conversation_id)

    deleted = await _hdb.delete_conversation(conv_id, uid)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return None


# ---------------- SELLER ANALYZE-IMAGE API ----------------
@app.post(
    "/seller/analyze-image",
    response_model=ImageAnalysisResponse,
    tags=["Seller Chat"],
    summary="Analyze product image(s) before starting the listing chat",
    description="""
    Upload 1 or 2 product images and get back AI-detected listing fields.

    ## What this does
    - Fetches the platform brand + category catalog
    - Runs GPT-4o Vision on the uploaded image(s)
    - Returns matched `brandId`, `categoryId`, `leafCategoryId`, `description`, and `attributes`
    - Lists which fields were auto-detected and which the seller must fill in manually

    ## Tip
    Pass **2 images** for best results: a front view and a close-up of the brand label.

    ## How to use the result
    Pass the full JSON response from this endpoint into the `image_analysis` field of
    `POST /seller/chat` on the turn when the seller uploads photos. The chatbot will
    use the detected fields as a starting point and ask only for what's missing.

    ## Optional fields
    `condition`, `size`, and `address` are **optional** — the seller can skip them
    and still submit the listing.
    """,
    responses={
        200: {
            "description": "Image analyzed — detected fields + list of missing fields returned",
            "content": {
                "application/json": {
                    "example": {
                        "brandId": "1c99e145-3e7e-4ad6-b1f2-60ff9733808c",
                        "brandName": "Gucci",
                        "categoryId": "37497686-b1f0-4b0c-9c0c-7e1d52dab9cb",
                        "categoryName": "Jacket & Coat",
                        "leafCategoryId": "343619a8-347d-4cfa-8ee9-3e537527b56b",
                        "leafCategoryName": "Jackets",
                        "description": "A classic black Gucci leather jacket with signature hardware.",
                        "attributes": [],
                        "confidence": "high",
                        "reasoning": "Identified GG logo on the label and matched to Jackets category.",
                        "auto_detected": [
                            {"field": "brand", "label": "Brand", "value": "Gucci", "id": "1c99e145-..."},
                            {"field": "category", "label": "Category", "value": "Jackets", "id": "343619a8-..."}
                        ],
                        "missing_fields": [
                            {"field": "condition", "label": "Condition", "reason": "...", "inputType": "select", "options": ["New with tags", "Like New", "Good", "Fair"], "required": False},
                            {"field": "price",     "label": "Price",     "reason": "...", "inputType": "number", "required": True},
                            {"field": "address",   "label": "Address",   "reason": "...", "inputType": "select", "required": False}
                        ],
                        "requires_confirmation": True,
                        "confirmation_message": "Please review the details above. Fill in the missing fields, then confirm to save your listing."
                    }
                }
            }
        },
        400: {
            "description": "Invalid image or wrong image count",
            "content": {"application/json": {"example": {"detail": "'front.jpg' is not a valid image. Use JPEG, PNG, or WebP."}}}
        },
        401: {
            "description": "Missing or empty token",
            "content": {"application/json": {"example": {"detail": "token is required."}}}
        },
        500: {
            "description": "AI analysis failed",
            "content": {"application/json": {"example": {"detail": "Image analysis failed: ..."}}}
        }
    },
    openapi_extra={
        "requestBody": {
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["token", "images"],
                        "properties": {
                            "token": {
                                "type": "string",
                                "description": "Seller Bearer token for API authentication"
                            },
                            "images": {
                                "type": "array",
                                "items": {"type": "string", "format": "binary"},
                                "minItems": 1,
                                "maxItems": 2,
                                "description": "1 or 2 product images (JPEG/PNG/WebP). Front view + label shot gives best results."
                            }
                        }
                    }
                }
            }
        }
    }
)
async def seller_analyze_image_endpoint(
    token: str = Form(..., description="Seller Bearer token"),
    images: List[UploadFile] = File(..., description="1 or 2 product images (JPEG/PNG/WebP)")
):
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY environment variable is not set.")

    if not token or not token.strip():
        raise HTTPException(status_code=401, detail="token is required.")

    token = token.strip()

    real_images = [img for img in images if img and img.filename]

    if not real_images:
        raise HTTPException(status_code=400, detail="At least 1 image is required.")

    if len(real_images) > 2:
        raise HTTPException(status_code=400, detail="Maximum 2 images allowed.")

    for img in real_images:
        if not img.content_type or not img.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail=f"'{img.filename}' is not a valid image. Use JPEG, PNG, or WebP."
            )

    try:
        image_tuples = []
        for img in real_images:
            img_bytes = await img.read()
            image_tuples.append((img_bytes, img.content_type))

        result = await analyze_product_image(images=image_tuples, token=token)

        if "error" in result:
            raise HTTPException(status_code=500, detail=result["error"])

        return ImageAnalysisResponse(**{k: v for k, v in result.items() if not k.startswith("_")})

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image analysis failed: {str(e)}")


# ---------------- CLOTHING BRAND IDENTIFICATION API ----------------
@app.post(
    "/identify-brand",
    response_model=BrandIdentificationResponse,
    tags=["Image Analysis"],
    summary="Identify the clothing brand from an uploaded image",
    description="Upload an image of a clothing item and the AI will analyze whether it belongs to a known luxury brand. Returns the detected brand, confidence, and a short reason.",
    responses={
        200: {
            "description": "Brand identified from clothing image",
            "content": {
                "application/json": {
                    "example": {
                        "brand": "Gucci",
                        "confidence": "high",
                        "reason": "Recognized signature GG pattern and luxury handbag design"
                    }
                }
            }
        },
        500: {
            "description": "Server error - check API keys or image processing",
            "content": {
                "application/json": {
                    "example": {"detail": "OPENAI_API_KEY environment variable is not set."}
                }
            }
        }
    },
    openapi_extra={
        "requestBody": {
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "image": {
                                "title": "Image",
                                "type": "string",
                                "format": "binary",
                                "description": "Upload the clothing item image to identify the brand"
                            }
                        },
                        "required": ["image"]
                    },
                    "encoding": {
                        "image": {
                            "contentType": "image/jpeg, image/png, image/webp"
                        }
                    }
                }
            }
        }
    }
)
async def identify_brand_endpoint(image: UploadFile = File(...)):
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="OPENAI_API_KEY environment variable is not set."
        )

    try:
        image_bytes = await image.read()
        response_data, usage = await identify_brand_from_image(image_bytes, mime_type=image.content_type or "image/jpeg")

        if isinstance(response_data, dict):
            brand = response_data.get("brand", "Unknown")
            confidence = response_data.get("confidence")
            reason = response_data.get("reason")
        else:
            brand = str(response_data)
            confidence = None
            reason = None

        print(f"[Token Usage] Brand Identification API: {usage['total_tokens']} tokens")
        return BrandIdentificationResponse(brand=brand, confidence=confidence, reason=reason)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------- SORA VIDEO API (NEW) ----------------
@app.post(
    "/videoapi",
    tags=["Video Generation"],
    summary="Generate marketing video using Sora (OpenAI)",
    description="""
    Create a high-quality marketing video from a product image using OpenAI's Sora model.

    **Features:**
    - 1 to 4 image inputs for video generation
    - Custom prompts or predefined styles
    - Automatic S3 upload (if configured)
    - 720x1280 resolution videos

    **Process:**
    1. Upload 1 to 4 product images
    2. Provide custom prompt or use style template
    3. Image is resized and uploaded to OpenAI
    4. Sora generates video from the image
    5. Video is downloaded and optionally uploaded to S3
    6. Returns S3 URL for cloud storage access

    **S3 Integration:**
    If AWS credentials are configured, videos are automatically uploaded to S3 bucket.
    Only the S3 URL is returned in the response for scalable cloud access.
    """,
    responses={
        200: {
            "description": "Video generation and S3 upload successful",
            "content": {
                "application/json": {
                    "example": {
                        "status": "success",
                        "provider": "sora",
                        "video_url_s3": "https://your-bucket.s3.us-east-1.amazonaws.com/videos/job_123.mp4",
                        "prompt": "Create a stunning product showcase video"
                    }
                }
            }
        },
        400: {
            "description": "Invalid input - files must be images or wrong count",
            "content": {
                "application/json": {
                    "example": {"detail": "Between 1 and 4 image files must be provided."}
                }
            }
        },
        422: {
            "description": "Missing required parameters",
            "content": {
                "application/json": {
                    "example": {"detail": "Either 'prompt' or 'style' field must be provided in the form data."}
                }
            }
        },
        500: {
            "description": "Video generation failed",
            "content": {
                "application/json": {
                    "example": {"detail": "Sora video generation failed: API timeout"}
                }
            }
        }
    }
)
async def sora_video_api(
    request: Request,
    images: Optional[List[UploadFile]] = File(None, description="Product image files (JPEG/PNG/WebP) - 1 to 4 images allowed via repeated field"),
    image: Optional[UploadFile] = File(None, description="Single product image file (JPEG/PNG/WebP)"),
    prompt: Optional[str] = Form(None, description="Custom prompt for video generation"),
    style: Optional[str] = Form(None, description="Alternative style description if no custom prompt")
):
    # Accept either `image` (single file) or `images` (list of files) to avoid missing-from-swagger behavior on single-file upload
    images_list: List[UploadFile] = []
    if image is not None:
        images_list.append(image)
    if images is not None:
        images_list.extend(images)

    # Fallback: inspect raw form data if neither binding worked
    if not images_list:
        form = await request.form()
        for key, value in form.items():
            if isinstance(value, UploadFile):
                images_list.append(value)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, UploadFile):
                        images_list.append(item)

    # If still no images, include keys for diagnostics
    if not images_list:
        raise HTTPException(
            status_code=400,
            detail="Between 1 and 4 image files must be provided. Use field name 'image' (single) or 'images' (repeated)."
        )

    # Validate that 1 to 4 images are provided
    if not (1 <= len(images_list) <= 4):
        raise HTTPException(status_code=400, detail="Between 1 and 4 image files must be provided.")

    for img in images_list:
        if not img.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail=f"File {img.filename} must be an image.")

    # Use prompt if provided, otherwise fallback to style
    final_prompt = prompt or style
    if not final_prompt:
        raise HTTPException(status_code=422, detail="Either 'prompt' or 'style' field must be provided in the form data.")

    try:
        # Read all images
        images_bytes_list = []
        for img in images_list:
            images_bytes_list.append(await img.read())

        result = await sora_generate_video(images_bytes_list, final_prompt)
        print(f"VEO RESULT: {result}")

        video_url = f"{request.base_url}{result['video_url'].lstrip('/')}"
        response_payload = {
            "status":    "success",
            "provider":  "veo-3.0-fast",
            "prompt":    final_prompt,
            "video_url": video_url,
        }

        if "video_url_s3" in result:
            response_payload["video_url_s3"] = result["video_url_s3"]

        return JSONResponse(response_payload)

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Veo video generation failed: {str(e)}")


# ---------------- ENHANCE DESCRIPTION API ----------------
@app.post(
    "/enhance-description",
    tags=["Text Processing"],
    summary="Enhance product description using AI",
    description="""
    Enhance basic product details into engaging e-commerce copy.
    Accepts category, price, brand, details, and an optional product photo to extract visual details.
    """,
    responses={
        200: {
            "description": "Description successfully enhanced",
            "content": {
                "application/json": {
                    "example": {
                        "status": "success",
                        "inputs": {
                            "category": "Dresses",
                            "brand": "Zara",
                            "price": "$49.99",
                            "details": "A red dress for parties."
                        },
                        "enhanced_description": "Step into the spotlight with this breathtaking crimson party dress..."
                    }
                }
            }
        },
        400: {
            "description": "Invalid input - photo must be an image"
        }
    }
)
async def enhance_description_api(
    category: str = Form(..., description="Product category (e.g., Dresses, Shoes)"),
    price: str = Form(..., description="Product price (e.g., $49.99)"),
    brand: str = Form(..., description="Product brand"),
    details: Optional[str] = Form(None, description="Optional basic product details or description"),
    photo: Optional[UploadFile] = File(None, description="Optional product photo to provide visual context to the AI")
):
    try:
        image_bytes = None
        mime_type = "image/jpeg"
        
        if photo:
            if not photo.content_type.startswith("image/"):
                raise HTTPException(status_code=400, detail="Provided file must be an image.")
            image_bytes = await photo.read()
            mime_type = photo.content_type

        enhanced_text = await enhance_product_description(
            category=category,
            price=price,
            brand=brand,
            details=details,
            image_bytes=image_bytes,
            mime_type=mime_type
        )
        
        return JSONResponse({
            "status": "success",
            "inputs": {
                "category": category,
                "price": price,
                "brand": brand,
                "details": details
            },
            "enhanced_description": enhanced_text
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Description enhancement failed: {str(e)}")


# ---------------- BACKGROUND REMOVAL API ----------------
@app.post(
    "/remove-bg",
    tags=["Image Processing"],
    summary="Remove background from image using AI model",
    description="""
    Upload an image and automatically remove its background using advanced AI technology.

    **How it works:**
    - Uses the rembg library with **isnet-general-use** by default (~0.4s on CPU)
    - Override with `REMBG_MODEL`: `isnet-general-use` (fast) / `birefnet-general` (best edges, slow on CPU) / `u2net` / `u2netp`
    - Returns a PNG image with a fixed light beige background (`#E3DFD7`)

    **Supported input formats:** JPEG, PNG, WebP
    **Output format:** PNG with fixed `#E3DFD7` background
    **Processing:** Local rembg inference (typically well under 1s with the default model)

    **Cloud Integration:**
    - If AWS S3 is configured, processed images are uploaded to cloud storage
    - Local storage fallback when S3 is not available
    - Automatic cleanup of local files after S3 upload

    **Use cases:**
    - Product photography preparation
    - E-commerce image optimization
    - Graphic design workflows
    - Social media content creation
    """,
    responses={
        200: {
            "description": "Background successfully removed",
            "content": {
                "application/json": {
                    "example": {
                        "status": "success",
                        "image_url": "/static/images/123e4567-e89b-12d3-a456-426614174000_no_bg.png",
                        "filename": "123e4567-e89b-12d3-a456-426614174000_no_bg.png"
                    }
                }
            }
        },
        400: {
            "description": "Invalid input - only image files accepted",
            "content": {
                "application/json": {
                    "example": {"detail": "File must be an image."}
                }
            }
        },
        500: {
            "description": "Background removal processing failed",
            "content": {
                "application/json": {
                    "example": {"detail": "Background removal failed: Model loading error"}
                }
            }
        }
    }
)
async def remove_background(image: UploadFile = File(..., description="Image file to remove background from")):
    global rembg_session  # Declare intent to use and potentially modify the global session

    if not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    try:
        # Normally preloaded at startup; lazy-load as a fallback if that failed.
        if rembg_session is None:
            rembg_session = await asyncio.to_thread(_load_rembg_session)
            print("Rembg session lazy-loaded.")

        # Create images directory if it doesn't exist
        os.makedirs(os.path.join("static", "images"), exist_ok=True)

        # Read the image content
        image_bytes = await image.read()

        # Downscale + remove in a worker thread, serialized so overlapping
        # requests queue instead of running concurrently and OOM-killing the worker.
        async with _rembg_semaphore:
            output_bytes = await asyncio.to_thread(_remove_bg_sync, image_bytes, rembg_session)

        # Solid light beige background (fixed — not random)
        bg_color = "#E3DFD7"
        fg_img = Image.open(io.BytesIO(output_bytes)).convert("RGBA")
        
        bg_img = Image.new("RGBA", fg_img.size, bg_color)
        bg_img.paste(fg_img, (0, 0), fg_img) # The 3rd argument acts as an alpha mask
        
        out_buffer = io.BytesIO()
        bg_img.convert("RGB").save(out_buffer, format="PNG")
        output_bytes = out_buffer.getvalue()

        # Save the processed image locally
        image_id = str(uuid.uuid4())
        local_filename = f"{image_id}_no_bg.png"
        local_path = os.path.join("static", "images", local_filename)
        with open(local_path, "wb") as f:
            f.write(output_bytes)

        # Upload to S3 if configured
        aws_bucket = os.getenv("AWS_S3_BUCKET")
        if aws_bucket:
            aws_folder = os.getenv("AWS_S3_FOLDER", "images").strip("/")
            s3_object_name = f"{aws_folder}/{local_filename}"
            s3_url = upload_file_to_s3(local_path, aws_bucket, s3_object_name, content_type="image/png")
            
            # Delete local file after successful S3 upload
            try:
                os.remove(local_path)
            except Exception as remove_error:
                print(f"Warning: Could not delete local image file {local_path}: {str(remove_error)}")
            
            return JSONResponse({
                "status": "success",
                "image_url_s3": s3_url,
                "filename": local_filename
            })
        else:
            # Return local URL if S3 not configured
            local_url = f"/static/images/{local_filename}"
            return JSONResponse({
                "status": "success",
                "image_url": local_url,
                "filename": local_filename
            })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Background removal failed: {str(e)}")


# ─────────────────────────────────────────────────────────────────────────────
# SPEECH TO TEXT
# ─────────────────────────────────────────────────────────────────────────────

SUPPORTED_AUDIO_TYPES = {
    "audio/wav", "audio/wave", "audio/x-wav",
    "audio/mpeg", "audio/mp3",
    "audio/mp4", "video/mp4",
    "audio/m4a", "audio/x-m4a",
    "audio/ogg", "audio/webm",
    "audio/flac", "audio/aac",
    "audio/amr",
}

@app.post(
    "/speech-to-text",
    response_model=SpeechToTextResponse,
    tags=["Speech"],
    summary="Convert audio/voice to text",
    description=(
        "Upload an audio file (WAV, MP3, MP4, M4A, OGG, WEBM, FLAC, AAC, AMR) "
        "and get back the transcribed text. Powered by OpenAI "
        "`gpt-4o-mini-transcribe` (override with STT_MODEL). Requires OPENAI_API_KEY. "
        "Pass your Bearer token in the Authorization header."
    ),
    responses={
        200: {
            "description": "Transcription successful",
            "content": {
                "application/json": {
                    "example": {
                        "success": True,
                        "transcript": "I want to add my Gucci jacket to the marketplace.",
                        "language": None,
                        "duration": None,
                        "filename": "voice_note.wav"
                    }
                }
            }
        },
        400: {"description": "Unsupported file format or no file uploaded"},
        401: {"description": "Missing or invalid Authorization header"},
        500: {"description": "Transcription failed"},
    }
)
async def speech_to_text(
    audio: UploadFile = File(..., description="Audio file to transcribe (WAV, MP3, MP4, M4A, OGG, WEBM, FLAC, AAC, AMR)"),
    authorization: Optional[str] = Header(None, description="Bearer token — format: 'Bearer <token>'"),
):
    # ── Auth ──────────────────────────────────────────────────────────────────
    if not authorization or not authorization.strip():
        raise HTTPException(status_code=401, detail="Authorization header is required. Format: 'Bearer <token>'")

    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="OPENAI_API_KEY environment variable is not set.",
        )

    # ── Validate file ─────────────────────────────────────────────────────────
    if not audio or not audio.filename:
        raise HTTPException(status_code=400, detail="No audio file provided.")

    content_type = (audio.content_type or "").lower()

    # Accept by MIME type OR by file extension as fallback
    filename_lower = audio.filename.lower()
    ext_ok = any(filename_lower.endswith(ext) for ext in (
        ".wav", ".wave", ".mp3", ".mp4", ".m4a",
        ".ogg", ".webm", ".flac", ".aac", ".amr"
    ))

    if content_type not in SUPPORTED_AUDIO_TYPES and not ext_ok:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{audio.content_type}'. "
                   f"Supported: WAV, MP3, MP4, M4A, OGG, WEBM, FLAC, AAC, AMR."
        )

    # ── Read file bytes ───────────────────────────────────────────────────────
    try:
        audio_bytes = await audio.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read audio file: {e}")

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    # ── Transcribe via OpenAI Audio API (gpt-4o-mini-transcribe) ──────────────
    try:
        from openai import AsyncOpenAI

        print(
            f"[speech_to_text] Transcribing '{audio.filename}' "
            f"({len(audio_bytes)} bytes) using {STT_MODEL}"
        )

        client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        mime = content_type if content_type.startswith("audio/") else "application/octet-stream"
        result = await client.audio.transcriptions.create(
            model=STT_MODEL,
            file=(audio.filename, audio_bytes, mime),
        )

        transcript = (getattr(result, "text", None) or str(result)).strip()
        language = getattr(result, "language", None)
        duration = getattr(result, "duration", None)

        print(
            f"[speech_to_text] OK — model={STT_MODEL} lang={language} "
            f"duration={duration}s transcript_len={len(transcript)}"
        )

        return SpeechToTextResponse(
            success=True,
            transcript=transcript,
            language=language,
            duration=round(duration, 2) if isinstance(duration, (int, float)) else None,
            filename=audio.filename,
        )

    except HTTPException:
        raise
    except Exception as e:
        err = str(e)
        print(f"[speech_to_text] ERROR: {e}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {err}")


# ---------------- PRODUCTS ----------------

@app.get(
    "/products",
    tags=["Products"],
    summary="Fetch all published listings as products",
    description="""
Returns published listings joined with brand, category, condition, and cover image.

**Filters (all optional)**
- `search` — keyword search across title and description; multiple keywords separated by spaces or commas (e.g. `party`, `leather,jacket`); ALL keywords must match (AND logic)
- `brand_id` — filter by brand UUID
- `category_id` — filter by category UUID
- `min_price` / `max_price` — price range filter
- `visible_only` — if true (default), only return `isVisible=true` listings

**Pagination**
- `page` — page number (default 1)
- `limit` — results per page (default 20, max 100)
""",
)
async def get_products(
    search:       Optional[str]   = Query(None,  description="Keyword search across title and description"),
    brand_id:     Optional[str]   = Query(None,  description="Filter by brand UUID"),
    category_id:  Optional[str]   = Query(None,  description="Filter by category UUID"),
    min_price:    Optional[float]  = Query(None,  description="Minimum price"),
    max_price:    Optional[float]  = Query(None,  description="Maximum price"),
    visible_only: bool             = Query(True,  description="Only return visible listings"),
    page:         int              = Query(1,     ge=1,        description="Page number"),
    limit:        int              = Query(20,    ge=1, le=100, description="Results per page"),
):
    try:
        pool = get_pool()
    except RuntimeError:
        raise HTTPException(status_code=503, detail="Database unavailable.")

    # Build WHERE clauses dynamically
    filters = ["l.status = 'published'"]
    params  = []

    if visible_only:
        filters.append('l."isVisible" = true')

    if search:
        import re as _re
        keywords = [w for w in _re.split(r'[\s,]+', search.strip()) if w]
        for kw in keywords:
            params.append(f"%{kw}%")
            filters.append(f'(l.title ILIKE ${len(params)} OR l.description ILIKE ${len(params)})')

    if brand_id:
        params.append(brand_id)
        filters.append(f'l."brandId" = ${len(params)}::uuid')

    if category_id:
        params.append(category_id)
        filters.append(f'l."categoryId" = ${len(params)}::uuid')

    if min_price is not None:
        params.append(min_price)
        filters.append(f'l.price >= ${len(params)}')

    if max_price is not None:
        params.append(max_price)
        filters.append(f'l.price <= ${len(params)}')

    where = " AND ".join(filters)
    offset = (page - 1) * limit

    params_count = params[:]
    params_page  = params + [limit, offset]

    query_count = f"""
        SELECT COUNT(*)
        FROM public."Listing" l
        WHERE {where}
    """

    query_data = f"""
        SELECT
            l.id, l.title, l.description, l.price, l.currency,
            l.status, l."conditionNote", l."isVisible",
            l."createdAt", l."updatedAt",
            b.id   AS brand_id,    b.name AS brand_name,
            c.id   AS category_id, c.name AS category_name,
            con.id AS condition_id, con.name AS condition_name,
            li."imageUrl" AS cover_image,
            li."thumbnailUrl" AS thumbnail_url
        FROM public."Listing" l
        LEFT JOIN public."Brand"     b   ON b.id    = l."brandId"
        LEFT JOIN public."Category"  c   ON c.id    = l."categoryId"
        LEFT JOIN public."Condition" con ON con.id  = l."conditionId"
        LEFT JOIN public."ListingImage" li
                  ON li."listingId" = l.id AND li."isCover" = true
        WHERE {where}
        ORDER BY l."createdAt" DESC
        LIMIT ${len(params_page) - 1} OFFSET ${len(params_page)}
    """

    async with pool.acquire() as conn:
        total = await conn.fetchval(query_count, *params_count)
        rows  = await conn.fetch(query_data, *params_page)

    products = [
        {
            "id":             str(r["id"]),
            "listingId":      str(r["id"]),
            "title":          r["title"] or r["description"] or "Untitled",
            "description":    r["description"],
            "price":          float(r["price"]) if r["price"] else None,
            "currency":       r["currency"],
            "conditionNote":  r["conditionNote"],
            "isVisible":      r["isVisible"],
            "brand": {
                "id":   str(r["brand_id"])    if r["brand_id"]    else None,
                "name": r["brand_name"],
            },
            "category": {
                "id":   str(r["category_id"]) if r["category_id"] else None,
                "name": r["category_name"],
            },
            "condition": {
                "id":   str(r["condition_id"]) if r["condition_id"] else None,
                "name": r["condition_name"],
            },
            "coverImage":   r["cover_image"],
            "thumbnailUrl": r["thumbnail_url"],
            "createdAt":   r["createdAt"].isoformat(),
            "updatedAt":   r["updatedAt"].isoformat(),
        }
        for r in rows
    ]

    return {
        "success":    True,
        "total":      total,
        "page":       page,
        "limit":      limit,
        "totalPages": -(-total // limit),   # ceiling division
        "products":   products,
    }


# ---------------- VIRTUAL TRY-ON ----------------
from tryon import run_virtual_tryon, fetch_tryon_history
from outfit import build_outfit

@app.post(
    "/try-on",
    response_model=TryOnResponse,
    tags=["Virtual Try-On"],
    summary="Virtual try-on — see a garment on a person",
    description="""
Generate a photorealistic image of a person wearing a garment by uploading two photos.

Powered by **OpenAI `gpt-image-1`** (temporary), selectable via the `TRYON_PROVIDER`
env var (`openai` | `vertex`). The garment is composited onto the person while
preserving their face, body, pose, and background.

---

## Authentication

Requires a valid backend access token:
`Authorization: Bearer <accessToken>`

The user is identified from the token's verified `sub` claim — you do **not** send `user_id`.

---

## How to use

1. Upload a **person photo** (`person_image`) — clear, front-facing shot works best
2. Upload a **garment photo** (`garment_image`) — flat-lay, mannequin, or product-on-white background

The API returns a URL to the generated try-on image.

---

## Tips for best results

| Input | Recommendation |
|---|---|
| Person photo | Front-facing, full or upper body, good lighting |
| Garment photo | Plain/white background, no model wearing it |
| Format | JPEG or PNG, under 5 MB each |

---

## Response

| Field | Description |
|---|---|
| `image_url` | Local URL — available when S3 is not configured |
| `image_url_s3` | S3 CDN URL — available when AWS S3 is configured |
| `filename` | Generated filename of the try-on image |

---

## Notes
- Processing typically takes **10–30 seconds**
- Backend is selectable via `TRYON_PROVIDER` (`openai` = OpenAI `gpt-image-1`, default; `vertex` = Google Vertex AI `virtual-try-on-001`)
""",
    responses={
        200: {
            "description": "Try-on image generated successfully",
            "content": {
                "application/json": {
                    "example": {
                        "status": "success",
                        "image_url": "/static/images/abc123_tryon.png",
                        "image_url_s3": None,
                        "filename": "abc123_tryon.png",
                    }
                }
            },
        },
        400: {
            "description": "Invalid input",
            "content": {
                "application/json": {
                    "examples": {
                        "not_an_image": {"value": {"detail": "person_image must be an image file."}},
                        "empty_file":   {"value": {"detail": "garment_image is empty."}},
                    }
                }
            },
        },
        401: {
            "description": "Missing, invalid, or expired access token",
            "content": {
                "application/json": {
                    "examples": {
                        "missing":  {"value": {"detail": "Authorization header is required. Format: 'Bearer <token>'."}},
                        "expired":  {"value": {"detail": "Token has expired."}},
                        "bad_aud":  {"value": {"detail": "Token audience is not authorized for this server."}},
                    }
                }
            },
        },
        500: {
            "description": "Try-on generation failed",
            "content": {
                "application/json": {
                    "example": {"detail": "Virtual try-on failed: <generation error message>"}
                }
            },
        },
    },
)
async def try_on_endpoint(
    person_image:  UploadFile = File(...,  description="Person photo — front-facing, JPEG/PNG, under 5 MB"),
    garment_image: UploadFile = File(...,  description="Garment photo — plain background preferred, JPEG/PNG, under 5 MB"),
    product_id: str = Form(..., description="Product ID from the catalog — stored in history for filtering"),
    user: AuthUser = Depends(require_user),
):
    if not person_image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="person_image must be an image file.")
    if not garment_image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="garment_image must be an image file.")

    person_bytes  = await person_image.read()
    garment_bytes = await garment_image.read()

    if not person_bytes:
        raise HTTPException(status_code=400, detail="person_image is empty.")
    if not garment_bytes:
        raise HTTPException(status_code=400, detail="garment_image is empty.")

    try:
        result = await run_virtual_tryon(
            person_bytes, garment_bytes, user_id=user.user_id, product_id=product_id
        )
    except Exception as e:
        print(f"[try-on] ERROR from provider: {e}")
        raise HTTPException(status_code=500, detail=f"Virtual try-on failed: {str(e)}")

    if result.is_s3:
        return TryOnResponse(status="success", image_url_s3=result.image_url, filename=result.filename)
    return TryOnResponse(status="success", image_url=result.image_url, filename=result.filename)


@app.get(
    "/try-on/history",
    tags=["Virtual Try-On"],
    summary="Fetch try-on history for a user",
    description="""
Returns the authenticated user's virtual try-on results, newest first.

## Authentication
Requires `Authorization: Bearer <accessToken>`. The user is identified from
the token's verified `sub` claim — you do **not** send `user_id`.

- No `product_id` → the user's **entire** try-on history (paginated)
- With `product_id` → history for that one product only

`user_id` is returned once at the top level, not repeated on every record.

**Parameters**
- `product_id` — optional — filter results to a specific product
- `page` — page number (default 1)
- `limit` — results per page (default 20, max 100)
""",
    responses={
        200: {
            "description": "Paginated try-on history records",
            "content": {
                "application/json": {
                    "example": {
                        "success": True,
                        "user_id": "4f821b26-a3c2-435f-af4e-4c13f9b46af6",
                        "total": 12,
                        "page": 1,
                        "limit": 20,
                        "totalPages": 1,
                        "history": [
                            {
                                "id": "82bb9568-3bae-47f8-a2cf-eefa2a95702d",
                                "product_id": "23151341124",
                                "image_url": "https://alutd-media-storage.s3.us-west-1.amazonaws.com/dummy/ai-testing/82bb9568_tryon.png",
                                "created_at": "2026-07-23T20:07:26.244899+00:00"
                            }
                        ]
                    }
                }
            }
        },
        401: {
            "description": "Missing, invalid, or expired access token",
            "content": {"application/json": {"example": {"detail": "Token has expired."}}}
        },
        503: {
            "description": "Database unavailable",
            "content": {"application/json": {"example": {"detail": "Database unavailable."}}}
        }
    }
)
async def try_on_history(
    product_id: Optional[str] = Query(None, description="Optional — filter history to one product"),
    page:       int = Query(1,  ge=1,         description="Page number"),
    limit:      int = Query(20, ge=1, le=100, description="Results per page (default 20)"),
    user: AuthUser = Depends(require_user),
):
    try:
        history, total = await fetch_tryon_history(user.user_id, product_id, page, limit)
    except RuntimeError:
        raise HTTPException(status_code=503, detail="Database unavailable.")

    return {
        "success": True,
        "user_id": user.user_id,
        "total": total,
        "page": page,
        "limit": limit,
        "totalPages": -(-total // limit) if total else 0,
        "history": history,
    }


# ---------------- COMPLETE THE LOOK (OUTFIT COMBOS) ----------------
@app.get(
    "/outfit/{product_id}",
    tags=["Recommendations"],
    summary="Complete the Look — build an outfit combo around a product",
    description="""
Given one product (the **anchor**), the AI stylist builds a complete outfit
around it from live inventory — returning the anchor plus **up to 2
complementary pieces** (each from a different category), with a one-line reason
explaining why each was chosen.

## How it works
1. **Pairing** — the anchor's category decides which categories complete the look
   (e.g. a bag pairs with a top, bottom, shoes, or outerwear — never another bag).
2. **Candidates** — real, visible, in-stock listings are pulled for those categories
   and ranked by the user's saved preferences.
3. **Curation** — the stylist picks the **2 pieces overall** that best complete the
   look and writes a short reason for each. It only selects from real candidates —
   it never invents products.

## Personalization
Shaped by the caller's saved preferences (favourite colours, styles, brands, and
budget from `chatbot_user_memory`). With no saved preferences it falls back to
colour/price harmony around the anchor and returns `personalized: false`.

## Auth
Send `Authorization: Bearer <accessToken>`. The user is taken from the token —
no `user_id` is accepted from the client.

## Parameters
- `product_id` (path) — the anchor product's UUID

## Response
- `personalized` — whether the user's saved preferences shaped the combo
- `anchor` — the product the look is built around
- `complete_the_look[]` — up to 2 pieces; each has `slot`, `product`, and `reason`.
  May contain fewer than 2 (or be empty) when inventory can't fill the slots.
""",
    responses={
        200: {
            "description": "Outfit built successfully",
            "content": {
                "application/json": {
                    "example": {
                        "success": True,
                        "personalized": True,
                        "anchor": {
                            "id": "597e4dc1-ef6b-43c7-8745-b5f7c064e679",
                            "name": "A stylish handle bag with a textured leather finish",
                            "title": "",
                            "description": "A stylish handle bag with a textured leather finish and gold hardware.",
                            "price": 100.0,
                            "currency": "USD",
                            "brand": {"id": "29931cde-aa74-4d82-8426-5fb22356522f", "name": "3.1 Phillip Lim"},
                            "category": {"id": "…", "name": "Handle Bags"},
                            "condition": {"id": "…", "name": "Perfect"},
                            "image_url": "https://alutd-media-storage.s3.us-west-1.amazonaws.com/listings/597e4dc1/image.jpg",
                            "coverImage": "https://alutd-media-storage.s3.us-west-1.amazonaws.com/listings/597e4dc1/image.jpg",
                        },
                        "complete_the_look": [
                            {
                                "slot": "top",
                                "product": {
                                    "id": "5caf63f2-afd0-4598-ba48-0000e54b89ef",
                                    "name": "Magda Butrym Oversized Belted Balloon Hem Jacket",
                                    "price": 250.0, "currency": "USD",
                                    "brand": {"id": "…", "name": "Magda Butrym"},
                                    "category": {"id": "…", "name": "Tops"},
                                    "image_url": "https://alutd-media-storage.s3.us-west-1.amazonaws.com/listings/5caf63f2/image.jpg",
                                },
                                "reason": "The camel jacket warms up the neutral bag for an easy day-to-night look.",
                            },
                            {
                                "slot": "shoes",
                                "product": {
                                    "id": "249b8f9a-b4cf-4da7-a609-c49f1397ff1d",
                                    "name": "Patent Faux Croc Pointed-Toe Flat Mules — Wine",
                                    "price": 220.0, "currency": "USD",
                                    "brand": {"id": "…", "name": "Lulus"},
                                    "category": {"id": "…", "name": "Flats & Loafers"},
                                    "image_url": "https://alutd-media-storage.s3.us-west-1.amazonaws.com/listings/249b8f9a/image.jpg",
                                },
                                "reason": "Wine croc mules add a rich pop that plays beautifully off the tan.",
                            },
                        ],
                    }
                }
            }
        },
        401: {
            "description": "Missing, invalid, or expired access token",
            "content": {"application/json": {"example": {"detail": "Token has expired."}}}
        },
        404: {
            "description": "Anchor product not found",
            "content": {"application/json": {"example": {"detail": "Product not found."}}}
        },
        503: {
            "description": "Database unavailable",
            "content": {"application/json": {"example": {"detail": "Database unavailable."}}}
        },
    },
)
async def outfit_endpoint(
    product_id: str,
    user: AuthUser = Depends(require_user),
):
    try:
        result = await build_outfit(product_id, user.user_id)
    except RuntimeError:
        raise HTTPException(status_code=503, detail="Database unavailable.")

    if result is None:
        raise HTTPException(status_code=404, detail="Product not found.")
    return result


# ---------------- VIDEO PROMPT PRESETS ----------------
from video_prompts import fetch_all_prompts, fetch_prompt, VIDEO_PROMPTS_BY_ID


@app.get(
    "/video-prompts",
    tags=["Video Generation"],
    summary="List luxury video prompt presets",
    description="""
Ready-to-use luxury video-generation prompts. Fetch a preset here, then send its
`prompt` text (plus a product reference image) to the video generation endpoint.

Every preset enforces the same rule: the product must stay 100% identical to the
reference image — only the environment, lighting, and camera are generated.

Returns each preset's `id`, `name`, `description`, and full `prompt` text.
""",
    responses={
        200: {
            "content": {
                "application/json": {
                    "example": {
                        "success": True,
                        "total": 5,
                        "prompts": [
                            {
                                "id": "luxury-boutique-showcase",
                                "name": "Luxury Boutique Showcase",
                                "description": "Slow cinematic dolly around the product inside an upscale designer boutique.",
                                "prompt": "Luxury Boutique Showcase\n\nPRODUCT — HIGHEST PRIORITY: ...",
                            }
                        ],
                    }
                }
            }
        },
        401: {"content": {"application/json": {"example": {"detail": "Token has expired."}}}},
    },
)
async def list_video_prompts(user: AuthUser = Depends(require_user)):
    prompts = await fetch_all_prompts()
    return {"success": True, "total": len(prompts), "prompts": prompts}


@app.get(
    "/video-prompts/{prompt_id}",
    tags=["Video Generation"],
    summary="Fetch a single video prompt preset by id",
    description="Return one preset by its `id` (e.g. `luxury-boutique-showcase`, `luxury-runway`, `elegant-marble`, `mountain-editorial`, `luxury-macro`).",
    responses={
        200: {
            "content": {
                "application/json": {
                    "example": {
                        "success": True,
                        "prompt": {
                            "id": "elegant-marble",
                            "name": "Elegant Marble Environment",
                            "description": "Premium 360° camera around the product on a luxury marble pedestal.",
                            "prompt": "Elegant Marble Environment\n\nPRODUCT — HIGHEST PRIORITY: ...",
                        },
                    }
                }
            }
        },
        404: {"content": {"application/json": {"example": {"detail": "Prompt preset not found."}}}},
    },
)
async def get_video_prompt(prompt_id: str, user: AuthUser = Depends(require_user)):
    preset = await fetch_prompt(prompt_id)
    if preset is None:
        raise HTTPException(
            status_code=404,
            detail=f"Prompt preset '{prompt_id}' not found. Valid ids: {', '.join(VIDEO_PROMPTS_BY_ID)}",
        )
    return {"success": True, "prompt": preset}


# ---------------- SHOP THE LOOK (BUYER RECOMMENDATION PRESETS) ----------------
from look_prompts import fetch_all_looks, fetch_look, set_look_image, LOOKS_BY_ID
from buyer_prompts import (
    fetch_all_buyer_prompts,
    fetch_buyer_prompts_grouped,
    fetch_buyer_prompt,
    set_buyer_prompt_image,
    BUYER_PROMPTS_BY_ID,
)


def _upload_image_to_s3_sync(image_bytes: bytes, filename: str, prefix: str = "images") -> Optional[str]:
    """Save bytes to a temp file, upload to S3, return the URL (None if S3 off)."""
    bucket = os.getenv("AWS_S3_BUCKET")
    if not bucket:
        return None
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in (".jpg", ".jpeg", ".png", ".webp"):
        ext = ".jpg"
    ctype = {".png": "image/png", ".webp": "image/webp"}.get(ext, "image/jpeg")
    os.makedirs(os.path.join("static", "images"), exist_ok=True)
    tmp = os.path.join("static", "images", f"{uuid.uuid4().hex}{ext}")
    with open(tmp, "wb") as f:
        f.write(image_bytes)
    try:
        key = f"{prefix.strip('/')}/{uuid.uuid4().hex}{ext}"
        return upload_file_to_s3(tmp, bucket, key, content_type=ctype)
    finally:
        try:
            os.remove(tmp)
        except Exception:
            pass


async def upload_image_to_s3(image_bytes: bytes, filename: str, prefix: str = "images") -> Optional[str]:
    """Async wrapper — runs the blocking S3 upload off the event loop."""
    return await asyncio.to_thread(_upload_image_to_s3_sync, image_bytes, filename, prefix)


@app.get(
    "/looks",
    tags=["Recommendations"],
    summary="List 'shop the look' presets for the buyer chatbot",
    description="""
Curated outfit "looks" the buyer chatbot uses to recommend items. Each look has
an inspiration `image_url`, a `title`, and a `prompt` — a recommendation brief
that names each piece of the outfit so the chatbot can recommend real catalog
items that recreate the look.

**Flow:** the app shows the looks (title + image) → the shopper taps one → send
its `prompt` to `POST /chat` and the buyer chatbot recommends matching products.

Each look returns `id`, `title`, `description`, `prompt`, and `image_url`
(inspiration image; may be empty until set).

Set a look's image via `POST /looks/{id}/image` (upload a file → stored in S3)
or `PUT /looks/{id}/image` (attach an existing URL).

**Looks:** `effortless-denim`, `street-luxe`, `minimal-tailored`.
""",
    responses={
        200: {
            "content": {
                "application/json": {
                    "example": {
                        "success": True,
                        "total": 3,
                        "looks": [
                            {
                                "id": "effortless-denim",
                                "title": "Effortless Denim",
                                "description": "Relaxed everyday look — oversized striped shirt, wide-leg jeans, tan jacket.",
                                "prompt": "Recommend a complete outfit that recreates this effortless denim look...",
                                "image_url": "",
                            }
                        ],
                    }
                }
            }
        },
        401: {"content": {"application/json": {"example": {"detail": "Token has expired."}}}},
    },
)
async def list_looks(user: AuthUser = Depends(require_user)):
    looks = await fetch_all_looks()
    return {"success": True, "total": len(looks), "looks": looks}


@app.get(
    "/looks/{look_id}",
    tags=["Recommendations"],
    summary="Fetch a single 'shop the look' preset by id",
    description="Return one look by its `id` (`effortless-denim`, `street-luxe`, `minimal-tailored`).",
    responses={
        200: {"content": {"application/json": {"example": {"success": True, "look": {"id": "street-luxe", "title": "Street Luxe", "prompt": "Recommend a complete outfit...", "image_url": ""}}}}},
        404: {"content": {"application/json": {"example": {"detail": "Look not found."}}}},
    },
)
async def get_look(look_id: str, user: AuthUser = Depends(require_user)):
    look = await fetch_look(look_id)
    if look is None:
        raise HTTPException(
            status_code=404,
            detail=f"Look '{look_id}' not found. Valid ids: {', '.join(LOOKS_BY_ID)}",
        )
    return {"success": True, "look": look}


@app.put(
    "/looks/{look_id}/image",
    tags=["Recommendations"],
    summary="Set a look's inspiration image URL",
    description="Attach the hosted inspiration image to a look (e.g. after uploading it to S3).",
    responses={
        200: {"content": {"application/json": {"example": {"success": True, "id": "street-luxe", "image_url": "https://..."}}}},
        404: {"content": {"application/json": {"example": {"detail": "Look not found."}}}},
    },
)
async def update_look_image(
    look_id: str,
    image_url: str = Form(..., description="Hosted URL of the inspiration image"),
    user: AuthUser = Depends(require_user),
):
    try:
        ok = await set_look_image(look_id, image_url.strip())
    except RuntimeError:
        raise HTTPException(status_code=503, detail="Database unavailable.")
    if not ok:
        raise HTTPException(status_code=404, detail=f"Look '{look_id}' not found.")
    return {"success": True, "id": look_id, "image_url": image_url.strip()}


@app.post(
    "/looks/{look_id}/image",
    tags=["Recommendations"],
    summary="Upload a look's inspiration image to S3",
    description="Upload an image file — it's stored in S3 and set as the look's `image_url`.",
    responses={
        200: {"content": {"application/json": {"example": {"success": True, "id": "minimal-tailored", "image_url": "https://alutd-media-storage.s3.../looks/minimal-tailored.jpg"}}}},
        404: {"content": {"application/json": {"example": {"detail": "Look not found."}}}},
    },
)
async def upload_look_image(
    look_id: str,
    image: UploadFile = File(..., description="Inspiration image (JPEG/PNG/WebP)"),
    user: AuthUser = Depends(require_user),
):
    if await fetch_look(look_id) is None:
        raise HTTPException(status_code=404, detail=f"Look '{look_id}' not found.")
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (JPEG, PNG, WebP).")

    url = await upload_image_to_s3(await image.read(), image.filename or "", f"looks/{look_id}")
    if not url:
        raise HTTPException(status_code=503, detail="S3 is not configured.")

    await set_look_image(look_id, url)
    return {"success": True, "id": look_id, "image_url": url}


# ---------------------------------------------------------------------------
# Buyer quick-prompt cards (grouped by category)
# ---------------------------------------------------------------------------

@app.get(
    "/buyer-prompts",
    tags=["Recommendations"],
    summary="List the buyer chatbot's quick-prompt cards, grouped by category",
    description="""
The ready-made prompt cards shown in the buyer chat, organised by category
(**Style, Deal, Fit, Try On, Outfit, Occasion**).

**Flow:** show the cards (title + image) → the shopper taps one → send its
`prompt` to `POST /chat` and the buyer chatbot acts on it.

By default the response is **grouped by category** in display order. Each card
has `id`, `category`, `title`, `prompt`, and `image_url` (may be empty until
set). Pass `?flat=true` for a single flat list instead.

Set a card's image via `POST /buyer-prompts/{id}/image` (upload → S3) or
`PUT /buyer-prompts/{id}/image` (attach an existing URL).
""",
    responses={
        200: {
            "content": {
                "application/json": {
                    "example": {
                        "success": True,
                        "total": 13,
                        "categories": [
                            {
                                "category": "Style",
                                "prompts": [
                                    {
                                        "id": "style-match",
                                        "category": "Style",
                                        "title": "Find items that match my style",
                                        "prompt": "Find items that match my personal style...",
                                        "image_url": "",
                                    }
                                ],
                            }
                        ],
                    }
                }
            }
        },
        401: {"content": {"application/json": {"example": {"detail": "Token has expired."}}}},
    },
)
async def list_buyer_prompts(
    flat: bool = False,
    user: AuthUser = Depends(require_user),
):
    cards = await fetch_all_buyer_prompts()
    if flat:
        return {"success": True, "total": len(cards), "prompts": cards}
    grouped = await fetch_buyer_prompts_grouped()
    return {"success": True, "total": len(cards), "categories": grouped}


@app.get(
    "/buyer-prompts/{prompt_id}",
    tags=["Recommendations"],
    summary="Fetch a single buyer quick-prompt card by id",
    description="Return one card by its `id` (e.g. `style-match`, `deal-under-200`, `tryon-this`, `outfit-around-this`).",
    responses={
        200: {"content": {"application/json": {"example": {"success": True, "prompt": {"id": "deal-under-200", "category": "Deal", "title": "Find me the best deal under $200", "prompt": "Find me the best deals under $200...", "image_url": ""}}}}},
        404: {"content": {"application/json": {"example": {"detail": "Prompt not found."}}}},
    },
)
async def get_buyer_prompt(prompt_id: str, user: AuthUser = Depends(require_user)):
    card = await fetch_buyer_prompt(prompt_id)
    if card is None:
        raise HTTPException(
            status_code=404,
            detail=f"Buyer prompt '{prompt_id}' not found. Valid ids: {', '.join(BUYER_PROMPTS_BY_ID)}",
        )
    return {"success": True, "prompt": card}


@app.put(
    "/buyer-prompts/{prompt_id}/image",
    tags=["Recommendations"],
    summary="Set a buyer prompt card's image URL",
    description="Attach a hosted image to a card (e.g. after uploading it to S3).",
    responses={
        200: {"content": {"application/json": {"example": {"success": True, "id": "style-match", "image_url": "https://..."}}}},
        404: {"content": {"application/json": {"example": {"detail": "Prompt not found."}}}},
    },
)
async def update_buyer_prompt_image(
    prompt_id: str,
    image_url: str = Form(..., description="Hosted URL of the card image"),
    user: AuthUser = Depends(require_user),
):
    try:
        ok = await set_buyer_prompt_image(prompt_id, image_url.strip())
    except RuntimeError:
        raise HTTPException(status_code=503, detail="Database unavailable.")
    if not ok:
        raise HTTPException(status_code=404, detail=f"Buyer prompt '{prompt_id}' not found.")
    return {"success": True, "id": prompt_id, "image_url": image_url.strip()}


@app.post(
    "/buyer-prompts/{prompt_id}/image",
    tags=["Recommendations"],
    summary="Upload a buyer prompt card's image to S3",
    description="Upload an image file — it's stored in S3 and set as the card's `image_url`.",
    responses={
        200: {"content": {"application/json": {"example": {"success": True, "id": "outfit-around-this", "image_url": "https://alutd-media-storage.s3.../buyer-prompts/outfit-around-this.jpg"}}}},
        404: {"content": {"application/json": {"example": {"detail": "Prompt not found."}}}},
    },
)
async def upload_buyer_prompt_image(
    prompt_id: str,
    image: UploadFile = File(..., description="Card image (JPEG/PNG/WebP)"),
    user: AuthUser = Depends(require_user),
):
    if await fetch_buyer_prompt(prompt_id) is None:
        raise HTTPException(status_code=404, detail=f"Buyer prompt '{prompt_id}' not found.")
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (JPEG, PNG, WebP).")

    url = await upload_image_to_s3(await image.read(), image.filename or "", f"buyer-prompts/{prompt_id}")
    if not url:
        raise HTTPException(status_code=503, detail="S3 is not configured.")

    await set_buyer_prompt_image(prompt_id, url)
    return {"success": True, "id": prompt_id, "image_url": url}