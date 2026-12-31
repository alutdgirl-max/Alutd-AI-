"""
tryon/openai_tryon.py
---------------------
TEMPORARY try-on backend using OpenAI's image edit model (gpt-image-1).

Same contract as vertex.generate_tryon_image: two images in, one PNG out.
Used while the Vertex AI virtual-try-on quota/billing is unavailable. Switch
back by setting TRYON_PROVIDER=vertex.

Speed knobs (env):
  TRYON_OPENAI_MODEL    gpt-image-1 (default) | gpt-image-1-mini (faster/cheaper)
  TRYON_OPENAI_SIZE     1024x1536 (default, portrait) | 1024x1024 (faster)
  TRYON_OPENAI_QUALITY  low | medium (default) | high | auto
                        — low/medium is much faster than high/auto
  TRYON_OPENAI_MAX_PX   max longest edge for inputs before upload (default 1536)
"""

import base64
import io
import os

from openai import AsyncOpenAI
from PIL import Image, ImageOps

_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

_MODEL = os.getenv("TRYON_OPENAI_MODEL", "gpt-image-1")
_SIZE = os.getenv("TRYON_OPENAI_SIZE", "1024x1536")  # portrait
# Default medium: high/auto often takes ~1 min; medium is usually much faster.
_QUALITY = os.getenv("TRYON_OPENAI_QUALITY", "medium").lower()
_MAX_INPUT_PX = int(os.getenv("TRYON_OPENAI_MAX_PX", "1536"))

_PROMPT = (
    "Virtual try-on. The FIRST image is a real person. The SECOND image is a "
    "clothing item / garment. Generate a single photorealistic image of the "
    "SAME person from the first image now wearing the garment from the second "
    "image. "
    "IMPORTANT: Do NOT change the original photo of the user. Keep the person's "
    "face, facial features, expression, skin tone, hair, body shape, pose, and "
    "background EXACTLY as in the first image — identical, unmodified. Do NOT "
    "change the face structure, facial proportions, jawline, nose, eyes, or any "
    "facial geometry of the person — the face must remain 100% the same. Change "
    "ONLY the clothing to match the garment in the second image. Do not beautify, "
    "restyle, reshape, or alter the person in any way. "
    "Fit the garment naturally with realistic folds, lighting and shadows. "
    "Do not add text or watermarks."
)


def _content_type(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _downscale_for_upload(image_bytes: bytes) -> bytes:
    """Shrink huge phone photos so upload + edit is faster (quality unchanged for typical sizes)."""
    if _MAX_INPUT_PX <= 0:
        return image_bytes
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img) or img
        w, h = img.size
        longest = max(w, h)
        if longest <= _MAX_INPUT_PX:
            return image_bytes
        scale = _MAX_INPUT_PX / longest
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        img = img.convert("RGB").resize(new_size, Image.Resampling.LANCZOS)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=90, optimize=True)
        print(f"[try-on/openai] downscaled input {w}x{h} -> {new_size}")
        return out.getvalue()
    except Exception as e:
        print(f"[try-on/openai] downscale skipped ({e})")
        return image_bytes


async def generate_tryon_image(person_image_bytes: bytes, garment_image_bytes: bytes) -> bytes:
    """Generate a try-on composite via OpenAI image edit. Returns raw PNG bytes."""
    person_image_bytes = _downscale_for_upload(person_image_bytes)
    garment_image_bytes = _downscale_for_upload(garment_image_bytes)

    person = (f"person.{_content_type(person_image_bytes).split('/')[1]}",
              person_image_bytes, _content_type(person_image_bytes))
    garment = (f"garment.{_content_type(garment_image_bytes).split('/')[1]}",
               garment_image_bytes, _content_type(garment_image_bytes))

    print(f"[try-on/openai] model={_MODEL} size={_SIZE} quality={_QUALITY}")
    kwargs = dict(
        model=_MODEL,
        image=[person, garment],
        prompt=_PROMPT,
        size=_SIZE,
    )
    if _QUALITY and _QUALITY != "auto":
        kwargs["quality"] = _QUALITY

    resp = await _client.images.edit(**kwargs)
    return base64.b64decode(resp.data[0].b64_json)
