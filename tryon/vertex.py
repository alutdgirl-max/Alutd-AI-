"""
tryon/vertex.py
---------------
The Vertex AI virtual-try-on-001 prediction call: two images in,
one generated PNG out.
"""

import asyncio
import base64

import httpx

from .config import LOCATION, MODEL, PROJECT_ID, get_access_token

_REQUEST_TIMEOUT_SECONDS = 180.0

_ENDPOINT = (
    f"https://{LOCATION}-aiplatform.googleapis.com/v1beta1"
    f"/projects/{PROJECT_ID}/locations/{LOCATION}"
    f"/publishers/google/models/{MODEL}:predict"
)


async def generate_tryon_image(person_image_bytes: bytes, garment_image_bytes: bytes) -> bytes:
    """Generate a try-on composite via Vertex AI. Returns raw PNG bytes."""
    token = await asyncio.to_thread(get_access_token)

    # Payload format per the official docs:
    # https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/virtual-try-on-api
    #   personImage   → { "image": { "bytesBase64Encoded": ... } }
    #   productImages → array of the same shape (NOT singular)
    # mimeType is not part of the image sub-object for this model.
    payload = {
        "instances": [
            {
                "personImage": {
                    "image": {"bytesBase64Encoded": base64.b64encode(person_image_bytes).decode()},
                },
                "productImages": [
                    {"image": {"bytesBase64Encoded": base64.b64encode(garment_image_bytes).decode()}},
                ],
            }
        ],
        "parameters": {"sampleCount": 1},
    }
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=_REQUEST_TIMEOUT_SECONDS) as client:
        resp = await client.post(_ENDPOINT, headers=headers, json=payload)
        if resp.is_success:
            image_b64 = resp.json()["predictions"][0]["bytesBase64Encoded"]
            return base64.b64decode(image_b64)

        err = resp.json().get("error", {}) if resp.content else {}
        print(f"[try-on] Vertex AI error → {resp.status_code} {err.get('message', resp.text)}")
        resp.raise_for_status()
