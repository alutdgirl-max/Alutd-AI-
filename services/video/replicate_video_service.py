"""
replicate_video_service.py
--------------------------
TEMPORARY video backend using Replicate (open-source image->video models),
while Google Vertex Veo is billing-blocked.

Same public interface as veo_service.generate_video_from_images, so main.py
callers don't change. Select it with VIDEO_PROVIDER=replicate (default) and
switch back with VIDEO_PROVIDER=veo.

Config (env):
  REPLICATE_API_TOKEN     required — get one at replicate.com/account/api-tokens
  REPLICATE_VIDEO_MODEL   owner/name (default: wan-video/wan-2.2-i2v-fast)

The model's input schema is fetched from Replicate at call time, so the image
and prompt are mapped to whatever the chosen model actually expects — no need
to hardcode per-model input keys.
"""

import os
import base64
import asyncio

import httpx
from dotenv import load_dotenv

# Reuse the existing image combiner + S3 helper so behaviour matches Veo/Sora.
from .veo_service import _combine_images_to_reference, upload_file_to_s3

load_dotenv()

_API = "https://api.replicate.com/v1"
_MODEL = os.getenv("REPLICATE_VIDEO_MODEL", "wan-video/wan-2.2-i2v-fast")
_POLL_TIMEOUT_S = float(os.getenv("REPLICATE_VIDEO_TIMEOUT", "600"))  # 10 min
_POLL_INTERVAL_S = 3.0

# Candidate input-property names for the reference image / prompt, most
# specific first. The actual model schema is consulted to pick the real one.
_IMAGE_KEYS = (
    "image", "input_image", "first_frame_image", "start_image",
    "image_url", "img", "reference_image", "init_image",
)
_PROMPT_KEYS = ("prompt", "text", "caption")


def _token() -> str:
    tok = os.getenv("REPLICATE_API_TOKEN", "").strip().strip('"')
    if not tok:
        raise RuntimeError("REPLICATE_API_TOKEN is not set.")
    return tok


def _headers() -> dict:
    return {"Authorization": f"Bearer {_token()}", "Content-Type": "application/json"}


def _pick_input_keys(schema: dict) -> tuple[str, str | None]:
    """From a model's input schema, choose the image key and (optional) prompt key."""
    props = (
        schema.get("components", {})
        .get("schemas", {})
        .get("Input", {})
        .get("properties", {})
    )
    names = list(props.keys())
    image_key = next((k for k in _IMAGE_KEYS if k in names), None)
    if image_key is None:
        # Fall back to any uri-formatted property that mentions image/frame.
        for k, v in props.items():
            fmt = (v or {}).get("format")
            if fmt == "uri" and any(w in k.lower() for w in ("image", "frame", "img")):
                image_key = k
                break
    if image_key is None:
        raise RuntimeError(f"No image input found in model schema (props={names}).")
    prompt_key = next((k for k in _PROMPT_KEYS if k in names), None)
    return image_key, prompt_key


def _extract_output_url(output):
    """Video models return a url string, a list of urls, or a dict wrapper."""
    if isinstance(output, str):
        return output
    if isinstance(output, list) and output:
        return _extract_output_url(output[-1])
    if isinstance(output, dict):
        for k in ("video", "output", "url", "mp4"):
            if k in output:
                return _extract_output_url(output[k])
    return None


async def generate_video_from_images(images_bytes_list: list[bytes], prompt: str) -> dict:
    """Generate a video from 1-4 reference images via Replicate.

    Returns the same dict shape as veo_service:
        {"id", "status": "completed", "video_url", "video_url_s3"?}
    """
    if not (1 <= len(images_bytes_list) <= 4):
        raise ValueError("Between 1 and 4 image bytes objects must be provided.")

    processed_bytes = _combine_images_to_reference(images_bytes_list)
    image_data_uri = "data:image/png;base64," + base64.b64encode(processed_bytes).decode()

    async with httpx.AsyncClient(timeout=60.0) as client:
        # 1. Fetch model schema → discover the right input keys.
        owner_name = _MODEL.strip("/")
        m = await client.get(f"{_API}/models/{owner_name}", headers=_headers())
        if m.status_code != 200:
            raise RuntimeError(f"Replicate model '{_MODEL}' not accessible: {m.status_code} {m.text[:200]}")
        schema = (m.json().get("latest_version") or {}).get("openapi_schema", {})
        image_key, prompt_key = _pick_input_keys(schema)

        model_input = {image_key: image_data_uri}
        if prompt_key and prompt:
            model_input[prompt_key] = prompt

        # 2. Create the prediction against the model's latest version.
        create = await client.post(
            f"{_API}/models/{owner_name}/predictions",
            headers=_headers(),
            json={"input": model_input},
        )
        if create.status_code not in (200, 201):
            raise RuntimeError(f"Replicate create failed: {create.status_code} {create.text[:300]}")
        pred = create.json()
        pred_id = pred.get("id")
        print(f"[video/replicate] model={_MODEL} image_key={image_key} prompt_key={prompt_key} id={pred_id}")

        # 3. Poll until it finishes.
        waited = 0.0
        status = pred.get("status")
        while status not in ("succeeded", "failed", "canceled"):
            if waited >= _POLL_TIMEOUT_S:
                raise RuntimeError(f"Replicate prediction {pred_id} timed out after {waited:.0f}s.")
            await asyncio.sleep(_POLL_INTERVAL_S)
            waited += _POLL_INTERVAL_S
            g = await client.get(f"{_API}/predictions/{pred_id}", headers=_headers())
            g.raise_for_status()
            pred = g.json()
            status = pred.get("status")

        if status != "succeeded":
            raise RuntimeError(f"Replicate prediction {pred_id} {status}: {pred.get('error')}")

        video_url = _extract_output_url(pred.get("output"))
        if not video_url:
            raise RuntimeError(f"Replicate returned no video URL: {pred.get('output')}")

        # 4. Download the mp4.
        dl = await client.get(video_url, timeout=180.0)
        dl.raise_for_status()
        video_bytes = dl.content

    # 5. Save locally so /static can serve it (same pattern as Veo/Sora).
    op_id = pred_id or base64.urlsafe_b64encode(os.urandom(9)).decode()
    os.makedirs(os.path.join("static", "videos"), exist_ok=True)
    local_filename = f"{op_id}.mp4"
    local_path = os.path.join("static", "videos", local_filename)
    with open(local_path, "wb") as f:
        f.write(video_bytes)

    result: dict = {
        "id": op_id,
        "status": "completed",
        "video_url": f"/static/videos/{local_filename}",
    }

    # 6. Optional S3 upload — same env vars/helper as the Veo path.
    aws_bucket = os.getenv("AWS_S3_BUCKET")
    if aws_bucket:
        aws_folder = os.getenv("AWS_S3_FOLDER", "videos").strip("/")
        s3_object_name = f"{aws_folder}/{local_filename}"
        result["video_url_s3"] = upload_file_to_s3(local_path, aws_bucket, s3_object_name)
        try:
            os.remove(local_path)
        except Exception as e:
            print(f"Warning: could not delete local video {local_path}: {e}")

    return result
