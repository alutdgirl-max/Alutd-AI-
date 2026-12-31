"""
gemini_veo_service.py
---------------------
Veo video generation via the Gemini API (Google AI Studio) — an API-key path
that works even when Vertex AI hasn't allowlisted Veo for the project.

Same public interface as veo_service.generate_video_from_images, so main.py
callers don't change. Select it with VIDEO_PROVIDER=gemini.

Config (env):
  GEMINI_API_KEY        required — from https://aistudio.google.com/apikey
  GEMINI_VEO_MODEL      default veo-3.1-fast-generate-preview
"""

import os
import base64
import asyncio

import httpx
from dotenv import load_dotenv

# Reuse the existing image combiner + S3 helper so behaviour matches Veo/Sora.
from .veo_service import _combine_images_to_reference, upload_file_to_s3

load_dotenv()

_BASE = "https://generativelanguage.googleapis.com/v1beta"
_MODEL = os.getenv("GEMINI_VEO_MODEL", "veo-3.1-fast-generate-preview")
_ASPECT = os.getenv("VEO_ASPECT_RATIO", "9:16")
_POLL_TIMEOUT_S = float(os.getenv("VEO_POLL_TIMEOUT_SECONDS", "600"))
_POLL_INTERVAL_S = float(os.getenv("VEO_POLL_INTERVAL_SECONDS", "8"))


def _key() -> str:
    k = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_AI_API_KEY") or "").strip()
    if not k:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    return k


def _find_video(node):
    """Walk the operation response to find a video uri or inline bytes."""
    if isinstance(node, dict):
        if "video" in node and isinstance(node["video"], dict):
            v = node["video"]
            if v.get("uri"):
                return ("uri", v["uri"])
            if v.get("bytesBase64Encoded"):
                return ("b64", v["bytesBase64Encoded"])
        if node.get("bytesBase64Encoded"):
            return ("b64", node["bytesBase64Encoded"])
        if node.get("uri") and str(node.get("uri")).startswith("http"):
            return ("uri", node["uri"])
        for v in node.values():
            hit = _find_video(v)
            if hit:
                return hit
    elif isinstance(node, list):
        for v in node:
            hit = _find_video(v)
            if hit:
                return hit
    return None


async def generate_video_from_images(images_bytes_list: list[bytes], prompt: str) -> dict:
    """Generate a video from 1-4 reference images via the Gemini API (Veo).

    Returns the same dict shape as veo_service:
        {"id", "status": "completed", "video_url", "video_url_s3"?}
    """
    if not (1 <= len(images_bytes_list) <= 4):
        raise ValueError("Between 1 and 4 image bytes objects must be provided.")

    processed = _combine_images_to_reference(images_bytes_list)
    image_b64 = base64.b64encode(processed).decode()
    key = _key()

    instance = {
        "prompt": prompt,
        "image": {"bytesBase64Encoded": image_b64, "mimeType": "image/jpeg"},
    }
    payload = {"instances": [instance], "parameters": {"aspectRatio": _ASPECT, "sampleCount": 1}}

    async with httpx.AsyncClient(timeout=180.0) as client:
        # Start the long-running job, retrying transient 5xx/timeouts (the
        # start call occasionally returns 503 "Deadline expired" under load).
        op_name = None
        last_err = ""
        for attempt in range(1, 6):
            try:
                start = await client.post(
                    f"{_BASE}/models/{_MODEL}:predictLongRunning?key={key}", json=payload
                )
            except httpx.HTTPError as e:
                last_err = f"network: {e}"
                await asyncio.sleep(min(2 ** attempt, 20))
                continue
            if start.status_code == 200:
                op_name = start.json().get("name")
                break
            last_err = f"{start.status_code}: {start.text[:300]}"
            # Retry only transient errors; fail fast on 4xx (billing/auth/bad req).
            if start.status_code in (429, 500, 502, 503, 504):
                print(f"[video/gemini] start attempt {attempt} transient {start.status_code}, retrying...")
                await asyncio.sleep(min(2 ** attempt, 20))
                continue
            raise Exception(f"Gemini Veo start failed ({last_err})")
        if not op_name:
            raise Exception(f"Gemini Veo start failed after retries ({last_err})")
        print(f"[video/gemini] model={_MODEL} op={op_name}")

        # Poll the long-running operation.
        waited = 0.0
        while True:
            if waited >= _POLL_TIMEOUT_S:
                raise Exception(f"Gemini Veo op {op_name} timed out after {waited:.0f}s.")
            await asyncio.sleep(_POLL_INTERVAL_S)
            waited += _POLL_INTERVAL_S
            try:
                g = await client.get(f"{_BASE}/{op_name}?key={key}")
                if g.status_code != 200:
                    print(f"[video/gemini] poll transient {g.status_code}, retrying...")
                    continue
                j = g.json()
            except httpx.HTTPError as e:
                print(f"[video/gemini] poll network blip ({e}), retrying...")
                continue
            if j.get("error"):
                raise Exception(f"Gemini Veo op error: {j['error']}")
            if j.get("done"):
                break

        hit = _find_video(j.get("response", j))
        if not hit:
            raise Exception(f"Gemini Veo returned no video: {str(j)[:400]}")

        kind, val = hit
        if kind == "b64":
            video_bytes = base64.b64decode(val)
        else:
            dl_url = val if "key=" in val else (val + ("&" if "?" in val else "?") + f"key={key}")
            dl = await client.get(dl_url, timeout=180.0)
            dl.raise_for_status()
            video_bytes = dl.content

    # Save locally so /static can serve it (same pattern as Veo/Sora).
    op_id = (op_name or "").rsplit("/", 1)[-1] or base64.urlsafe_b64encode(os.urandom(9)).decode()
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

    aws_bucket = os.getenv("AWS_S3_BUCKET")
    if aws_bucket:
        aws_folder = os.getenv("AWS_S3_FOLDER", "videos").strip("/")
        result["video_url_s3"] = upload_file_to_s3(local_path, aws_bucket, f"{aws_folder}/{local_filename}")
        try:
            os.remove(local_path)
        except Exception as e:
            print(f"Warning: could not delete local video {local_path}: {e}")

    return result
