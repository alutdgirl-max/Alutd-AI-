"""
Video generation service backed by Google Vertex AI Veo 3 Fast
(model: veo-3.0-fast-generate-001).

Mirrors the public interface of sora_service.generate_video_from_images so
callers do not need to change. Reuses the S3 uploader from sora_service.
"""

import os
import io
import base64
import asyncio
from urllib.parse import quote
import httpx
from PIL import Image
from dotenv import load_dotenv
from google.oauth2 import service_account
import google.auth.transport.requests

# Reuse the existing S3 helper so we don't duplicate it.
from .sora_service import upload_file_to_s3  # re-exported below

load_dotenv()

# ---- GCP / Veo config (same project & creds as the tryon package) ----
_CREDS_FILE = os.getenv(
    "GOOGLE_APPLICATION_CREDENTIALS",
    "precise-window-495108-q2-620a2e3d7804.json",
)
_PROJECT_ID = os.getenv("GCP_PROJECT_ID", "precise-window-495108-q2")
_LOCATION   = os.getenv("GCP_LOCATION", "us-central1")
_MODEL      = os.getenv("VEO_MODEL", "veo-3.0-fast-generate-001")
_SCOPES     = ["https://www.googleapis.com/auth/cloud-platform"]

# Tunables
_DURATION_SECONDS = int(os.getenv("VEO_DURATION_SECONDS", "8"))
_ASPECT_RATIO     = os.getenv("VEO_ASPECT_RATIO", "9:16")     # 9:16 matches the old 720x1280 Sora output
_RESOLUTION       = os.getenv("VEO_RESOLUTION", "720p")        # "720p" or "1080p"
_GENERATE_AUDIO   = os.getenv("VEO_GENERATE_AUDIO", "true").lower() in ("true", "1", "yes")
_PERSON_GENERATION = os.getenv("VEO_PERSON_GENERATION", "allow_adult")

_POLL_INTERVAL_SECONDS = float(os.getenv("VEO_POLL_INTERVAL_SECONDS", "10"))
_POLL_TIMEOUT_SECONDS  = float(os.getenv("VEO_POLL_TIMEOUT_SECONDS", "600"))  # 10 min

_credentials = None


def _load_credentials():
    """Service-account key file if present, else Application Default Credentials
    (covers `gcloud auth application-default login` — no JSON key needed)."""
    if _CREDS_FILE and os.path.exists(_CREDS_FILE):
        return service_account.Credentials.from_service_account_file(_CREDS_FILE, scopes=_SCOPES)
    import google.auth
    creds, _ = google.auth.default(scopes=_SCOPES)
    return creds


def _get_access_token() -> str:
    global _credentials
    if _credentials is None:
        _credentials = _load_credentials()
    _credentials.refresh(google.auth.transport.requests.Request())
    return _credentials.token


def _combine_images_to_reference(images_bytes_list: list[bytes]) -> bytes:
    """Combine 1-4 images into a single 720x1280 vertical JPEG.
    1 image  → full canvas
    2 images → top / bottom halves
    3 images → three equal horizontal bands
    4 images → 2×2 grid (720×640 each cell)
    """
    images = [Image.open(io.BytesIO(b)) for b in images_bytes_list]
    num_images = len(images)
    canvas = Image.new("RGB", (720, 1280), (255, 255, 255))

    if num_images <= 3:
        section_height = 1280 // num_images
        for i, img in enumerate(images):
            if img.mode in ("RGBA", "P"):
                img = img.convert("RGB")
            img.thumbnail((720, section_height), Image.Resampling.LANCZOS)
            x = (720 - img.width) // 2
            y = i * section_height + (section_height - img.height) // 2
            canvas.paste(img, (x, y))
    else:
        # 2×2 grid for 4 images
        cell_w, cell_h = 360, 640
        positions = [(0, 0), (360, 0), (0, 640), (360, 640)]
        for img, (px, py) in zip(images, positions):
            if img.mode in ("RGBA", "P"):
                img = img.convert("RGB")
            img.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
            x = px + (cell_w - img.width) // 2
            y = py + (cell_h - img.height) // 2
            canvas.paste(img, (x, y))

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _endpoint(suffix: str) -> str:
    return (
        f"https://{_LOCATION}-aiplatform.googleapis.com/v1"
        f"/projects/{_PROJECT_ID}/locations/{_LOCATION}"
        f"/publishers/google/models/{_MODEL}:{suffix}"
    )


async def generate_video_from_images(images_bytes_list: list[bytes], prompt: str) -> dict:
    """
    Generate a video from 1-3 reference images using Veo 3 Fast.

    Returns a dict shaped like the old Sora response so main.py keeps working:
        {
            "id":            <operation id>,
            "status":        "completed",
            "video_url":     "/static/videos/<id>.mp4",
            "video_url_s3":  "<https url>"   # only if AWS_S3_BUCKET is set
        }
    """
    if not (1 <= len(images_bytes_list) <= 4):
        raise ValueError("Between 1 and 4 image bytes objects must be provided.")

    # 1. Build a single 720x1280 reference frame (same as the Sora flow).
    try:
        processed_bytes = _combine_images_to_reference(images_bytes_list)
    except Exception as e:
        raise Exception(f"Failed to process/combine images: {str(e)}")

    image_b64 = base64.b64encode(processed_bytes).decode()

    # 2. Get a Vertex AI access token (blocking I/O off the loop).
    token = await asyncio.to_thread(_get_access_token)
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    payload = {
        "instances": [{
            "prompt": prompt,
            "image": {
                "bytesBase64Encoded": image_b64,
                "mimeType": "image/jpeg",
            },
        }],
        "parameters": {
            "aspectRatio": _ASPECT_RATIO,
            "durationSeconds": _DURATION_SECONDS,
            "sampleCount": 1,
            "resolution": _RESOLUTION,
            "generateAudio": _GENERATE_AUDIO,
            "personGeneration": _PERSON_GENERATION,
        },
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        # 3. Kick off the long-running prediction.
        start_resp = await client.post(
            _endpoint("predictLongRunning"), headers=headers, json=payload
        )
        if not start_resp.is_success:
            err = start_resp.json().get("error", {}) if start_resp.content else {}
            raise Exception(
                f"Veo start failed ({start_resp.status_code}): "
                f"{err.get('message', start_resp.text)}"
            )
        operation_name = start_resp.json().get("name")
        if not operation_name:
            raise Exception(f"Veo start returned no operation name: {start_resp.text}")

        # 4. Poll the LRO until done (or timeout).
        fetch_url = _endpoint("fetchPredictOperation")
        deadline = asyncio.get_event_loop().time() + _POLL_TIMEOUT_SECONDS
        op_json: dict = {}
        while True:
            poll_resp = await client.post(
                fetch_url, headers=headers, json={"operationName": operation_name}
            )
            poll_resp.raise_for_status()
            op_json = poll_resp.json()

            if op_json.get("done"):
                break
            if asyncio.get_event_loop().time() > deadline:
                raise Exception(
                    f"Veo generation timed out after {_POLL_TIMEOUT_SECONDS}s "
                    f"(operation={operation_name})"
                )
            await asyncio.sleep(_POLL_INTERVAL_SECONDS)

        if "error" in op_json:
            raise Exception(f"Veo generation failed: {op_json['error']}")

        # 5. Extract the video bytes. Veo returns either base64 or a GCS URI,
        #    nested under response.videos[0] (sometimes generatedSamples[0].video).
        response_obj = op_json.get("response", {}) or {}
        videos = (
            response_obj.get("videos")
            or response_obj.get("generatedSamples")
            or []
        )
        if not videos:
            raise Exception(f"Veo response contained no videos: {op_json}")

        first = videos[0]
        video_node = first.get("video", first)  # generatedSamples shape vs videos shape
        video_bytes: bytes | None = None

        if "bytesBase64Encoded" in video_node:
            video_bytes = base64.b64decode(video_node["bytesBase64Encoded"])
        elif "gcsUri" in video_node:
            # Fetch from GCS using the same bearer token.
            gcs_uri = video_node["gcsUri"]
            # gs://bucket/path/to/file.mp4  ->  https download URL
            assert gcs_uri.startswith("gs://"), f"Unexpected gcsUri: {gcs_uri}"
            bucket, _, obj = gcs_uri[5:].partition("/")
            # GCS JSON API expects the object name URL-encoded as a single path segment.
            gcs_https = (
                f"https://storage.googleapis.com/storage/v1/b/{bucket}"
                f"/o/{quote(obj, safe='')}?alt=media"
            )
            dl = await client.get(gcs_https, headers={"Authorization": f"Bearer {token}"})
            dl.raise_for_status()
            video_bytes = dl.content
        else:
            raise Exception(f"Veo video node missing bytes/gcsUri: {video_node}")

    # 6. Save locally so /static can serve it (same pattern as Sora flow).
    op_id = operation_name.rsplit("/", 1)[-1]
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

    # 7. Optional S3 upload — same env vars and helper as the Sora path.
    aws_bucket = os.getenv("AWS_S3_BUCKET")
    if aws_bucket:
        aws_folder = os.getenv("AWS_S3_FOLDER", "videos").strip("/")
        s3_object_name = f"{aws_folder}/{local_filename}"
        s3_url = upload_file_to_s3(local_path, aws_bucket, s3_object_name)
        result["video_url_s3"] = s3_url
        try:
            os.remove(local_path)
        except Exception as remove_error:
            print(
                f"Warning: could not delete local video file {local_path}: "
                f"{str(remove_error)}"
            )

    return result


__all__ = ["generate_video_from_images", "upload_file_to_s3"]
