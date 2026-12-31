"""
tryon/storage.py
----------------
Persists a generated try-on image: always written under static/images
so the app can serve it, then uploaded to S3 when AWS_S3_BUCKET is set
(the local copy is removed after a successful upload).
"""

import os

# Shared S3 helper — the whole project uploads through this one function.
from services.video.sora_service import upload_file_to_s3

_LOCAL_DIR = os.path.join("static", "images")


def store_result_image(image_bytes: bytes, image_id: str) -> tuple[str, bool]:
    """Save the image and return (public_url, is_s3).

    is_s3 tells the caller whether the URL is an S3 URL or a local
    /static path, so the response can populate the right field.
    """
    os.makedirs(_LOCAL_DIR, exist_ok=True)
    filename = f"{image_id}_tryon.png"
    local_path = os.path.join(_LOCAL_DIR, filename)
    with open(local_path, "wb") as f:
        f.write(image_bytes)

    aws_bucket = os.getenv("AWS_S3_BUCKET")
    if aws_bucket:
        aws_folder = os.getenv("AWS_S3_FOLDER", "images").strip("/")
        try:
            s3_url = upload_file_to_s3(
                local_path, aws_bucket, f"{aws_folder}/{filename}", content_type="image/png"
            )
            try:
                os.remove(local_path)
            except Exception:
                pass
            return s3_url, True
        except Exception as s3_err:
            print(f"[try-on] S3 upload failed (serving locally): {s3_err}")

    return f"/static/images/{filename}", False
