import os
import httpx
import io
import boto3
from botocore.exceptions import BotoCoreError, NoCredentialsError, ClientError
from PIL import Image
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()



def upload_file_to_s3(file_path: str, bucket_name: str, object_name: str = None, content_type: str = "video/mp4") -> str:
    """Upload a local file to S3 and return the public URL."""
    if object_name is None:
        object_name = os.path.basename(file_path)

    s3_region = os.getenv("AWS_REGION")
    s3_client = boto3.client(
        "s3",
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name=s3_region,
    )

    try:
        extra_args = {"ContentType": content_type}
        if os.getenv("AWS_S3_ALLOW_ACL", "true").lower() in ["true", "1", "yes"]:
            extra_args["ACL"] = "public-read"

        try:
            with open(file_path, "rb") as f:
                s3_client.upload_fileobj(
                    f,
                    bucket_name,
                    object_name,
                    ExtraArgs=extra_args,
                )
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") == "AccessControlListNotSupported":
                extra_args.pop("ACL", None)
                with open(file_path, "rb") as f_retry:
                    s3_client.upload_fileobj(
                        f_retry,
                        bucket_name,
                        object_name,
                        ExtraArgs=extra_args,
                    )
            else:
                raise

        if s3_region:
            return f"https://{bucket_name}.s3.{s3_region}.amazonaws.com/{object_name}"
        else:
            return f"https://{bucket_name}.s3.amazonaws.com/{object_name}"

    except (BotoCoreError, NoCredentialsError, ClientError) as e:
        raise Exception(f"Failed to upload video to S3: {str(e)}")

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

async def generate_video_from_images(images_bytes_list: list[bytes], prompt: str):
    """
    Generate video using OpenAI Sora (Direct API call to bypass SDK validation)
    Note: Sora currently supports only single image input
    """
    api_key = os.getenv("OPENAI_API_KEY")
    
    # 1. Process and combine 1 to 3 images into a single 720x1280 frame for Sora
    try:
        images = [Image.open(io.BytesIO(b)) for b in images_bytes_list]
        
        # Create a blank white canvas for the vertical video frame (720x1280)
        canvas = Image.new('RGB', (720, 1280), (255, 255, 255))
        num_images = len(images)
        section_height = 1280 // num_images
        
        for i, img in enumerate(images):
            # Convert to RGB if needed (e.g., PNG with transparent background)
            if img.mode in ('RGBA', 'P'):
                img = img.convert('RGB')
            
            # Resize image to fit its section while maintaining aspect ratio
            img.thumbnail((720, section_height), Image.Resampling.LANCZOS)
            
            # Calculate coordinates to center the image in its vertical section
            x = (720 - img.width) // 2
            y = (i * section_height) + (section_height - img.height) // 2
            canvas.paste(img, (x, y))
        
        # Save the combined collage back to bytes
        buffer = io.BytesIO()
        canvas.save(buffer, format="JPEG")
        processed_bytes = buffer.getvalue()
    except Exception as e:
        raise Exception(f"Failed to process/combine images: {str(e)}")
    
    # 2. Upload the resized image first to OpenAI
    upload = await client.files.create(
        file=("image.jpg", processed_bytes),
        purpose="vision"
    )
    input_reference = {"file_id": upload.id}

    # 3. Call the Video API directly using httpx
    url = "https://api.openai.com/v1/videos"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": "sora-2",
        "prompt": prompt,
        "input_reference": input_reference,  # Single image reference object
        "size": "720x1280"
    }

    try:
        async with httpx.AsyncClient(timeout=60.0) as http_client:
            # 1. Start generation
            response = await http_client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            job = response.json()
            job_id = job.get("id")
            
            if not job_id:
                return job # Fallback if it's a direct response
                
            # 2. Poll for completion
            poll_url = f"{url}/{job_id}"
            import asyncio
            while True:
                poll_response = await http_client.get(poll_url, headers=headers)
                poll_response.raise_for_status()
                job = poll_response.json()
                
                status = job.get("status")
                if status == "completed":
                    # 3. Download the video content from OpenAI
                    content_url = f"{poll_url}/content"
                    content_response = await http_client.get(content_url, headers=headers)
                    content_response.raise_for_status()
                    
                    # 4. Save locally to serve via static files
                    os.makedirs(os.path.join("static", "videos"), exist_ok=True)
                    local_filename = f"{job_id}.mp4"
                    local_path = os.path.join("static", "videos", local_filename)
                    with open(local_path, "wb") as f:
                        f.write(content_response.content)

                    # 5. Optional S3 upload (if environment variables are configured)
                    aws_bucket = os.getenv("AWS_S3_BUCKET")
                    if aws_bucket:
                        aws_folder = os.getenv("AWS_S3_FOLDER", "videos").strip("/")
                        s3_object_name = f"{aws_folder}/{local_filename}"
                        s3_url = upload_file_to_s3(local_path, aws_bucket, s3_object_name)
                        job["video_url_s3"] = s3_url
                        # Delete local file after successful S3 upload to save storage
                        try:
                            os.remove(local_path)
                        except Exception as remove_error:
                            print(f"Warning: Could not delete local video file {local_path}: {str(remove_error)}")

                    # 6. Return local info
                    job["video_url"] = f"/static/videos/{local_filename}"
                    return job
                    
                if status == "failed":
                    raise Exception(f"Sora generation failed: {job.get('error')}")
                
                await asyncio.sleep(5)
            
    except Exception as e:
        if hasattr(e, 'response') and e.response is not None:
            raise Exception(f"Sora API error: {e.response.text}")
        raise e