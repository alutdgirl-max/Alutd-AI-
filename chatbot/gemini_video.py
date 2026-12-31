import os
import base64
import httpx
import asyncio
from fastapi import UploadFile

async def generate_video_from_image(image: UploadFile, prompt: str) -> str:
    """
    Generate a video from an uploaded image and a text prompt using the Replicate API directly 
    (bypassing the Pydantic error in the SDK).
    """
    token = os.getenv("REPLICATE_API_TOKEN")
    if not token:
        raise Exception("REPLICATE_API_TOKEN is not set in your .env file!")
        
    image_bytes = await image.read()
    mime_type = image.content_type or "image/jpeg"
    base64_data = base64.b64encode(image_bytes).decode("utf-8")
    data_uri = f"data:{mime_type};base64,{base64_data}"
    
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }
    
    # We call the Minimax Video-01 endpoint directly
    url = "https://api.replicate.com/v1/models/minimax/video-01/predictions"
    payload = {
        "input": {
            "prompt": prompt,
            "first_frame_image": data_uri
        }
    }
    
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            
            prediction = response.json()
            get_url = prediction["urls"]["get"]
            
            # Poll the API until video generation is complete
            while prediction["status"] not in ["succeeded", "failed", "canceled"]:
                await asyncio.sleep(5)  # Wait 5 seconds between checks
                poll_response = await client.get(get_url, headers=headers)
                poll_response.raise_for_status()
                prediction = poll_response.json()
                
            if prediction["status"] == "succeeded":
                # Returns the URL to the generated MP4 file
                return prediction.get("output", "Video generated successfully!")
            else:
                msg = prediction.get("error", "Generation canceled or failed.")
                raise Exception(f"Replicate error: {msg}")
                
    except Exception as e:
        raise Exception(f"Failed to generate video via Replicate API: {str(e)}")
