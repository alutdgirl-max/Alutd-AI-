import os
import base64
from openai import AsyncOpenAI
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = """
You are an expert fashion and e-commerce copywriter.
Your task is to take basic product information (category, brand, price, and details) and enhance it into an engaging, professional, and highly appealing e-commerce product description.
Highlight potential benefits, style tips, and use persuasive language.
If a photo is provided, incorporate its visual details (colors, patterns, style, fabric feel, cut) into the enhanced description.
Keep the final description concise but impactful (around 1-2 line).
"""

async def call_openai(
    category: str, 
    price: str, 
    brand: str, 
    details: str = None, 
    image_bytes: bytes = None, 
    mime_type: str = "image/jpeg"
):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]
    
    product_info = f"Category: {category}\nBrand: {brand}\nPrice: {price}"
    if details:
        product_info += f"\nDetails: {details}"
        
    user_content = [
        {"type": "text", "text": f"Please enhance this product description based on the following information:\n{product_info}"}
    ]

    if image_bytes:
        base64_image = base64.b64encode(image_bytes).decode("utf-8")
        user_content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:{mime_type};base64,{base64_image}"
            }
        })

    messages.append({"role": "user", "content": user_content})
    response = await client.chat.completions.create(
        model=os.getenv("ENHANCE_DESCRIPTION_MODEL", "gpt-6-luna"),
        messages=messages,
        max_completion_tokens=800,
        reasoning_effort=os.getenv("OPENAI_REASONING_EFFORT", "none"),
    )
    return response.choices[0].message.content.strip()