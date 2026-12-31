import os
import json
import base64
from openai import AsyncOpenAI
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = """
You are an AI assistant that identifies the clothing brand from a single uploaded image.
If the clothing clearly belongs to a known luxury fashion brand, return the brand name.
If the item is not obviously a luxury brand or cannot be identified, return Unknown.

Output must be a JSON object with the following fields:
- brand: detected brand name or Unknown
- confidence: high, medium, or low
- reason: a short explanation for the decision
"""

async def call_openai(image_bytes: bytes, mime_type: str = "image/jpeg"):
    encoded_image = base64.b64encode(image_bytes).decode("utf-8")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Identify the clothing brand from this image. If the brand is a luxury or designer brand, return its name. If you cannot identify it reliably, return Unknown."},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{encoded_image}"
                    }
                }
            ]
        }
    ]

    response = await client.chat.completions.create(
        model=os.getenv("IDENTIFY_BRAND_MODEL", "gpt-6-luna"),
        messages=messages,
        response_format={"type": "json_object"},
        max_completion_tokens=200,
        reasoning_effort=os.getenv("OPENAI_REASONING_EFFORT", "none"),
    )

    text = response.choices[0].message.content.strip()
    usage = {
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens
    }

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = {
            "brand": text or "Unknown",
            "confidence": "low",
            "reason": "Unable to parse JSON response from OpenAI."
        }

    return parsed, usage
