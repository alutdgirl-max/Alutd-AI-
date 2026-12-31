"""
buyer/vision.py
---------------
GPT-4o vision helpers: describe an uploaded outfit photo, and write the
one-line intro used when KNN visual matches replace model-picked products.
"""

import base64

from .config import (
    CHAT_MODEL,
    MAX_INTRO_TOKENS,
    MAX_VISION_TOKENS,
    REASONING_EFFORT,
    VISION_MODEL,
    openai_client,
)

_ANALYSIS_INSTRUCTIONS = (
    "Describe this clothing or outfit for a fashion recommendation system. "
    "Include: clothing type, color, style (minimalist/bohemian/glam/streetwear/classic), "
    "occasion (party/casual/formal/wedding), and any notable features. "
    "Be concise — 2-3 sentences."
)


async def analyze_outfit_image(image_bytes: bytes) -> str:
    """Return a short fashion description of the uploaded image."""
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    response = await openai_client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    },
                    {"type": "text", "text": _ANALYSIS_INSTRUCTIONS},
                ],
            }
        ],
        max_completion_tokens=MAX_VISION_TOKENS,
        reasoning_effort=REASONING_EFFORT,
    )
    return response.choices[0].message.content.strip()


async def visual_match_intro(image_context: str, user_message: str, match_count: int) -> str:
    """One friendly sentence introducing KNN results — products come from the index, not GPT."""
    prompt = (
        f"You are a fashion assistant. A user uploaded a clothing photo and we found "
        f"{match_count} visually similar products. "
        f"Image analysis: {image_context or 'a clothing item'}. User said: '{user_message}'. "
        f"Write ONE short friendly sentence introducing these {match_count} visually similar results. "
        f"Do not list or describe any products — just the intro."
    )
    response = await openai_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=MAX_INTRO_TOKENS,
        reasoning_effort=REASONING_EFFORT,
    )
    return response.choices[0].message.content.strip()
