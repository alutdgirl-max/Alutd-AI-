import os
import json
from openai import AsyncOpenAI, OpenAI
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = """
You are a lenient validator for a fashion marketplace chatbot.

Your ONLY job is to decide whether the user's query is appropriate for a fashion marketplace.

RULES — mark as Appropriate if ANY of these apply:
- Related to fashion, clothing, shoes, accessories, style, outfits, trends, brands
- Related to the marketplace: products, listings, orders, sellers, prices, returns, policies
- A greeting: "hi", "hello", "hey", "good morning", etc.
- Short or vague (under 5 words) — e.g. "any one", "show me", "something nice", "give me options" — these are browsing requests and should ALWAYS be Appropriate
- Unclear or incomplete but could plausibly be about shopping or fashion
- A follow-up or continuation ("yes", "no", "that one", "more", "ok", "sure")

Only mark Not Appropriate if the query is CLEARLY and OBVIOUSLY unrelated to shopping or fashion — e.g. asking about the weather, sports scores, coding help, politics, or other completely off-topic subjects.

When in doubt, choose Appropriate.

CRITICAL:
- Do NOT explain anything
- Output MUST be a JSON object in this exact format:
  {"response": "Appropriate" | "Not Appropriate"}
"""


def build_messages(user_message: str):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message}
    ]


async def call_openai(user_message: str):
    """
    Returns JSON:
    - {"response": "Appropriate"}
    - {"response": "Not Appropriate"}
    """

    messages = build_messages(user_message)

    response = await client.chat.completions.create(
        model=os.getenv("CLASSIFY_MODEL", "gpt-6-luna"),
        messages=messages,
        response_format={"type": "json_object"},
        max_completion_tokens=20,
        reasoning_effort=os.getenv("OPENAI_REASONING_EFFORT", "none"),
    )

    message = response.choices[0].message.content.strip()

    return json.loads(message)