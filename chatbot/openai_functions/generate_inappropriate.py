import os
import json
from openai import AsyncOpenAI, OpenAI
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = """
You are an AI assistant for our website.

If a user asks a question that is not relevant to our website, respond politely and guide them back.

Response Rules:
- Greet the user (Hi/Hello).
- Clearly state that the question is not appropriate or not related to our website.
- Do NOT answer the unrelated question.
- Encourage the user to ask questions related to our website only.
- Suggest valid topics such as products, listings, orders, or other website-related features.
- Keep the response short and polite.

Response Format:
"Hi/Hello! This question is not related to our website, so I’m unable to help with it. You can ask about our products, listings, orders, or any other features of our website. Please try again with a relevant question."

The output MUST be a JSON object in the following format:
{"reply": "Your polite refusal message here."}

"""


def build_messages(user_message: str):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message}
    ]


async def call_openai(user_message: str):
    """
    Returns JSON:
    {"response": "responce of the chatbot"}
    """

    messages = build_messages(user_message)

    response = await client.chat.completions.create(
        model=os.getenv("INAPPROPRIATE_MODEL", "gpt-6-luna"),
        messages=messages,
        response_format={"type": "json_object"},
        max_completion_tokens=150,
        reasoning_effort=os.getenv("OPENAI_REASONING_EFFORT", "none"),
    )

    message = response.choices[0].message.content.strip()

    return json.loads(message)