"""
buyer/config.py
---------------
Shared configuration for the buyer chat package: the OpenAI client and
the tunables every other module reads from one place.
"""

import os

from dotenv import find_dotenv, load_dotenv
from openai import AsyncOpenAI

load_dotenv(find_dotenv())

# Single shared async client for every buyer-chat OpenAI call.
openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Models — GPT-6 Luna (efficient high-volume chat/vision).
# Chat Completions tool calling requires reasoning_effort="none".
CHAT_MODEL = os.getenv("BUYER_CHAT_MODEL", "gpt-6-luna")
VISION_MODEL = os.getenv("BUYER_VISION_MODEL", "gpt-6-luna")
# Required for function calling on Chat Completions with GPT-6 Luna.
REASONING_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", "none")

# Token limits. MAX_REPLY_TOKENS is a safety cap, not a target — you're billed
# for actual output. 4 products (descriptions capped at 300 chars) + reply run
# ~1.1k tokens, so 2500 is comfortable headroom and prevents runaway generation.
MAX_REPLY_TOKENS = int(os.getenv("BUYER_MAX_REPLY_TOKENS", "2500"))
MAX_VISION_TOKENS = 200
MAX_INTRO_TOKENS = 80        # one-sentence intro for visual matches

# Behaviour
MAX_HISTORY_MESSAGES = 8     # rolling window of user/assistant turns per user
RECOMMENDATION_COUNT = 4     # products returned per recommendation
