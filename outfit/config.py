"""
outfit/config.py
----------------
Tunables for the outfit builder and the shared OpenAI client.
"""

import os

from dotenv import find_dotenv, load_dotenv
from openai import AsyncOpenAI

load_dotenv(find_dotenv())

openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Model used to curate the outfit and write the styling reasons.
CURATION_MODEL = os.getenv("OUTFIT_CURATION_MODEL", "gpt-6-luna")
REASONING_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", "none")
MAX_CURATION_TOKENS = 1200

# How many candidates to pull per complementary slot, and how many of the
# top-scored ones to hand to the model for the final pick.
CANDIDATE_POOL_PER_SLOT = 8
SHORTLIST_PER_SLOT = 3

# Final outfit size — the stylist picks the best N pieces overall (each
# from a different slot) that suit the user, not one per available slot.
MAX_OUTFIT_PIECES = 2

# When the user has no saved budget, keep combo pieces within this
# multiple of the anchor's price so a $2000 bag isn't paired with a $15 top.
PRICE_BAND = (0.3, 3.0)
