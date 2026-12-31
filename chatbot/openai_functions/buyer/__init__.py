"""
buyer/__init__.py
-----------------
Public API for the buyer package.

External callers should import only from here:
  from chatbot.openai_functions.buyer import generate_chat_response

Module map:
  config.py            — OpenAI client, model names, tunables
  prompts.py           — System prompt + user-memory context builder
  history.py           — Rolling in-process chat history per user
  memory.py            — Long-term user memory (chatbot_user_memory table)
  recommendations.py   — Live product search against the Listing table
  static_content.py    — Website policies + curated fashion trends
  tool_definitions.py  — OpenAI function schemas (BUYER_TOOLS)
  dispatcher.py        — dispatch_buyer_tool (name → handler routing)
  vision.py            — GPT-4o image analysis helpers
  agent.py             — generate_chat_response (main entry point)
"""

from .agent import generate_chat_response
from .history import get_last_assistant_message

__all__ = ["generate_chat_response", "get_last_assistant_message"]
