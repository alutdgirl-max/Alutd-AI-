"""
seller/__init__.py
------------------
Public API for the seller package.

External callers should import only from here:
  from chatbot.openai_functions.seller import call_seller_openai

Module map:
  config.py            — API base URL, auth headers, shared stores
  tool_definitions.py  — OpenAI function schemas (SELLER_TOOLS)
  handlers.py          — Async HTTP handle_* functions (one per tool)
  dispatcher.py        — dispatch_seller_tool (name → handler routing)
  session.py           — In-memory session store
  prompts.py           — System prompt builder
  ui.py                — UI widget constants, builders, and detector
  agent.py             — GPT-4o agentic loop, session sync, step inference
  main.py              — call_seller_openai (main entry point)
"""

from .main import call_seller_openai

__all__ = ["call_seller_openai"]
