"""
seller_response.py
------------------
Backward-compatibility shim.

All logic has moved to the `seller/` package.
This file re-exports the public API so existing imports continue to work:

  from chatbot.openai_functions.seller_response import call_seller_openai
"""

from chatbot.openai_functions.seller import call_seller_openai  # noqa: F401

__all__ = ["call_seller_openai"]
