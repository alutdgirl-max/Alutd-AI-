"""
buyer/agent.py
--------------
Buyer chat orchestration — the package's main entry point.

Flow per message:
  1. Analyze the uploaded image, if any (vision.py).
  2. Visual-match short-circuit: when KNN matches exist, GPT only writes
     the intro sentence and the matches are returned as-is.
  3. Load the user's long-term memory (memory.py) and build the prompt:
     system + memory + rolling history + the new message.
  4. Let the model call tools (dispatcher.py), then produce the final
     {"reply": ..., "products": ...} payload.
"""

import json

from . import history, vision
from .config import CHAT_MODEL, MAX_REPLY_TOKENS, REASONING_EFFORT, openai_client
from .dispatcher import dispatch_buyer_tool
from .memory import load_user_memory, update_user_memory
from .prompts import SYSTEM_PROMPT, memory_note
from .tool_definitions import BUYER_TOOLS


def _build_messages(user_id: str, user_message: str, image_context: str, memory: dict) -> list[dict]:
    # Constant system prompt first (always a cache hit), user memory as a
    # separate note after it so the big block stays byte-identical for everyone.
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    note = memory_note(memory)
    if note:
        messages.append({"role": "system", "content": note})
    messages.extend(history.get_history(user_id))

    if image_context:
        user_message = (
            f"[User shared an image. Fashion analysis: {image_context}]\n\n"
            f"User message: {user_message}"
        )
    messages.append({"role": "user", "content": user_message})
    return messages


# Enough rounds for activity check → search → save interaction + memory.
_MAX_TOOL_ROUNDS = 5


async def _run_tool_loop(messages: list[dict], user_id: str, trace: list) -> str:
    """Let the model call tools across rounds until it produces a final answer.

    Every dispatched call is appended to `trace` as (name, args, result) so
    the caller can persist learnings even when the model forgets to.
    """
    for _ in range(_MAX_TOOL_ROUNDS):
        response = await openai_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            tools=BUYER_TOOLS,
            tool_choice="auto",
            response_format={"type": "json_object"},
            max_completion_tokens=MAX_REPLY_TOKENS,
            reasoning_effort=REASONING_EFFORT,
        )
        message = response.choices[0].message

        if not message.tool_calls:
            return message.content.strip()

        messages.append(message)
        for tool_call in message.tool_calls:
            args = json.loads(tool_call.function.arguments)
            result = await dispatch_buyer_tool(tool_call.function.name, args, user_id)
            trace.append((tool_call.function.name, args, result))
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_call.function.name,
                    "content": result,
                }
            )

    # Round budget exhausted — force a final answer without tools.
    final = await openai_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        response_format={"type": "json_object"},
        max_completion_tokens=MAX_REPLY_TOKENS,
        reasoning_effort=REASONING_EFFORT,
    )
    return final.choices[0].message.content.strip()


# Placeholder values the model passes when the user didn't state a preference.
_NON_PREFERENCES = {"", "any", "all", "none", "no", "n/a", "open"}


def _signals_from_search(args: dict) -> dict:
    """Derive memory signals from a get_product_recommendations call."""
    signals: dict = {}

    def _clean(key: str) -> str:
        value = (args.get(key) or "").strip().lower()
        return "" if value in _NON_PREFERENCES else value

    category, style = _clean("category"), _clean("style")
    color, clothing_type = _clean("color"), _clean("clothing_type")

    interests = [v for v in (category, clothing_type) if v]
    if interests:
        signals["interests"] = interests
    if category:
        signals["occasions"] = [category]
    if style:
        signals["favorite_styles"] = [style]
    if color:
        signals["favorite_colors"] = [color]
    if clothing_type:
        signals["last_searched"] = clothing_type
    if args.get("max_price") is not None:
        signals["price_max"] = args["max_price"]
    return signals


async def _persist_learnings(user_id: str, user_message: str, trace: list) -> None:
    """Guarantee preference + interaction saves after a recommendation.

    The prompt asks the model to call update_user_memory and
    save_interaction itself, but that is not reliable — so whenever a
    search ran and the model skipped a save tool, save it here in code.
    """
    searches = [(args, result) for name, args, result in trace
                if name == "get_product_recommendations"]
    if not searches:
        return
    args, result = searches[-1]
    called = {name for name, _, _ in trace}

    if "update_user_memory" not in called:
        signals = _signals_from_search(args)
        if signals:
            try:
                await update_user_memory(user_id, signals)
            except Exception as e:
                print(f"[memory] auto-save failed for {user_id}: {e}")

    if "save_interaction" not in called:
        try:
            from chatbot.user_preferences import add_interaction

            products = json.loads(result)
            await add_interaction(
                user_id=user_id,
                context=args.get("category") or args.get("clothing_type") or "",
                query=user_message,
                recommended_ids=[p["id"] for p in products if isinstance(p, dict) and p.get("id")],
            )
            print(f"[interaction] auto-saved for {user_id}")
        except Exception as e:
            print(f"[interaction] auto-save failed for {user_id}: {e}")


async def generate_chat_response(
    user_message: str,
    user_id: str = "default",
    image_bytes: bytes | None = None,
    visual_matches: list | None = None,
) -> dict:
    """Answer one buyer chat message. Returns {"reply": str, "products": list | None}."""
    image_context = await vision.analyze_outfit_image(image_bytes) if image_bytes else ""

    # Visual matches bypass the tool loop: products come from the KNN index.
    if visual_matches:
        reply = await vision.visual_match_intro(image_context, user_message, len(visual_matches))
        result = {"reply": reply, "products": visual_matches}
        history.append_exchange(user_id, user_message, json.dumps(result))
        return result

    memory = await load_user_memory(user_id)
    if memory:
        print(
            f"[memory] loaded for {user_id}: interests={memory.get('interests')}, "
            f"budget={memory.get('price_min')}–{memory.get('price_max')}"
        )

    messages = _build_messages(user_id, user_message, image_context, memory)
    trace: list = []
    final_content = await _run_tool_loop(messages, user_id, trace)

    # Deterministic saves — never rely on the model remembering to persist.
    await _persist_learnings(user_id, user_message, trace)

    history.append_exchange(user_id, user_message, final_content)
    return json.loads(final_content)
