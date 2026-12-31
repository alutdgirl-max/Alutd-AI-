"""
buyer/tool_definitions.py
-------------------------
OpenAI function schemas exposed to the buyer chat model.
Handler implementations live in dispatcher.py.
"""

BUYER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_available_options",
            "description": (
                "Return the styles, colours and budget bands that ACTUALLY exist in the "
                "marketplace for a clothing type. Call this BEFORE asking the shopper any "
                "style, colour or budget question, and offer ONLY the values it returns. "
                "Never invent options from your own fashion knowledge."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "clothing_type": {
                        "type": "string",
                        "description": "The item type, e.g. 'dress', 'jacket', 'bag', 'heels'.",
                    },
                    "category": {
                        "type": "string",
                        "description": "Optional occasion filter, e.g. 'party', 'wedding', 'casual'.",
                    },
                },
                "required": ["clothing_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_product_recommendations",
            "description": (
                "Search live marketplace listings. Always pass all known filters. "
                "The search automatically relaxes style/color filters if no exact "
                "match is found, but never drops the clothing type."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "The occasion/category, e.g., 'party', 'casual', 'formal', 'wedding', 'streetwear'.",
                    },
                    "style": {
                        "type": "string",
                        "description": "The style vibe, e.g., 'minimalist', 'bohemian', 'glam', 'classic', 'streetwear', 'tailored'.",
                    },
                    "color": {
                        "type": "string",
                        "description": "The preferred color, e.g., 'black', 'red', 'white', 'gold'.",
                    },
                    "max_price": {
                        "type": "number",
                        "description": "Maximum budget in USD. e.g., 50, 100, 200. Omit if no budget limit.",
                    },
                    "clothing_type": {
                        "type": "string",
                        "description": "The type of clothing, e.g., 'dress', 'jacket', 'skirt', 'bag', 'heels'.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_website_policies",
            "description": (
                "Get information about the website's policies, such as privacy "
                "policy, terms and conditions, or return policy."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "policy_type": {
                        "type": "string",
                        "description": "The type of policy requested. E.g., 'privacy', 'terms', 'returns'.",
                    },
                },
                "required": ["policy_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_user_activity",
            "description": (
                "Fetch the user's real behaviour from the platform — what listings "
                "they liked, viewed, and searched for. ALWAYS call this at the START "
                "of every recommendation request to check if personalized context "
                "exists before asking any questions."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_interaction",
            "description": "Save this recommendation session to the database. Call after recommending products.",
            "parameters": {
                "type": "object",
                "properties": {
                    "context": {
                        "type": "string",
                        "description": "The occasion or context of the session, e.g. 'party', 'casual'.",
                    },
                    "query": {
                        "type": "string",
                        "description": "The user's original query.",
                    },
                    "recommended_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "IDs of products that were recommended.",
                    },
                },
                "required": ["context", "query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_trending_fashion",
            "description": (
                "Get the latest trending fashion styles, colors, and outfit ideas. "
                "Call this when the user asks about trends, what's in fashion, "
                "what's popular, or what to wear this season."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Optional category to filter trends. E.g. 'party', 'casual', 'formal', 'streetwear'. Leave empty for general trends.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_user_memory",
            "description": (
                "Update the user's long-term memory profile after a recommendation session. "
                "Call this after every successful recommendation to save what you learned "
                "about the user. Only include fields where you have new information — omit "
                "fields you don't know."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "interests": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Product categories or occasions the user is interested in. E.g. ['party', 'bags', 'heels']",
                    },
                    "disliked": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Things the user explicitly said they don't want. E.g. ['activewear', 'sneakers']",
                    },
                    "favorite_colors": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Colors the user prefers. E.g. ['black', 'burgundy', 'nude']",
                    },
                    "favorite_brands": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Brands the user mentioned liking. E.g. ['Louis Vuitton', 'Chanel']",
                    },
                    "favorite_styles": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Specific styles user chose. E.g. ['bodycon', 'leather jacket', 'maxi dress']",
                    },
                    "occasions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Occasions the user shops for. E.g. ['night out', 'brunch', 'formal']",
                    },
                    "price_min": {
                        "type": "number",
                        "description": "Lower end of the user's typical budget in USD.",
                    },
                    "price_max": {
                        "type": "number",
                        "description": "Upper end of the user's typical budget in USD.",
                    },
                    "last_searched": {
                        "type": "string",
                        "description": "The product or item the user just searched for. E.g. 'leather jacket'",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "select_tryon_product",
            "description": (
                "Call this when the user picks a product to try on from the ones you just "
                "recommended (e.g. 'the second one', 'the red dress'). Pass the exact `id` of "
                "that product from your last recommendations. After calling it, ask the user "
                "to upload a photo of themselves — the app then runs the try-on automatically."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {
                        "type": "string",
                        "description": "The id of the chosen product from the recommendations you showed.",
                    },
                },
                "required": ["product_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_combo",
            "description": (
                "Build a complete 3-piece outfit combo (top + bottom + shoes) from the "
                "catalog, personalized to the user's saved preferences. Call this when "
                "the user asks to 'create a combo', 'build me an outfit', or 'put a look "
                "together'. Returns 3 real products forming one cohesive outfit."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]
