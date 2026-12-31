"""
seller/tool_definitions.py
--------------------------
OpenAI function-calling schemas that the AI model sees.
Each entry follows the {"type": "function", "function": {...}} format.

To add a new tool:
  1. Add its schema here.
  2. Add its handler in handlers.py.
  3. Wire it into dispatcher.py.
"""

SELLER_TOOLS = [
    # ------------------------------------------------------------------
    # Session control
    # ------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "start_new_item",
            "description": (
                "Reset the current session so the seller can list a brand-new item from scratch. "
                "Only call this when the seller EXPLICITLY uses the word 'new' or 'another' "
                "(e.g. 'add a new item', 'list a new jacket', 'sell another item'). "
                "Do NOT call this for generic phrases like 'I want to add an item' or 'I want to sell' "
                "— those should use check_draft_listings instead. "
                "After calling this, do NOT call check_draft_listings. "
                "Ask the seller to upload photos of their new item."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },

    # ------------------------------------------------------------------
    # Draft management
    # ------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "check_draft_listings",
            "description": (
                "Check whether the authenticated seller has any existing draft listings. "
                "Call this first when the user says they want to add or sell an item."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_draft",
            "description": "Create a brand-new draft listing. Do not pass listingId when creating a new draft.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "resume_draft",
            "description": "Resume an existing draft listing. Always pass the chosen listingId.",
            "parameters": {
                "type": "object",
                "properties": {
                    "listingId": {
                        "type": "string",
                        "description": "The existing draft listing ID to resume.",
                    }
                },
                "required": ["listingId"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_listing",
            "description": "Fetch the current snapshot of a listing to see its status and which step it is on.",
            "parameters": {
                "type": "object",
                "properties": {
                    "listingId": {"type": "string", "description": "The listing ID to fetch."}
                },
                "required": ["listingId"],
            },
        },
    },

    # ------------------------------------------------------------------
    # Catalog lookups
    # ------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "fetch_brands",
            "description": (
                "Fetch the platform brand catalog so the seller can choose the correct brand "
                "when AI detection is missing or incorrect."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_categories",
            "description": (
                "Fetch the full platform category tree (with subcategories) so the seller can pick "
                "the correct category when AI detection is missing or the seller wants to change it. "
                "Always show parent categories first, then let the seller drill into subcategories. "
                "The ID you ultimately pass to save_category MUST be the leaf subcategory ID (isLeaf=true)."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_conditions",
            "description": (
                "Fetch all available item conditions from the platform (GET /api/v1/conditions). "
                "Call this before asking the seller about condition so you can show real condition IDs. "
                "Returns a list with id, name, and score (1=worst, 6=best). "
                "The seller picks one — use its id as conditionId when calling save_details."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },

    {
        "type": "function",
        "function": {
            "name": "fetch_category_attributes",
            "description": (
                "Fetch the attributes (e.g. size, color) for a specific leaf category. "
                "Call this right after save_category succeeds, passing the leaf category ID. "
                "Returns a list of attributes — each with a name and selectable values. "
                "Use the returned values to show the seller a size/attribute picker. "
                "Pass the chosen value's id as attributeOptionId when calling save_details."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "categoryId": {
                        "type": "string",
                        "description": "The leaf category UUID to fetch attributes for.",
                    }
                },
                "required": ["categoryId"],
            },
        },
    },

    # ------------------------------------------------------------------
    # Listing field saves (Steps 1–7)
    # ------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "save_category",
            "description": (
                "Save the selected leaf category for the listing (Step 1). "
                "Use leafCategoryId when available."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "listingId": {"type": "string", "description": "The listing ID."},
                    "categoryId": {
                        "type": "string",
                        "description": "The final category ID. Should be the leaf category ID.",
                    },
                    "leafCategoryId": {
                        "type": "string",
                        "description": "Optional leaf category ID from image analysis. Takes priority over categoryId.",
                    },
                },
                "required": ["listingId"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_brand",
            "description": "Save the selected brand for the listing (Step 2).",
            "parameters": {
                "type": "object",
                "properties": {
                    "listingId": {"type": "string", "description": "The listing ID."},
                    "brandId": {"type": "string", "description": "The brand UUID selected by the seller."},
                },
                "required": ["listingId", "brandId"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_details",
            "description": (
                "Save the condition and category-specific attributes for the listing (Step 3). "
                "conditionNote is optional. attributes is an array of attribute values."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "listingId": {"type": "string", "description": "The listing ID."},
                    "conditionId": {"type": "string", "description": "UUID of the selected condition."},
                    "conditionNote": {"type": "string", "description": "Optional free-text condition note."},
                    "attributes": {
                        "type": "array",
                        "description": "List of attribute values for the category.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "attributeId": {"type": "string"},
                                "attributeOptionId": {"type": "string"},
                                "valueText": {"type": "string"},
                                "valueNumber": {"type": "number"},
                                "valueBoolean": {"type": "boolean"},
                            },
                        },
                    },
                },
                "required": ["listingId", "conditionId"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_package_details",
            "description": (
                "Save the package weight and dimensions for the listing. Call this "
                "AFTER the address step, once the seller has given the weight and the "
                "box dimensions (length, width, height). PATCHes the same /details "
                "endpoint. Units: weight LB or KG; dimensions IN or CM."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "listingId": {"type": "string", "description": "The listing ID."},
                    "packageWeight": {"type": "number", "description": "Package weight, e.g. 2.5"},
                    "packageWeightUnit": {"type": "string", "enum": ["LB", "KG"], "description": "Weight unit."},
                    "packageLength": {"type": "number", "description": "Package length."},
                    "packageWidth": {"type": "number", "description": "Package width."},
                    "packageHeight": {"type": "number", "description": "Package height."},
                    "packageDimensionUnit": {"type": "string", "enum": ["IN", "CM"], "description": "Dimension unit."},
                },
                "required": [
                    "listingId", "packageWeight", "packageWeightUnit",
                    "packageLength", "packageWidth", "packageHeight", "packageDimensionUnit",
                ],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_description",
            "description": "Save the free-text description for the listing (Step 4).",
            "parameters": {
                "type": "object",
                "properties": {
                    "listingId": {"type": "string", "description": "The listing ID."},
                    "description": {"type": "string", "description": "The seller's item description."},
                },
                "required": ["listingId", "description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_price",
            "description": "Save the seller's price for the listing (Step 5).",
            "parameters": {
                "type": "object",
                "properties": {
                    "listingId": {"type": "string", "description": "The listing ID."},
                    "price": {
                        "type": "number",
                        "description": "Price in the platform's base currency (e.g. 3200 for ₹3200).",
                    },
                },
                "required": ["listingId", "price"],
            },
        },
    },

    # ------------------------------------------------------------------
    # Address management
    # ------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "fetch_user_addresses",
            "description": (
                "Fetch all saved addresses for the authenticated seller. "
                "Call this at the start of the address step to check if the seller "
                "already has saved addresses before asking them to enter one manually."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_address",
            "description": "Link one of the seller's saved addresses to the listing (Step 6).",
            "parameters": {
                "type": "object",
                "properties": {
                    "listingId": {"type": "string", "description": "The listing ID."},
                    "userAddressId": {"type": "string", "description": "UUID of the saved address to use."},
                },
                "required": ["listingId", "userAddressId"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_user_address",
            "description": (
                "Create a new address for the seller and return the new address id. "
                "Call this when the seller wants to add a new address during the listing flow. "
                "After creation, use the returned address id to call save_address."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "fullName": {"type": "string", "description": "Full name of the contact person."},
                    "phoneNumber": {"type": "string", "description": "Phone number with country code (e.g. +15551234567)."},
                    "country": {"type": "string", "description": "Country name."},
                    "state": {"type": "string", "description": "State or province name."},
                    "city": {"type": "string", "description": "City name."},
                    "postalCode": {"type": "string", "description": "Postal / ZIP code."},
                    "addressLine1": {"type": "string", "description": "Street address line 1."},
                    "addressLine2": {"type": "string", "description": "Apartment, suite, unit, etc. (optional)."},
                    "isDefault": {"type": "boolean", "description": "Whether this should be the default address."},
                },
                "required": ["fullName", "phoneNumber", "country", "state", "city", "postalCode", "addressLine1"],
            },
        },
    },

    # ------------------------------------------------------------------
    # Images & submission
    # ------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "upload_images",
            "description": "Upload one or more images for the listing. The first image becomes the cover image.",
            "parameters": {
                "type": "object",
                "properties": {
                    "listingId": {"type": "string", "description": "The listing ID."}
                },
                "required": ["listingId"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_listing",
            "description": (
                "Submit the completed draft listing for review. "
                "Only call this after all required steps are done "
                "AND the seller has explicitly confirmed they want to submit."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "listingId": {"type": "string", "description": "The listing ID to submit."}
                },
                "required": ["listingId"],
            },
        },
    },
]
