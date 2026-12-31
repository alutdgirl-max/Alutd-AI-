from pydantic import BaseModel, Field, ConfigDict
from typing import Union, List, Optional, Any


class ProductResponse(BaseModel):
    """A single clothing product returned in recommendations."""
    model_config = ConfigDict(json_schema_extra={
        "example": {
            "id": "6c4c3dab-56e8-44f8-9b4e-44903344d2ba",
            "listingId": "6c4c3dab-56e8-44f8-9b4e-44903344d2ba",
            "name": "Louis Vuitton Leather Jacket",
            "title": "Louis Vuitton Leather Jacket",
            "description": "Elevate your style with this stunning Louis Vuitton leather jacket...",
            "price": 580.0,
            "currency": "USD",
            "conditionNote": None,
            "isVisible": True,
            "brand": {"id": "496bb90b-f44d-41bb-b918-321ce2663006", "name": "Louis Vuitton"},
            "category": {"id": "e3c3209f-ff59-4eaa-8db6-148d8256cdad", "name": "Leather Jackets"},
            "condition": {"id": "d450356b-48bf-430a-bb8b-f7e4dbeaf99e", "name": "Perfect"},
            "image_url": "https://alutd-media-storage.s3.us-west-1.amazonaws.com/listings/6c4c3dab/image.png",
            "coverImage": "https://alutd-media-storage.s3.us-west-1.amazonaws.com/listings/6c4c3dab/image.png",
            "thumbnailUrl": "https://alutd-media-storage.s3.us-west-1.amazonaws.com/listings/6c4c3dab/thumb.png",
            "createdAt": "2026-06-13T12:05:27.096000",
            "updatedAt": "2026-06-13T12:05:27.536000"
        }
    })
    id: Optional[str] = Field(None, description="Unique product ID (UUID)")
    listingId: Optional[str] = Field(None, description="Listing UUID (same as id)")
    name: Optional[str] = Field(None, description="Product name")
    title: Optional[str] = Field(None, description="Listing title")
    description: Optional[str] = Field(None, description="Product description")
    price: Optional[float] = Field(None, description="Price in USD")
    currency: Optional[str] = Field(None, description="Currency code", example="USD")
    conditionNote: Optional[str] = Field(None, description="Seller's condition note")
    isVisible: Optional[bool] = Field(None, description="Whether listing is visible")
    brand: Optional[Any] = Field(None, description="Brand object with id and name")
    category: Optional[Any] = Field(None, description="Category object with id and name")
    condition: Optional[Any] = Field(None, description="Condition object with id and name")
    image_url: Optional[str] = Field(None, description="Cover image URL")
    coverImage: Optional[str] = Field(None, description="Cover image URL")
    thumbnailUrl: Optional[str] = Field(None, description="Thumbnail image URL")
    createdAt: Optional[str] = Field(None, description="Creation timestamp")
    updatedAt: Optional[str] = Field(None, description="Last update timestamp")
    # legacy mock fields (kept for backwards compat)
    color: Optional[str] = Field(None)
    type: Optional[str] = Field(None)
    style: Optional[str] = Field(None)
    season: Optional[str] = Field(None)
    stock: Optional[str] = Field(None)


class ChatRequest(BaseModel):
    """Request model for chat interactions."""
    message: str = Field(..., description="User message for fashion recommendations", example="I need a dress for a wedding")
    user_id: str = Field(..., description="Unique identifier for the user", example="user_123")


class ChatResponse(BaseModel):
    """Response model for chat interactions."""
    model_config = ConfigDict(json_schema_extra={
        "example": {
            "reply": "Since you loved the Midnight Sparkle Gown last time, here are similar party picks!",
            "products": [
                {
                    "id": 5,
                    "name": "Midnight Sparkle Gown",
                    "color": "black",
                    "type": "dress",
                    "category": "party",
                    "style": "glam",
                    "season": "all-season",
                    "price": 150.00,
                    "stock": "in stock",
                    "image_url": "https://images.unsplash.com/photo-1566160980482"
                }
            ]
        }
    })
    reply: str = Field(
        ...,
        description="AI message to display in chat. Can be a question (profiling), recommendation intro, or policy answer.",
        example="Since you loved the Midnight Sparkle Gown last time, here are similar party picks!"
    )
    conversation_id: Optional[str] = Field(
        None,
        description=(
            "UUID identifying this buyer chat. The server generates a new one when "
            "the frontend sends no conversation_id (first message of a fresh chat). "
            "Echo it back on every later /chat call so messages append to the same "
            "conversation. Use GET /chat/conversations to list past chats."
        ),
        example="3f4b2a9c-1234-4abc-9876-abcdef012345"
    )
    products: Optional[List[ProductResponse]] = Field(
        None,
        description="List of recommended products. null when bot is asking profiling questions or answering a policy query."
    )
    try_on_image: Optional[str] = Field(
        None,
        description="URL of the virtual try-on result image, when the turn ran a try-on."
    )

class BrandIdentificationResponse(BaseModel):
    """Response model for clothing brand identification."""
    brand: str = Field(..., description="Detected clothing brand or Unknown", example="Gucci")
    confidence: Optional[str] = Field(None, description="Estimated confidence level", example="high")
    reason: Optional[str] = Field(None, description="Short explanation of the brand decision", example="Recognized signature GG pattern and Gucci logo style")


# ----------- Seller Add-Item Chat Models -----------

class SellerChatRequest(BaseModel):
    """Request model for the seller add-item chatbot flow."""
    message: str = Field(
        ...,
        description="Seller's message to the chatbot.",
        example="I want to add my jacket"
    )
    token: str = Field(
        ...,
        description="Bearer token for authenticating the seller with the listings API.",
        example="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
    )
    image_analysis: Optional[Any] = Field(
        None,
        description=(
            "Optional. Pass the full JSON response from POST /seller/analyze-image here. "
            "When provided, the chatbot will use the AI-detected fields as a starting point, "
            "ask the seller to fill in missing fields (price, condition, address, size), "
            "show a full confirmation summary, and only save to the server after the seller confirms."
        ),
        example={
            "brandId": "1c99e145-...",
            "brandName": "Gucci",
            "leafCategoryId": "343619a8-...",
            "leafCategoryName": "Jackets",
            "description": "A classic Gucci leather jacket...",
            "attributes": [],
            "missing_fields": [
                {"field": "condition", "label": "Condition", "required": True},
                {"field": "price", "label": "Price", "required": True},
                {"field": "address", "label": "Address", "required": True}
            ]
        }
    )

# ----------- Image Analysis Models -----------

class AttributeMatch(BaseModel):
    """A single matched attribute from the product image."""
    attributeId: str = Field(..., description="UUID of the attribute", example="34ad66f0-9ad0-43af-a188-4897c1a77e57")
    categoryAttributeId: Optional[str] = Field(None, description="UUID of the category-attribute link")
    attributeName: str = Field(..., description="Name of the attribute", example="Jacket & Coat Size")
    attributeOptionId: Optional[str] = Field(None, description="UUID of the selected attribute value option")
    value: str = Field(..., description="Human-readable value", example="10")

class AutoDetectedField(BaseModel):
    """A field the AI successfully identified from the image."""
    field: str = Field(..., description="Field key, e.g. 'brand', 'category', 'description'")
    label: str = Field(..., description="Human-readable label, e.g. 'Brand'")
    value: Optional[str] = Field(None, description="The detected value, e.g. 'Gucci'")
    id: Optional[str] = Field(None, description="The matched UUID, if applicable")

class MissingField(BaseModel):
    """A field that could not be detected from the image and must be entered by the user."""
    field: str = Field(..., description="Field key, e.g. 'price', 'condition'")
    label: str = Field(..., description="Human-readable label shown to the user")
    reason: str = Field(..., description="Why AI could not determine this field")
    inputType: str = Field(..., description="UI hint: 'text', 'number', 'select', 'textarea'")
    options: Optional[List[str]] = Field(None, description="For select fields: the available options")
    required: bool = Field(..., description="Whether this field is required to submit the listing")

class ImageAnalysisResponse(BaseModel):
    """Response from the product image analyzer."""
    # AI-detected fields
    brandId: Optional[str] = Field(None, description="Matched brand UUID, or null if not found", example="1c99e145-3e7e-4ad6-b1f2-60ff9733808c")
    brandName: Optional[str] = Field(None, description="Matched brand name", example="Gucci")
    categoryId: str = Field(..., description="UUID of the matched parent category", example="37497686-b1f0-4b0c-9c0c-7e1d52dab9cb")
    categoryName: str = Field(..., description="Name of the matched parent category", example="Jacket & Coat")
    leafCategoryId: str = Field(..., description="UUID to pass to the save-category API", example="343619a8-347d-4cfa-8ee9-3e537527b56b")
    leafCategoryName: str = Field(..., description="Name of the leaf category / subcategory", example="Jackets")
    description: str = Field(..., description="AI-generated 2–3 sentence product description")
    attributes: List[AttributeMatch] = Field(default_factory=list, description="Attribute values AI matched from the image")
    confidence: str = Field(..., description="AI confidence: high, medium, or low", example="high")
    reasoning: str = Field(..., description="One-sentence explanation of how brand and category were identified")
    # What was filled vs what user must provide
    auto_detected: List[AutoDetectedField] = Field(
        default_factory=list,
        description="Fields the AI successfully identified from the image — shown to the user for review."
    )
    missing_fields: List[MissingField] = Field(
        default_factory=list,
        description="Fields AI could NOT determine — must be filled in manually by the seller."
    )
    requires_confirmation: bool = Field(
        True,
        description="Always true — the user must confirm (or edit) before data is saved."
    )
    confirmation_message: str = Field(
        "Please review the details above. Fill in the missing fields, then confirm to save your listing.",
        description="Instructions shown to the user before they confirm."
    )


# ----------- Seller Chat UI Component Models -----------

class UIItem(BaseModel):
    """
    A single item inside ui.items — same shape regardless of ui.type.
    Used for drafts, brands, categories, conditions, sizes, confirmation rows, etc.
    """
    id: str = Field(..., description="UUID or key to send back when this item is selected")
    label: str = Field(..., description="Primary display text")
    subtitle: Optional[str] = Field(None, description="Secondary text (e.g. 'Step 3 of 7', 'Worn once')")
    imageUrl: Optional[str] = Field(None, description="Logo or thumbnail URL (brands, categories)")
    value: Optional[str] = Field(None, description="Current value — used in confirmation rows")
    editable: Optional[bool] = Field(None, description="True on confirmation rows that can be edited")
    children: Optional[List[Any]] = Field(None, description="Subcategories list — only on category_selection items")


class UIInput(BaseModel):
    """
    Config for input-based UI types (text_input, image_upload).
    Tells the frontend what kind of input field to render.
    """
    fieldName: Optional[str] = Field(None, description="Which field this input captures: price | description | conditionNote | addressId")
    inputType: Optional[str] = Field(None, description="HTML input type hint: number | text | textarea")
    placeholder: Optional[str] = Field(None, description="Placeholder text shown inside the input")
    hint: Optional[str] = Field(None, description="Helper text shown below the input")
    minFiles: Optional[int] = Field(None, description="image_upload only — minimum number of files")
    maxFiles: Optional[int] = Field(None, description="image_upload only — maximum number of files")
    accept: Optional[str] = Field(None, description="image_upload only — accepted MIME types")
    attributeId: Optional[str] = Field(None, description="attribute_selection only — the attributeId being selected")
    attributeName: Optional[str] = Field(None, description="attribute_selection only — the attribute name")


class UIComponent(BaseModel):
    """
    Tells the frontend exactly which interactive component to render alongside the reply bubble.

    ui.type values and what the frontend should render:
      message            → plain chat bubble only, no interactive component
      draft_action_selection → buttons for "Continue with drafts" or "Add a new item"
      draft_selection    → scrollable list of draft cards with a 'Continue' button each
      image_upload       → drag-and-drop / file picker (uses ui.input for min/max/accept)
      category_selection → grid of category tiles; expand children on tap
      brand_selection    → grid of brand logo cards
      condition_selection→ 4 chip buttons (New with tags / Like New / Good / Fair)
      attribute_selection→ chip buttons for size or other attribute values
      text_input         → a number or text input field (uses ui.input for config)
      address_selection  → list of saved address cards
      confirmation       → summary card with per-row Edit button + bottom Confirm button

    Frontend logic:
      switch(ui.type) {
        case 'draft_selection'    → render cards from ui.items
        case 'image_upload'       → render upload area using ui.input config
        case 'category_selection' → render tile grid from ui.items, children inside each item
        case 'brand_selection'    → render logo grid from ui.items
        case 'condition_selection'→ render 4 chips from ui.items
        case 'attribute_selection'→ render size chips from ui.items
        case 'text_input'         → render input field using ui.input config
        case 'address_selection'  → render address list from ui.items
        case 'confirmation'       → render summary rows from ui.items, editable=true rows get Edit btn
        case 'message'            → show reply bubble only
      }

    When user taps an item → frontend sends:  message = item.id (or item.label)
    When user submits input → frontend sends:  message = typed value
    """
    type: str = Field(
        ...,
        description=(
            "Component type: message | draft_action_selection | draft_selection | image_upload | "
            "category_selection | brand_selection | condition_selection | "
            "attribute_selection | text_input | address_selection | confirmation"
        )
    )
    title: Optional[str] = Field(None, description="Header shown above the component")
    items: List[UIItem] = Field(default_factory=list, description="Selectable items — empty for text_input and image_upload")
    input: Optional[UIInput] = Field(None, description="Input config — only for text_input and image_upload types")


class SellerChatResponse(BaseModel):
    """Response model for the seller add-item chatbot flow."""
    reply: str = Field(
        ...,
        description="Conversational chat bubble text — always shown regardless of ui.type.",
        example="You have 3 draft listings. Which would you like to continue?"
    )
    conversation_id: Optional[str] = Field(
        None,
        description=(
            "UUID identifying this chat. The server generates a new one when the "
            "frontend sends no conversation_id (first message of a fresh chat). "
            "Every subsequent /seller/chat call must send this value back so the "
            "turn appends to the same conversation."
        ),
        example="3f4b2a9c-1234-4abc-9876-abcdef012345"
    )
    listing_id: Optional[str] = Field(
        None,
        description="The listing ID currently being worked on, if any.",
        example="550e8400-e29b-41d4-a716-446655440000"
    )
    current_step: Optional[int] = Field(
        None,
        description="Current stage: 0=welcome, 1=ask_images, 2=show_analysis, 3=save_category, 4-5=collect_fields, 6=confirm, 7=save, 8=submit",
        example=3
    )
    pending_confirmation: Optional[Any] = Field(
        None,
        description="Non-null only at the confirmation stage. Full summary of all fields before saving.",
        example={
            "brand": "Gucci", "category": "Jackets",
            "description": "Classic black jacket...",
            "condition": "Like New", "size": "10",
            "price": 3200, "address": "Home address"
        }
    )
    ui: Optional[UIComponent] = Field(
        None,
        description=(
            "UI component the frontend should render alongside the reply bubble. "
            "Null when ui.type is 'message' or when no interactive element is needed. "
            "Always check ui.type to decide what to render."
        ),
        example={
            "type": "brand_selection",
            "title": "Select a Brand",
            "items": [
                {"id": "1c99e145-...", "label": "Gucci", "subtitle": None,
                 "imageUrl": "https://images.alutd.com/brands/gucci.jpg",
                 "value": None, "editable": False, "children": None}
            ],
            "input": None
        }
    )


# ----------- Speech-to-Text Models -----------

class SpeechToTextResponse(BaseModel):
    """Response model for the speech-to-text endpoint."""
    success: bool = Field(True, description="Whether transcription succeeded")
    transcript: str = Field(..., description="Full transcribed text from the audio")
    language: Optional[str] = Field(None, description="Detected language code (e.g. 'en')")
    duration: Optional[float] = Field(None, description="Audio duration in seconds")
    filename: Optional[str] = Field(None, description="Original uploaded filename")


# ----------- Virtual Try-On Models -----------

class TryOnResponse(BaseModel):
    """Response model for the virtual try-on endpoint."""
    status: str = Field("success", description="Result status")
    image_url: Optional[str] = Field(None, description="Local URL of the generated try-on image")
    image_url_s3: Optional[str] = Field(None, description="S3 URL of the generated try-on image (if S3 is configured)")
    filename: str = Field(..., description="Generated filename for the try-on image")

