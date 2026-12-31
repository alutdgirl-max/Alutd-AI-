"""
Generates ALUTD_Chatbot_Documentation.pdf  —  improved alignment
Run: source .venv/bin/activate && python generate_docs_pdf.py
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak, KeepTogether
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from datetime import date

OUTPUT = "ALUTD_Chatbot_Documentation.pdf"

# ── Page geometry ─────────────────────────────────────────────────────────────
L_MARGIN = R_MARGIN = 2.2 * cm
T_MARGIN = B_MARGIN = 2.0 * cm
PW = A4[0] - L_MARGIN - R_MARGIN          # usable width  ≈ 16.6 cm

# ── Palette ───────────────────────────────────────────────────────────────────
GREEN   = colors.HexColor("#1d9e75")
GREEN_D = colors.HexColor("#0f6e56")
BLUE    = colors.HexColor("#378add")
DARK    = colors.HexColor("#1a1a1a")
MUTED   = colors.HexColor("#5a5a5a")
LIGHTER = colors.HexColor("#f7f7f7")
LIGHT   = colors.HexColor("#efefef")
BORDER  = colors.HexColor("#d8d8d8")
ACCENT  = colors.HexColor("#e8f7f2")   # very light green for alt rows
WHITE   = colors.white

# ── Text styles ───────────────────────────────────────────────────────────────
def PS(name, **kw):
    return ParagraphStyle(name, **kw)

# inline styles used ad-hoc inside cells
_base = dict(fontName="Helvetica", fontSize=9, textColor=DARK, leading=14)

H1    = PS("H1",   fontName="Helvetica-Bold", fontSize=17, textColor=GREEN,
           spaceBefore=18, spaceAfter=6, leading=21)
H2    = PS("H2",   fontName="Helvetica-Bold", fontSize=12, textColor=DARK,
           spaceBefore=16, spaceAfter=5, leading=15)
H3    = PS("H3",   fontName="Helvetica-Bold", fontSize=10, textColor=MUTED,
           spaceBefore=10, spaceAfter=3, leading=13)
BODY  = PS("BODY", fontName="Helvetica",      fontSize=10, textColor=DARK,
           leading=15, spaceAfter=3)
BMUT  = PS("BMUT", fontName="Helvetica",      fontSize=9,  textColor=MUTED,
           leading=14, spaceAfter=2)
LBL   = PS("LBL",  fontName="Helvetica-Bold", fontSize=8,  textColor=GREEN,
           spaceBefore=4, spaceAfter=0, leading=11, letterSpacing=0.5)

# Cell-level paragraph styles (no spaceBefore/After — table pads instead)
def _p(txt, bold=False, mono=False, sz=9, color=DARK, align=TA_LEFT):
    fn = "Courier" if mono else ("Helvetica-Bold" if bold else "Helvetica")
    return Paragraph(txt, PS(f"_c{id(txt)}", fontName=fn, fontSize=sz,
                              textColor=color, leading=sz+4, alignment=align))

def _h(txt):   return _p(txt, bold=True, color=WHITE, sz=9)
def _k(txt):   return _p(txt, bold=True, color=DARK,  sz=9)
def _v(txt):   return _p(txt, color=MUTED, sz=9)
def _m(txt):   return _p(txt, mono=True, color=DARK, sz=8)
def _bb(txt):  return f"<b>{txt}</b>"

# ── Shared table style factory ─────────────────────────────────────────────────
TP = 7   # top/bottom cell padding
LP = 10  # left/right cell padding

def _ts(extras=None):
    base = [
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",    (0, 0), (-1, -1), TP),
        ("BOTTOMPADDING", (0, 0), (-1, -1), TP),
        ("LEFTPADDING",   (0, 0), (-1, -1), LP),
        ("RIGHTPADDING",  (0, 0), (-1, -1), LP),
        ("ROWBACKGROUNDS",(0, 0), (-1, -1), [WHITE, LIGHTER]),
        ("LINEBELOW",     (0, 0), (-1, -1), 0.4, BORDER),
        ("BOX",           (0, 0), (-1, -1), 0.5, BORDER),
    ]
    if extras:
        base.extend(extras)
    return TableStyle(base)

def _header_extras(n_header_rows=1):
    return [
        ("BACKGROUND", (0, 0), (-1, n_header_rows - 1), DARK),
        ("TEXTCOLOR",  (0, 0), (-1, n_header_rows - 1), WHITE),
        ("ROWBACKGROUNDS", (0, n_header_rows), (-1, -1), [WHITE, LIGHTER]),
    ]

# ── Reusable flowables ────────────────────────────────────────────────────────
def HR():
    return HRFlowable(width="100%", thickness=0.5, color=BORDER,
                      spaceAfter=8, spaceBefore=2)

def SP(h=0.25): return Spacer(1, h * cm)

# ── Cover canvas ──────────────────────────────────────────────────────────────
def draw_cover(canvas, doc):
    w, h = A4
    c = canvas
    c.saveState()

    # full dark background
    c.setFillColor(colors.HexColor("#0c1a12"))
    c.rect(0, 0, w, h, fill=1, stroke=0)

    # green accent strip — top
    c.setFillColor(GREEN)
    c.rect(0, h - 0.7*cm, w, 0.7*cm, fill=1, stroke=0)

    # green accent strip — bottom
    c.rect(0, 0, w, 0.55*cm, fill=1, stroke=0)

    # vertical left bar
    c.setFillColor(GREEN_D)
    c.rect(0, 0, 0.6*cm, h, fill=1, stroke=0)

    # logo text
    c.setFont("Helvetica-Bold", 11)
    c.setFillColor(GREEN)
    c.drawString(1.4*cm, h - 1.9*cm, "ALUTD AI PLATFORM")

    # main title
    c.setFont("Helvetica-Bold", 36)
    c.setFillColor(WHITE)
    c.drawCentredString(w/2 + 0.3*cm, h/2 + 2.8*cm, "Chatbot")
    c.drawCentredString(w/2 + 0.3*cm, h/2 + 1.6*cm, "Documentation")

    # subtitle
    c.setFont("Helvetica", 13)
    c.setFillColor(colors.HexColor("#8abfa8"))
    c.drawCentredString(w/2 + 0.3*cm, h/2 + 0.7*cm,
                        "Architecture  ·  APIs  ·  Feature Reference")

    # divider line
    c.setStrokeColor(GREEN_D)
    c.setLineWidth(0.8)
    c.line(2.2*cm, h/2 + 0.2*cm, w - 1.8*cm, h/2 + 0.2*cm)

    # date + version
    c.setFont("Helvetica", 10)
    c.setFillColor(colors.HexColor("#5a8a72"))
    c.drawCentredString(w/2 + 0.3*cm, h/2 - 0.4*cm,
                        f"Generated {date.today().strftime('%B %d, %Y')}   ·   Version 2.1")

    # sections preview
    c.setFont("Helvetica", 9)
    c.setFillColor(colors.HexColor("#4a7a62"))
    sections = [
        "Section 1  —  Simple Overview (client-friendly)",
        "Section 2  —  Technical Architecture (developer reference)",
    ]
    for i, s in enumerate(sections):
        c.drawCentredString(w/2 + 0.3*cm, h/2 - 1.3*cm - i*0.5*cm, s)

    # footer
    c.setFont("Helvetica", 8)
    c.setFillColor(colors.HexColor("#3a6a52"))
    c.drawCentredString(w/2 + 0.3*cm, 0.9*cm, "Confidential  |  ALUTD Team")

    c.restoreState()


# ── Normal page canvas ────────────────────────────────────────────────────────
def draw_page(canvas, doc):
    w, h = A4
    c = canvas
    c.saveState()

    # top green bar
    c.setFillColor(GREEN)
    c.rect(0, h - 0.45*cm, w, 0.45*cm, fill=1, stroke=0)

    # header text
    c.setFont("Helvetica", 7.5)
    c.setFillColor(MUTED)
    c.drawString(L_MARGIN, h - 0.3*cm - 7,
                 "ALUTD Chatbot Documentation")
    c.drawRightString(w - R_MARGIN, h - 0.3*cm - 7,
                      f"Page {doc.page}")

    # footer line + text
    c.setStrokeColor(BORDER)
    c.setLineWidth(0.4)
    c.line(L_MARGIN, B_MARGIN - 0.3*cm, w - R_MARGIN, B_MARGIN - 0.3*cm)
    c.setFont("Helvetica", 7.5)
    c.setFillColor(colors.HexColor("#aaaaaa"))
    c.drawString(L_MARGIN, B_MARGIN - 0.55*cm,
                 f"ALUTD AI Platform  |  {date.today().strftime('%B %Y')}")
    c.drawRightString(w - R_MARGIN, B_MARGIN - 0.55*cm, "Confidential")

    c.restoreState()


# ── Section heading helper ────────────────────────────────────────────────────
def section_heading(story, num, title):
    story.append(SP(0.2))
    story.append(Paragraph(f"SECTION {num}", LBL))
    story.append(Paragraph(title, H1))
    story.append(HR())


# ═══════════════════════════════════════════════════════════════════════════════
# BUILD STORY
# ═══════════════════════════════════════════════════════════════════════════════
story = []

# ─── SECTION 1 — CLIENT OVERVIEW ─────────────────────────────────────────────
section_heading(story, 1, "Simple Overview")
story.append(Paragraph(
    "This section explains the platform in plain language — no technical background needed.",
    BMUT))
story.append(SP())

# ── Feature summary table ──────────────────────────────────────────────────────
story.append(Paragraph("What does this platform do?", H2))
story.append(Paragraph(
    "The ALUTD AI Platform is a set of smart chat assistants built into your fashion "
    "marketplace app. There are two chatbots — one for buyers and one for sellers — "
    "plus extra AI tools like background removal, voice input, and video generation.", BODY))
story.append(SP(0.3))

C1, C2 = 4.2*cm, PW - 4.2*cm
feat_rows = [
    [_h("Feature"), _h("What it does for your business")],
    [_k("Buyer chatbot"),      _v("Helps customers find clothes by chatting about style, budget, and taste. Returns personalised product recommendations automatically.")],
    [_k("Seller chatbot"),     _v("Guides sellers through listing an item — photo, brand, category, condition, price, address — entirely through conversation. No forms.")],
    [_k("Image AI"),           _v("Reads a product photo and automatically identifies the brand and category so sellers don't have to type anything.")],
    [_k("Chat history"),       _v("Every conversation is saved to the cloud. Buyers and sellers can close the app and continue exactly where they left off.")],
    [_k("Background removal"), _v("Removes the background from product photos automatically — gives listings a clean, professional look.")],
    [_k("Voice input"),        _v("Sellers can record a voice note instead of typing. Whisper AI converts it to text and sends it to the chatbot.")],
    [_k("Video generation"),   _v("Upload product images — Veo 3 AI creates a short marketing video automatically and saves it to cloud storage.")],
    [_k("Virtual try-on"),     _v("Shows buyers how a clothing item looks on a person, generated from the product photo — no studio needed.")],
]
ft = Table(feat_rows, colWidths=[C1, C2])
ft.setStyle(_ts(_header_extras()))
story.append(ft)
story.append(SP())

# ── Buyer flow ─────────────────────────────────────────────────────────────────
story.append(KeepTogether([
    Paragraph("How a buyer uses the chatbot", H2),
]))

NC, TC, DC = 0.9*cm, 3.8*cm, PW - 0.9*cm - 3.8*cm
def step_row(num, title, desc, accent=BLUE):
    return [
        _p(str(num), bold=True, color=WHITE, align=TA_CENTER),
        _p(_bb(title), bold=False, color=DARK, sz=9),
        _v(desc),
    ]

buyer_steps = [
    (1, "Opens the chat",            "Buyer types something like 'I need a dress for a wedding'. The app sends the message to the server."),
    (2, "First-time profile",        "If this is their first visit, the bot asks 3 quick questions — style vibe, favourite colours, and budget. Saved permanently, never asked again."),
    (3, "AI picks the best matches", "GPT-4o uses the saved profile to recommend products. If the buyer uploads a photo, visual search also finds similar items automatically."),
    (4, "Reply with product cards",  "The app receives a reply plus a list of products — name, price, image — ready to display as cards."),
    (5, "History saved",             "Every message is stored in the cloud. The buyer can return at any time and the full conversation is still there."),
]
b_rows = [[_h("#"), _h("Step"), _h("What happens")]] + [step_row(*r) for r in buyer_steps]
bt = Table(b_rows, colWidths=[NC, TC, DC])
bt.setStyle(_ts(_header_extras() + [
    ("BACKGROUND", (0, 1), (0, -1), BLUE),
    ("ALIGN",      (0, 0), (0, -1), "CENTER"),
]))
story.append(bt)
story.append(SP())

# ── Seller flow ────────────────────────────────────────────────────────────────
story.append(KeepTogether([
    Paragraph("How a seller lists an item", H2),
]))

seller_steps = [
    (1, "Opens the chat",          "Seller says 'I want to sell something'. The bot checks for unfinished listings and asks whether to continue one or start fresh."),
    (2, "Uploads 1–2 photos",      "Images are analysed by GPT-4o Vision — brand, category, and a product description are detected automatically in seconds."),
    (3, "Reviews AI detection",    "A preview card appears: 'Gucci — Jackets — Classic leather jacket…'. Seller taps to correct any field, or says 'looks good' to continue."),
    (4, "Condition, size & price", "Bot asks one question at a time. Condition = single tap. Price = bot suggests 3 smart options based on brand and condition, or seller types their own."),
    (5, "Address selected",        "Saved addresses appear as a tap-to-select list. Adding a new address: bot collects each field one at a time with validation — no garbage accepted."),
    (6, "Confirms and submits",    "A summary of all fields appears. Seller says 'submit' — listing sent to the platform for review. Or saved as a draft to finish later."),
]
s_rows = [[_h("#"), _h("Step"), _h("What happens")]] + [step_row(*r) for r in seller_steps]
st = Table(s_rows, colWidths=[NC, TC, DC])
st.setStyle(_ts(_header_extras() + [
    ("BACKGROUND", (0, 1), (0, -1), GREEN),
    ("ALIGN",      (0, 0), (0, -1), "CENTER"),
]))
story.append(st)
story.append(SP(0.3))
story.append(Paragraph(
    "The seller never fills a form. Everything happens through conversation or a single tap. "
    "AI handles brand and category detection automatically from the uploaded photo.", BMUT))

story.append(PageBreak())

# ─── SECTION 2 — TECHNICAL ARCHITECTURE ──────────────────────────────────────
section_heading(story, 2, "Technical Architecture")
story.append(Paragraph(
    "This section is intended for developers and technical stakeholders.", BMUT))
story.append(SP())

# ── Tech stack ────────────────────────────────────────────────────────────────
story.append(Paragraph("Tech stack", H2))
KC, VC = 4.8*cm, PW - 4.8*cm
stack_rows = [
    [_h("Component"), _h("Technology")],
    [_k("Server"),             _v("FastAPI (Python 3.10), fully async with asyncio")],
    [_k("AI — Seller agent"),  _v("GPT-4o with tool-calling loop — max 10 rounds per turn")],
    [_k("AI — Vision"),        _v("GPT-4o Vision + Structured Outputs with ID enums (hallucination prevention)")],
    [_k("AI — Buyer chat"),    _v("GPT-4o with user profile context and visual similarity matches")],
    [_k("AI — Speech"),        _v("OpenAI Whisper base model, loaded once on first request and cached")],
    [_k("Background removal"), _v("rembg birefnet-general — CPU-only (~54 s/image); CUDA-ready for production")],
    [_k("Video generation"),   _v("Google Veo 3 Fast — output uploaded automatically to AWS S3")],
    [_k("Recommendation"),     _v("ResNet50 + KNN nearest-neighbour search over pre-built embeddings.pkl index")],
    [_k("Database"),           _v("AWS RDS PostgreSQL via asyncpg connection pool (min 1 / max 5 connections)")],
    [_k("Authentication"),     _v("Bearer token — used as in-memory session key and forwarded to all platform API calls")],
]
st2 = Table(stack_rows, colWidths=[KC, VC])
st2.setStyle(_ts(_header_extras()))
story.append(st2)
story.append(SP())

# ── File structure ────────────────────────────────────────────────────────────
story.append(Paragraph("File structure", H2))
FC, FD = 6.8*cm, PW - 6.8*cm
files = [
    ("main.py",                                              "FastAPI app — all routes, CORS middleware, startup/shutdown lifespan"),
    ("models.py",                                            "Pydantic request/response models"),
    ("database.py",                                          "asyncpg pool creation and auto table creation on startup"),
    ("index_updater.py",                                     "Offline script — builds embeddings.pkl for /recommend"),
    ("chatbot/openai_functions/image_analyzer.py",           "GPT-4o Vision — brand + category detection with structured outputs"),
    ("chatbot/openai_functions/buyer/agent.py",              "Buyer chatbot — orchestration: memory, tool loop, reply"),
    ("chatbot/openai_functions/buyer/recommendations.py",    "Live product search against the Listing table"),
    ("chatbot/openai_functions/buyer/memory.py",             "Long-term user memory (chatbot_user_memory)"),
    ("chatbot/openai_functions/buyer_history_db.py",         "Buyer conversation persistence (asyncpg helpers)"),
    ("chatbot/openai_functions/seller/main.py",              "call_seller_openai() — main seller chatbot entry point"),
    ("chatbot/openai_functions/seller/agent.py",             "run_agentic_loop() — GPT-4o tool-calling loop"),
    ("chatbot/openai_functions/seller/prompts.py",           "build_system_prompt() — injects session state into system prompt"),
    ("chatbot/openai_functions/seller/ui.py",                "detect_ui() — maps tool calls to UI widget JSON"),
    ("chatbot/openai_functions/seller/handlers.py",          "16 tool handlers — httpx calls to platform API"),
    ("chatbot/openai_functions/seller/dispatcher.py",        "Routes tool name to the correct handler function"),
    ("chatbot/openai_functions/seller/tool_definitions.py",  "SELLER_TOOLS — OpenAI function-calling schemas"),
    ("chatbot/openai_functions/seller/history_db.py",        "Seller conversation persistence (asyncpg helpers)"),
    ("chatbot/openai_functions/seller/session.py",           "In-memory session dict keyed by Bearer token"),
]
file_rows = [[_h("File"), _h("Purpose")]]
for f, d in files:
    file_rows.append([_m(f), _v(d)])
ff = Table(file_rows, colWidths=[FC, FD])
ff.setStyle(_ts(_header_extras()))
story.append(ff)

story.append(PageBreak())

# ── Database ──────────────────────────────────────────────────────────────────
story.append(Paragraph("Database tables  (6 total)", H2))
story.append(Paragraph(
    "All UUIDs are generated in Python (uuid.uuid4()) — no pgcrypto extension required "
    "because the AWS RDS user lacks CREATE EXTENSION privilege.", BMUT))
story.append(SP(0.3))

T1, T2, T3 = 5.2*cm, 3.4*cm, PW - 5.2*cm - 3.4*cm
db_rows = [
    [_h("Table name"), _h("Purpose"), _h("Key columns")],
    [_m("chatbot_ai_user_preferences"),     _v("Buyer style profile"),   _v("user_id (PK), style_preferences[], preferred_colors[], budget_min/max")],
    [_m("chatbot_ai_interaction_history"),  _v("Buyer query log"),        _v("user_id (FK), context, query, recommended_product_ids[]")],
    [_m("chatbot_buyer_conversations"),     _v("Buyer chat sessions"),    _v("id (UUID PK), user_id, title, created_at, updated_at")],
    [_m("chatbot_buyer_messages"),          _v("Buyer message store"),    _v("id (BIGSERIAL PK), conversation_id (FK CASCADE), role, content, products_json (JSONB)")],
    [_m("chatbot_seller_conversations"),    _v("Seller chat sessions"),   _v("id (UUID PK), user_id, title, listing_id, created_at, updated_at")],
    [_m("chatbot_seller_messages"),         _v("Seller message store"),   _v("id (BIGSERIAL PK), conversation_id (FK CASCADE), role, content, ui_json (JSONB), tool_calls_json (JSONB)")],
]
dbt = Table(db_rows, colWidths=[T1, T2, T3])
dbt.setStyle(_ts(_header_extras()))
story.append(dbt)
story.append(SP())

# ── API endpoints ─────────────────────────────────────────────────────────────
story.append(Paragraph("API endpoints", H2))
A1, A2, A3 = 5.0*cm, 8.6*cm, PW - 5.0*cm - 8.6*cm
api_rows = [
    [_h("Method  +  Path"), _h("Purpose"), _h("Auth")],
    [_m("POST /chat"),                        _v("Buyer chatbot — send message, get recommendations"),          _v("user_id (form)")],
    [_m("GET /chat/conversations"),            _v("List all of a buyer's past conversations"),                  _v("user_id (query)")],
    [_m("GET /chat/conversations/{id}"),       _v("Full transcript of one buyer chat"),                         _v("user_id (query)")],
    [_m("DELETE /chat/conversations/{id}"),    _v("Delete buyer chat and all its messages"),                    _v("user_id (query)")],
    [_m("POST /seller/chat"),                  _v("Seller chatbot — full listing flow with image analysis"),    _v("Bearer (header)")],
    [_m("GET /seller/conversations"),          _v("List all of a seller's past conversations"),                 _v("user_id (query)")],
    [_m("GET /seller/conversations/{id}"),     _v("Full transcript of one seller chat"),                        _v("user_id (query)")],
    [_m("DELETE /seller/conversations/{id}"),  _v("Delete seller chat and all its messages"),                   _v("user_id (query)")],
    [_m("POST /recommend"),                    _v("Visual similarity search — upload photo, get similar items"),_v("None")],
    [_m("POST /remove-bg"),                    _v("Remove image background (birefnet-general model)"),          _v("None")],
    [_m("POST /transcribe"),                   _v("Speech-to-text transcription via Whisper"),                  _v("None")],
    [_m("POST /generate-video"),               _v("Generate marketing video from product images (Veo 3)"),      _v("None")],
    [_m("POST /tryon"),                        _v("Virtual try-on — generate try-on composite image"),          _v("None")],
]
at = Table(api_rows, colWidths=[A1, A2, A3])
at.setStyle(_ts(_header_extras()))
story.append(at)

story.append(PageBreak())

# ── Agentic loop ──────────────────────────────────────────────────────────────
story.append(Paragraph("Seller chatbot — how one turn works", H2))
agent_steps = [
    (1, "Request arrives",           "Frontend sends: message + Bearer token + optional images + optional ui_selection JSON string."),
    (2, "Image analysis (if photos)","GPT-4o Vision reads the photo and returns brand, category, itemType. Backend then saves in guaranteed order: create_draft → upload_images → save_category → save_brand → save_description."),
    (3, "Conversation ID resolved",  "Server creates or validates the conversation UUID. The incoming user message is persisted to PostgreSQL immediately."),
    (4, "Widget tap? — bypass AI",   "If ui_selection is present (seller tapped a chip or button), the correct ID is sent directly to the platform API. No AI involved — instant and exact."),
    (5, "Text turn — agentic loop",  "build_system_prompt() injects the current session state. GPT-4o runs with 16 available tools, calling them in a loop (max 10 rounds) until a plain-text reply is produced."),
    (6, "UI widget selected",        "detect_ui() examines which tools were called this turn and returns the correct widget JSON (condition chips, address list, price input, etc.)."),
    (7, "Response returned",         "reply + ui + listing_id + current_step + conversation_id sent to the frontend. The reply and widget are persisted to the database."),
]
a_rows = [[_h("#"), _h("Stage"), _h("What happens")]] + [step_row(*r) for r in agent_steps]
at2 = Table(a_rows, colWidths=[NC, TC, DC])
at2.setStyle(_ts(_header_extras() + [
    ("BACKGROUND", (0, 1), (0, -1), GREEN),
    ("ALIGN",      (0, 0), (0, -1), "CENTER"),
]))
story.append(at2)
story.append(SP())

# ── 16 tools ─────────────────────────────────────────────────────────────────
story.append(KeepTogether([
    Paragraph("The 16 seller tools (AI can call these)", H2),
]))
G1, G2 = 3.6*cm, PW - 3.6*cm
tool_rows = [
    [_h("Group"), _h("Tool names")],
    [_k("Session"),        _m("start_new_item")],
    [_k("Drafts"),         _m("check_draft_listings  |  create_draft  |  resume_draft  |  get_listing")],
    [_k("Catalog"),        _m("fetch_brands  |  fetch_categories  |  fetch_conditions")],
    [_k("Field saves"),    _m("save_category  |  save_brand  |  save_details  |  save_description  |  save_price")],
    [_k("Address"),        _m("fetch_user_addresses  |  save_address  |  create_user_address")],
    [_k("Images & submit"),_m("upload_images  |  submit_listing")],
]
tt = Table(tool_rows, colWidths=[G1, G2])
tt.setStyle(_ts(_header_extras()))
story.append(tt)
story.append(SP())

# ── UI widgets ────────────────────────────────────────────────────────────────
story.append(KeepTogether([
    Paragraph("UI widget types", H2),
    Paragraph("Every response includes a ui object. The frontend renders a different component based on ui.type.", BMUT),
    SP(0.2),
]))
W1, W2, W3 = 4.4*cm, 5.4*cm, PW - 4.4*cm - 5.4*cm
widget_rows = [
    [_h("ui.type"), _h("Frontend renders"), _h("Seller responds via")],
    [_m("image_upload"),          _v("File picker (1–2 files)"),              _v("Multipart images field")],
    [_m("draft_selection"),       _v("Scrollable draft cards"),               _v("ui_selection {draftId}")],
    [_m("confirmation_preview"),  _v("AI-detected fields + Edit buttons"),    _v("Plain message or ui_selection")],
    [_m("brand_selection"),       _v("Brand logo grid"),                      _v("ui_selection {brandId}")],
    [_m("category_selection"),    _v("Category tile grid"),                   _v("ui_selection {categoryId}")],
    [_m("condition_selection"),   _v("Condition chips — live from API"),      _v("ui_selection {conditionId}")],
    [_m("suggestion_input"),      _v("Price suggestion chips"),               _v('ui_selection {suggestionId: "price_3500"}')],
    [_m("text_input"),            _v("Single text / number input field"),     _v("Plain message")],
    [_m("address_selection"),     _v("Saved address list"),                   _v("ui_selection {addressId}")],
    [_m("post_submit"),           _v("Add new / view drafts buttons"),        _v("ui_selection")],
    [_m("message"),               _v("Chat bubble only — no widget"),         _v("—")],
]
wt = Table(widget_rows, colWidths=[W1, W2, W3])
wt.setStyle(_ts(_header_extras()))
story.append(wt)

story.append(PageBreak())

# ── Hallucination prevention ──────────────────────────────────────────────────
story.append(Paragraph("Hallucination prevention", H2))
story.append(Paragraph(
    "Two layers stop the AI from returning brand or category IDs that don't exist in your catalog:", BODY))
story.append(SP(0.2))

story.append(Paragraph("(a)  Structured outputs with ID enums", H3))
story.append(Paragraph(
    "Before every image-analysis call the server fetches all real brand UUIDs and all real "
    "category UUIDs from the platform API. These are passed to GPT-4o as an enum constraint "
    "inside the JSON Schema response_format (strict: true). The model physically cannot return "
    "an ID that is not in those lists — an out-of-enum value violates the schema and is "
    "rejected at the OpenAI API level before the response ever reaches the server.", BODY))
story.append(SP(0.2))

story.append(Paragraph("(b)  Save validation  +  temperature = 0", H3))
story.append(Paragraph(
    "After image analysis the server calls save_category and save_brand on the platform API. "
    "If the API returns HTTP 400 (ID not accepted), the server sets a session flag and shows "
    "the seller a picker to choose the correct category manually — the AI is prevented from "
    "guessing a second time. All extraction calls use temperature = 0 (no randomness).", BODY))
story.append(SP())

# ── Session state ─────────────────────────────────────────────────────────────
story.append(Paragraph("In-memory session state", H2))
story.append(Paragraph(
    "Each seller's session is stored in memory, keyed by Bearer token. If the server restarts "
    "the session is lost, but all conversation messages remain safe in PostgreSQL.", BMUT))
story.append(SP(0.3))

S1, S2 = 4.8*cm, PW - 4.8*cm
sess_rows = [
    [_h("Session key"), _h("What it stores")],
    [_m("user_id / user_name"),       _v("Resolved on first turn from platform API via Bearer token")],
    [_m("listing_id"),                _v("UUID of the draft listing currently being worked on")],
    [_m("image_analysis"),            _v("Full GPT-4o Vision result — brandId, leafCategoryId, itemType, description")],
    [_m("collected"),                 _v("Dict of fields gathered so far: condition_id, size, price, address_id")],
    [_m("category_tree"),             _v("Cached after fetch_categories — avoids redundant API calls per turn")],
    [_m("conversation_history"),      _v("Rolling last 20 messages sent to GPT-4o as conversational context")],
    [_m("_category_save_failed"),     _v("True when detected category is not in catalog — blocks AI from guessing")],
    [_m("_detected_category_name"),   _v("Plain-English item name (e.g. 'Sneakers') shown to seller when category is missing")],
    [_m("_brand_save_failed"),        _v("True when detected brandId was rejected by the platform API on save")],
    [_m("_addr_collect"),             _v("Active address-collection state machine — stores current step and collected data")],
]
sst = Table(sess_rows, colWidths=[S1, S2])
sst.setStyle(_ts(_header_extras()))
story.append(sst)
story.append(SP())

# ── Address validation ────────────────────────────────────────────────────────
story.append(KeepTogether([
    Paragraph("Address field validation rules", H2),
    Paragraph(
        "Each field is validated with a regex before being accepted. "
        "If validation fails the bot re-sends the same question with an error message — "
        "the step does not advance until a valid answer is given.", BMUT),
    SP(0.3),
]))

V1, V2 = 3.6*cm, PW - 3.6*cm
addr_rows = [
    [_h("Field"), _h("Validation rule")],
    [_m("fullName"),     _v("Letters, spaces, hyphens, apostrophes only — minimum 2 words and 3 characters total")],
    [_m("phoneNumber"),  _v("US format: exactly 10 local digits after stripping formatting; area code must not start with 0 or 1")],
    [_m("addressLine1"), _v("Minimum 5 characters and must contain at least one digit (the street number)")],
    [_m("city"),         _v("Letters, spaces, hyphens only — minimum 2 characters, no digits allowed")],
    [_m("state"),        _v("Letters and hyphens only — minimum 2 characters")],
    [_m("postalCode"),   _v("Letters, digits, and dashes only — minimum 3 characters")],
    [_m("country"),      _v("Letters and spaces only — minimum 2 characters")],
    [_m("addressLine2"), _v("Optional — skipped entirely if blank or the seller types 'skip'; no validation applied")],
]
avt = Table(addr_rows, colWidths=[V1, V2])
avt.setStyle(_ts(_header_extras()))
story.append(avt)
story.append(SP(0.5))

story.append(Paragraph(
    "For a more complete solution, a Mapbox or Google Places autocomplete widget on the frontend "
    "can replace the field-by-field collection entirely — the seller types an address, picks from "
    "suggested results, and the structured data is sent to the backend in one payload.", BMUT))

# ── Build ─────────────────────────────────────────────────────────────────────
doc = SimpleDocTemplate(
    OUTPUT,
    pagesize=A4,
    leftMargin=L_MARGIN, rightMargin=R_MARGIN,
    topMargin=T_MARGIN + 0.6*cm,   # extra for green header bar
    bottomMargin=B_MARGIN + 0.4*cm,
    title="ALUTD Chatbot Documentation",
    author="ALUTD Team",
    subject="Architecture & Feature Reference",
)

doc.build(
    story,
    onFirstPage=draw_cover,
    onLaterPages=draw_page,
)
print(f"✓  PDF saved → {OUTPUT}")
