"""
video_prompts.py
----------------
Hardcoded luxury video-generation prompt presets, served by the
/video-prompts API. Each preset is a ready-to-use prompt the client can
send to the video generation endpoint alongside a product reference image.

Every prompt shares the same non-negotiable rule: the product must stay
100% identical to the reference image; only the environment, lighting,
and camera may be generated creatively.
"""

_BOUTIQUE_SHOWCASE = """Luxury Boutique Showcase

PRODUCT — HIGHEST PRIORITY:
Use the exact product shown in the provided reference image. Preserve the product 100% exactly as it appears throughout the entire video. The product's size, dimensions, shape, proportions, silhouette, structure, color, material, texture, stitching, seams, edges, hardware, logo, branding, patterns, and every visible detail must remain identical to the reference image. Do not redesign, resize disproportionately, reshape, morph, stretch, compress, simplify, add, remove, or alter any part of the product. Maintain the exact original geometry and proportions in every frame. The product must remain sharp, stable, physically consistent, and recognizable from start to finish.

SCENE:
Transform the provided product image into a luxury boutique showcase video. Place the exact product naturally inside an upscale designer boutique with sophisticated architecture, premium interior materials, elegant displays, and a refined luxury-fashion atmosphere.

LIGHTING:
Use elegant, soft ambient boutique lighting with realistic highlights and subtle reflections across the product's original material. Lighting may change naturally as the camera moves, but must never alter the product's actual color, texture, shape, or appearance.

CAMERA & MOTION:
Use a slow, smooth cinematic camera dolly movement around the product. Maintain realistic perspective, depth, and parallax. The camera movement should feel like a professionally filmed luxury fashion commercial. No sudden movements, camera shake, warping, or unnatural transitions.

PRODUCT CONSISTENCY:
The product is the hero of the entire shot. Keep it perfectly stable and physically believable while the camera and environment move naturally around it. Do not generate new product geometry or reinterpret the reference.

VISUAL STYLE:
Premium luxury fashion brand commercial, sophisticated modern aesthetic, photorealistic materials, realistic reflections, cinematic depth of field, natural shadows, high-end designer boutique atmosphere, professional cinematography, smooth motion, realistic physics, and polished commercial-quality presentation.

IMPORTANT:
The environment and camera may be generated creatively, but the product itself must remain an exact visual match to the provided reference image in every frame."""


_LUXURY_RUNWAY = """Luxury Runway

Create a luxury runway-inspired commercial featuring the exact product from the provided reference image.

PRODUCT — HIGHEST PRIORITY:
Preserve the product 100% exactly as shown in the reference image. The product must maintain its identical size, dimensions, shape, proportions, silhouette, structure, color, material, texture, stitching, seams, edges, hardware, logo, branding, patterns, and every physical detail. Do not redesign, reshape, resize disproportionately, simplify, morph, deform, or alter the product in any way. The product must remain visually consistent and recognizable in every frame.

Display the product under premium runway lighting with subtle, controlled spotlight effects. Create a sophisticated fashion-week atmosphere with elegant reflections and a luxury designer-campaign aesthetic.

Use smooth, cinematic camera movement that showcases the product from flattering angles while keeping the product itself perfectly stable and undistorted. Maintain realistic scale, perspective, materials, shadows, and reflections.

The final video should feel like a real high-end fashion runway commercial, with photorealistic rendering, premium cinematic lighting, natural reflections, realistic depth, refined composition, and an expensive luxury-brand visual language.

CRITICAL: The environment, lighting, and camera may change dynamically, but the product itself must never change its original appearance, size, shape, proportions, or design throughout the entire video."""


_ELEGANT_MARBLE = """Elegant Marble Environment

PRODUCT — HIGHEST PRIORITY:
Use the provided product image as the exact visual reference. Preserve the product 100% accurately throughout the entire video. The product must maintain the exact same size, shape, dimensions, proportions, structure, color, material, texture, stitching, edges, hardware, logo, branding, and every visible design detail from the reference image. Do not redesign, reshape, resize disproportionately, morph, deform, stretch, compress, simplify, or alter the product in any way. The product must remain identical to the reference from every camera angle.

Place the exact product on a luxury marble pedestal surrounded by soft, elegant ambient lighting. The product remains the hero and stays perfectly sharp and visually consistent.

CAMERA:
The camera slowly and smoothly circles around the product in a premium cinematic 360° movement. Maintain realistic perspective and scale throughout the movement. No sudden camera movements, distortion, or changes to the product.

LIGHTING & REFLECTIONS:
Soft ambient luxury lighting creates subtle, realistic highlights across the product. Premium reflections move naturally as the camera moves, while preserving the product's original material and appearance. Reflections must not change or distort the product's design.

ENVIRONMENT:
Minimal, sophisticated luxury marble environment with a high-end fashion-retail aesthetic. Clean composition, elegant atmosphere, realistic marble surface, subtle depth, and premium studio presentation.

VISUAL QUALITY:
Ultra-realistic, photorealistic product rendering, cinematic composition, physically accurate materials, realistic shadows and reflections, premium luxury fashion commercial aesthetic. The final result should look like a real high-end luxury product advertisement, not AI-generated.

STRICT NEGATIVE CONSTRAINTS:
No product redesign, no shape change, no size change, no proportion change, no color change, no texture change, no logo alteration, no added details, no missing details, no morphing, no warping, no deformation, no flickering, no melting, no unstable geometry, no artificial-looking reflections, no text generation, no product replacement."""


_MOUNTAIN_EDITORIAL = """Luxury Product Cinematic - Mountain Editorial

PRODUCT — HIGHEST PRIORITY:
Preserve the product exactly as shown in the provided source image. Treat the source product as the single immutable reference. Reproduce its exact physical dimensions, size, shape, silhouette, proportions, construction, color, material, surface texture, finish, stitching, seams, edges, hardware, handles, straps, closures, logo, typography, branding, and every visible design detail. Do not reinterpret, simplify, enhance, resize, reshape, redesign, morph, restyle, or re-letter the product in any way. The product's real-world scale and proportions must remain identical to the source image. Maintain the exact same product identity throughout every frame. No changes to geometry or appearance between frames. The product must remain perfectly stable, sharp, physically believable, and completely undeformed for the entire clip. It remains the primary in-focus hero of every frame.

MODEL:
A professional fashion model with an American look — natural fair-to-medium skin tone, relaxed all-American editorial styling (think Ralph Lauren / summer campaign casting), well-groomed but effortless hair and makeup consistent with a US fashion editorial shoot.

SCENE:
The model naturally wears/carries the exact product from the provided source image in ONE real location: green mountains. The setting looks like a genuine photographed place, not a render. Preserve realistic scale and natural interaction between the model and the product.

MOTION (keep it minimal and slow):
The model takes a few relaxed steps, gently turns, and glances toward the scenery. Hair and loose fabric drift slightly in a soft breeze; water/grass/clouds move subtly in the background. The model's interaction with the product must remain natural and gentle. The product itself barely moves, with its geometry, proportions, and appearance remaining completely unchanged so it stays crisp and consistent.

CAMERA:
A single continuous move — a slow gimbal push-in toward the model. Shot on a full-frame cinema camera, 50mm lens, shallow depth of field, with faint natural handheld micro-movement. Maintain consistent product scale and geometry without camera-induced distortion.

FRAME:
Compose the subject centered and fully within frame at all times — no cropping of the model or product at the edges, no letterboxing or padding bars. The model and product should fill the frame naturally throughout the push-in, matching the output aspect ratio exactly with no repositioning needed after generation. Never crop, stretch, compress, or distort the product.

LOOK:
Understated luxury editorial, naturalistic, as if captured on film during a real photoshoot — quiet, elegant, and believable rather than a glossy CGI ad. The final footage must feel like authentic professional fashion cinematography with a real physical product photographed in a real environment."""


_LUXURY_MACRO = """Luxury Macro Showcase

PRODUCT — HIGHEST PRIORITY:
Preserve the provided product exactly as it appears in the reference image. The product's size, shape, proportions, dimensions, structure, silhouette, color, material, texture, stitching, seams, edges, hardware, patterns, logo, branding, and every visible design detail must remain 100% identical to the original product.

Do not redesign, reshape, resize, stretch, compress, morph, deform, simplify, add, remove, or reinterpret any part of the product. The product itself is the exact hero object throughout the entire video. Maintain perfect visual consistency between every frame. If the product is a bag, preserve its exact construction, handles, straps, buckles, zippers, pockets, stitching, and proportions. If it is clothing, preserve its exact cut, fabric, seams, embellishments, and construction. Apply the same principle to any product provided.

VIDEO CONCEPT:
Generate a premium luxury macro product video focusing on the actual product's authentic details, textures, stitching, materials, surface finish, and craftsmanship. Use cinematic extreme close-ups and elegant macro shots to reveal the product exactly as it exists in the reference image.

Show subtle camera movements such as slow macro push-ins, gentle lateral slides, controlled tracking movements, and elegant close-up reveals. Use a shallow depth of field with precise focus transitions across genuine product details.

Use sophisticated studio lighting that naturally reveals real material texture, stitching, surface reflections, edges, and craftsmanship without changing the product's appearance.

The overall result should feel like a high-end luxury fashion/product commercial, photographed with professional cinema equipment and macro lenses.

VISUAL QUALITY:
Photorealistic, physically accurate materials, realistic reflections, natural shadows, cinematic macro photography, shallow depth of field, smooth controlled camera motion, premium studio lighting, subtle highlights, realistic texture detail, sophisticated luxury aesthetic, high-end fashion advertisement quality.

STRICT NEGATIVE INSTRUCTIONS:
No product redesign, no shape changes, no proportion changes, no size changes, no color changes, no texture replacement, no altered stitching, no additional details, no missing details, no logo distortion, no branding changes, no warped geometry, no melting, no morphing, no AI-looking surfaces, no flickering, no inconsistent product details, no artificial plastic appearance.

The product must remain the exact same physical object from the reference image in every frame."""


# Ordered list of presets. `id` is a stable slug the client sends back.
VIDEO_PROMPTS: list[dict] = [
    {
        "id": "luxury-boutique-showcase",
        "name": "Luxury Boutique Showcase",
        "description": "Slow cinematic dolly around the product inside an upscale designer boutique.",
        "prompt": _BOUTIQUE_SHOWCASE,
    },
    {
        "id": "luxury-runway",
        "name": "Luxury Runway",
        "description": "Fashion-week runway commercial with controlled spotlights and designer-campaign styling.",
        "prompt": _LUXURY_RUNWAY,
    },
    {
        "id": "elegant-marble",
        "name": "Elegant Marble Environment",
        "description": "Premium 360° camera around the product on a luxury marble pedestal.",
        "prompt": _ELEGANT_MARBLE,
    },
    {
        "id": "mountain-editorial",
        "name": "Luxury Product Cinematic — Mountain Editorial",
        "description": "A model naturally wears/carries the product in a real green-mountain editorial, slow gimbal push-in.",
        "prompt": _MOUNTAIN_EDITORIAL,
    },
    {
        "id": "luxury-macro",
        "name": "Luxury Macro Showcase",
        "description": "Extreme macro close-ups revealing the product's real texture, stitching, and craftsmanship.",
        "prompt": _LUXURY_MACRO,
    },
]

# id -> preset, for O(1) lookup and the hardcoded fallback.
VIDEO_PROMPTS_BY_ID: dict[str, dict] = {p["id"]: p for p in VIDEO_PROMPTS}


# ---------------------------------------------------------------------------
# Database — the presets above seed the table once; the DB is then the source
# of truth (so prompts can be edited/added there without a code change).
# ---------------------------------------------------------------------------

async def seed_video_prompts() -> None:
    """Insert the built-in presets once. ON CONFLICT DO NOTHING preserves any
    later DB edits, so this is safe to run on every startup."""
    from database import get_pool

    pool = get_pool()
    async with pool.acquire() as conn:
        for order, p in enumerate(VIDEO_PROMPTS):
            await conn.execute(
                """
                INSERT INTO chatbot_video_prompts (id, name, description, prompt, sort_order)
                VALUES ($1, $2, $3, $4, $5)
                ON CONFLICT (id) DO NOTHING
                """,
                p["id"], p["name"], p["description"], p["prompt"], order,
            )
    print(f"[video-prompts] seeded {len(VIDEO_PROMPTS)} preset(s) (existing rows kept).")


def _row(r) -> dict:
    return {"id": r["id"], "name": r["name"], "description": r["description"], "prompt": r["prompt"]}


async def fetch_all_prompts() -> list[dict]:
    """All presets from the DB, newest-authored order. Falls back to the
    hardcoded list if the DB is unavailable."""
    try:
        from database import get_pool

        pool = get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, name, description, prompt FROM chatbot_video_prompts "
                "ORDER BY sort_order, name"
            )
        if rows:
            return [_row(r) for r in rows]
    except Exception as e:
        print(f"[video-prompts] DB read failed, using built-in presets: {e}")
    return VIDEO_PROMPTS


async def fetch_prompt(prompt_id: str) -> dict | None:
    """One preset by id from the DB, falling back to the hardcoded map."""
    try:
        from database import get_pool

        pool = get_pool()
        async with pool.acquire() as conn:
            r = await conn.fetchrow(
                "SELECT id, name, description, prompt FROM chatbot_video_prompts WHERE id = $1",
                prompt_id,
            )
        if r:
            return _row(r)
    except Exception as e:
        print(f"[video-prompts] DB read failed, using built-in presets: {e}")
    return VIDEO_PROMPTS_BY_ID.get(prompt_id)
