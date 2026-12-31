"""
outfit/pairing.py
-----------------
The styling knowledge: how a specific category name maps to a broad
group, and which groups complete a look for a given anchor group.

Category names in inventory are specific ("Handle Bags", "Flats &
Loafers"), so we classify by keyword into a handful of groups and pair
at the group level.
"""

# Group → keywords that appear in category names / titles for that group.
GROUP_KEYWORDS: dict[str, tuple[str, ...]] = {
    "bag":       ("bag", "purse", "clutch", "tote", "satchel", "hobo", "crossbody", "shoulder"),
    "shoes":     ("shoe", "heel", "boot", "sandal", "sneaker", "loafer", "flat", "mule", "pump"),
    "top":       ("top", "blouse", "shirt", "tee", "tank", "sweater", "knit", "cardigan", "corset"),
    "bottom":    ("jean", "pant", "trouser", "skirt", "short", "legging"),
    "outerwear": ("jacket", "coat", "blazer", "cape", "trench", "puffer", "parka"),
    "one_piece": ("dress", "gown", "jumpsuit", "romper"),
    "accessory": ("scarf", "belt", "hat", "jewel", "necklace", "earring", "sunglass", "accessor"),
}

# For each anchor group, the groups whose items complete the outfit.
# A one-piece (dress/jumpsuit) is a full look, so it only needs finishing
# pieces; nothing pairs with itself (that is what "similar" is for).
_PAIRING: dict[str, tuple[str, ...]] = {
    "bag":       ("top", "bottom", "shoes", "outerwear"),
    "shoes":     ("top", "bottom", "bag", "outerwear"),
    "top":       ("bottom", "shoes", "bag", "outerwear"),
    "bottom":    ("top", "shoes", "bag", "outerwear"),
    "outerwear": ("top", "bottom", "shoes", "bag"),
    "one_piece": ("shoes", "bag", "outerwear"),
    "accessory": ("top", "bottom", "shoes", "bag"),
}

# When the anchor group is unknown, aim for a generic complete outfit.
_DEFAULT_COMPLEMENTS = ("top", "bottom", "shoes", "bag")


def classify_group(category_name: str | None, fallback_text: str = "") -> str | None:
    """Map a product to a group, or None if unknown.

    The category name is the authoritative signal and is checked first, so a
    brand or stray word in the title can't misclassify the item (e.g. the brand
    "TOTEME" contains "tote", which would wrongly read a jacket as a bag). Only
    when the category yields nothing do we fall back to the title text.
    """
    category = (category_name or "").lower()
    for group, keywords in GROUP_KEYWORDS.items():
        if any(kw in category for kw in keywords):
            return group

    text = (fallback_text or "").lower()
    for group, keywords in GROUP_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            return group

    return None


def complementary_groups(anchor_group: str | None) -> tuple[str, ...]:
    """Return the groups that complete a look for the anchor group."""
    if anchor_group is None:
        return _DEFAULT_COMPLEMENTS
    return _PAIRING.get(anchor_group, _DEFAULT_COMPLEMENTS)
