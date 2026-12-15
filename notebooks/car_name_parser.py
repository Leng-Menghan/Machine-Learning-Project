"""Split a raw CarDekho ``name`` string into ``(brand, model)``.

    >>> split_car_name("Hyundai Grand i10 Asta")
    ('Hyundai', 'Grand i10')
    >>> split_car_name("Land Rover Range Rover Evoque 2.2L Dynamic")
    ('Land Rover', 'Range Rover')

A raw name mixes three things: brand (manufacturer), model, and variant
(trim / engine / emission words such as "Magna", "VDI", "1.6", "BSIV").
This module keeps the first two and drops the variant.

Rules
-----
1. Brand = first word, except the cases in ``MULTI_WORD_BRANDS`` and
   ``BRAND_FIXES`` (two-word brands, glued typos, model names used as brand).
2. Marketing prefixes in ``SKIP_WORDS`` are ignored ("New C-Class" -> "C-Class").
3. Model = the longest phrase from ``MODEL_RULES[brand]`` that the rest of the
   name starts with; otherwise the first word after the brand.
   ``MODEL_RULES`` holds multi-word models ("Wagon R"), spelling variants
   ("Ecosport" -> "EcoSport") and generation names merged into their model
   family ("Elite i20" -> "i20"). Generation words written *after* the family
   ("Santro Xing", "Innova Crysta", "Alto 800") are merged by rule 3 anyway.

Used by Notebook 02 (cleaning) and by ``predict_car_price()`` in Notebook 04,
so training data and new cars are split identically.
"""

MULTI_WORD_BRANDS = {"Land Rover"}

# Raw first word -> (brand, model). These names carry no further model info.
BRAND_FIXES = {
    "OpelCorsa": ("Opel", "Corsa"),                 # brand and model glued together
    "Ambassador": ("Hindustan Motors", "Ambassador"),  # Ambassador is the model
}

SKIP_WORDS = {"new"}

# Lower-case phrase the model part starts with -> canonical model name.
MODEL_RULES = {
    "Maruti": {
        "swift dzire": "Swift Dzire",
        "wagon r": "Wagon R",
        "alto k10": "Alto K10",
        "vitara brezza": "Vitara Brezza",
        "grand vitara": "Grand Vitara",
        "zen estilo": "Zen Estilo",
        "estilo": "Zen Estilo",
        "sx4 s cross": "S-Cross",
    },
    "Hyundai": {
        "grand i10": "Grand i10",
        "i20 active": "i20 Active",
        "elite i20": "i20",
        "santa fe": "Santa Fe",
    },
    "Mahindra": {
        "kuv 100": "KUV100",
        "tuv 300": "TUV300",
        "renault logan": "Logan",
        "verito vibe": "Verito Vibe",
    },
    "Tata": {
        "indica vista": "Indica Vista",
        "indigo cs": "Indigo CS",
    },
    "Toyota": {
        "etios liva": "Etios Liva",
        "etios cross": "Etios Cross",
    },
    "Ford": {
        "ecosport": "EcoSport",
        "figo aspire": "Figo Aspire",
        "aspire": "Figo Aspire",
        "fiesta classic": "Fiesta Classic",
        "classic": "Fiesta Classic",
    },
    "Honda": {"brv": "BR-V"},
    "Chevrolet": {"aveo u-va": "Aveo U-VA"},
    "Datsun": {
        "go plus": "GO Plus",
        "redigo": "redi-GO",
        "redi-go": "redi-GO",
    },
    "Fiat": {"grande punto": "Punto"},
    "Mercedes-Benz": {"b class": "B-Class"},
    "Mitsubishi": {"pajero sport": "Pajero Sport"},
    "Volvo": {"xc 90": "XC90"},
    "BMW": {
        "3 series": "3 Series",
        "5 series": "5 Series",
        "7 series": "7 Series",
    },
    "Land Rover": {"range rover": "Range Rover"},
}


def split_car_name(name):
    """Return ``(brand, model)`` for a raw car name; ``"Unknown"`` if missing."""
    words = str(name).split()
    if not words:
        return "Unknown", "Unknown"

    if " ".join(words[:2]) in MULTI_WORD_BRANDS:
        brand, rest = " ".join(words[:2]), words[2:]
    elif words[0] in BRAND_FIXES:
        return BRAND_FIXES[words[0]]
    else:
        brand, rest = words[0], words[1:]

    while rest and rest[0].lower() in SKIP_WORDS:
        rest = rest[1:]
    if not rest:
        return brand, "Unknown"

    text = " ".join(rest).lower()
    rules = MODEL_RULES.get(brand, {})
    for phrase in sorted(rules, key=len, reverse=True):
        if text == phrase or text.startswith(phrase + " "):
            return brand, rules[phrase]
    return brand, rest[0]
