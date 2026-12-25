"""Slot extraction and message-intent guards for the customer agent (no machine learning, fully testable).

- normalize(): Amharic spelling variants (ሐ/ኀ -> ሀ, ሠ -> ሰ, ዐ -> አ, ፀ -> ጸ), Ethiopic digits and punctuation.
- parse_weight(): "2 kg", "2,5kg", "500 gram", "half a kilo", "two kilos", "ሁለት ኪሎ ተኩል", "፪ ኪሎ", "hulet kilo"...
- find_item(): item words, tolerant of typos ("medcine", "docments").
- affirmation(): 'yes' ONLY for a pure confirmation. "ok but make it 3 kg" or "yes to Dukem" are changes, not confirmations.
"""
import difflib
import re

# ------------------------------------------------------------------ normalisation
_VARIANTS = {0x1210: 0x1200, 0x1280: 0x1200,   # ሐ, ኀ -> ሀ
             0x1220: 0x1230,                   # ሠ -> ሰ
             0x12D0: 0x12A0,                   # ዐ -> አ
             0x1340: 0x1338}                   # ፀ -> ጸ
_TABLE = {src + i: dst + i for src, dst in _VARIANTS.items() for i in range(8)}
_TABLE.update({ord(c): str(i) for i, c in enumerate("፩፪፫፬፭፮፯፰፱", 1)})
_TABLE.update({ord("፲"): "10", 0x1361: " ", 0x1362: ".", 0x1363: " ", 0x1364: " ", 0x1365: " ", 0x1366: " ", 0x1367: "?", 0x1368: "."})


def normalize(text):
    """Lower-case, unify Amharic letter variants, Ethiopic digits and punctuation."""
    return str(text).lower().translate(_TABLE).replace("\u200b", "")


def is_ethiopic(s):
    return bool(re.search(r"[\u1200-\u137f]", s))


# ------------------------------------------------------------------ numbers
NUM_EN = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
          "a": 1, "an": 1, "half": 0.5}
NUM_AM = {"አንድ": 1, "ሁለት": 2, "ሶስት": 3, "አራት": 4, "አምስት": 5, "ስድስት": 6, "ሰባት": 7, "ስምንት": 8, "ዘጠኝ": 9, "አስር": 10,
          "ግማሽ": 0.5, "ግማሹ": 0.5}
NUM_LATIN_AM = {"and": 1, "ande": 1, "hulet": 2, "sost": 3, "arat": 4, "amist": 5, "sidist": 6, "sebat": 7, "simint": 8,
                "zetegn": 9, "asir": 10, "gimash": 0.5}
_NUMWORD = {**NUM_EN, **NUM_AM, **NUM_LATIN_AM}
_KG = r"(?:kgs?|kilograms?|kilogrammes?|kilos?|kg\.?|ኪሎግራም|ኪሎ|ኪ\.ግ|ኪግ|ኪ ግ)"
_G = r"(?:grams?|gm|gms|g|ግራም)"
_WORDS = "|".join(sorted(map(re.escape, _NUMWORD), key=len, reverse=True))
_AND_HALF = r"(?:\s*(?:and a half|and half|1/2|ተኩል|ተኩሉ))?"
_NUM = r"(\d+(?:[.,]\d+)?)"


def _num(s):
    return float(s.replace(",", "."))


def parse_weight(t, awaiting=None):
    """Weight in kg from free text, or None. `awaiting == 'weight'` also accepts a bare number or number word."""
    t = normalize(t)
    t = re.sub(r"(?<=\d)\s*,\s*(?=\d{1,2}\b)", ".", t)                     # 2,5 kg -> 2.5 kg
    m = re.search(_NUM + r"\s*" + _G + r"(?![a-z])", t)
    if m:
        return round(_num(m.group(1)) / 1000.0, 3)
    m = re.search(r"(\d+)\s+1/2\s*" + _KG + r"(?![a-z])", t)
    if m:
        return int(m.group(1)) + 0.5
    if re.search(r"(?<!and )(?<!and a )\bhalf (?:a |an |of a )?" + _KG + r"(?![a-z])|(?<![\d/])1/2\s*" + _KG + r"(?![a-z])", t):
        return 0.5
    m = re.search(_NUM + _AND_HALF + r"\s*" + _KG + r"(?![a-z])" + r"(\s*ተኩል)?", t)
    if m:
        return _num(m.group(1)) + (0.5 if (m.group(0).find("ተኩል") >= 0 or "half" in m.group(0) or "1/2" in m.group(0)) else 0.0)
    m = re.search(r"\b(" + _WORDS + r")\b(\s+and a half|\s+and half|\s+ተኩል)?\s*(?:" + _KG + r"(?![a-z]))(\s*ተኩል)?", t) or \
        re.search(r"(" + _WORDS + r")(\s*ተኩል)?\s*(?:" + _KG + r")(\s*ተኩል)?", t)
    if m:
        base = _NUMWORD[m.group(1)]
        half = any(g and "ተኩል" in g or g and "half" in g for g in m.groups()[1:])
        return base + (0.5 if half and base != 0.5 else 0.0)
    if re.search(r"\b(?:a|one) (?:kilo|kg|kilogram)\b", t):
        return 1.0
    if awaiting == "weight":
        t2 = t.strip(" .!?")
        m = re.fullmatch(_NUM, t2)
        if m:
            return _num(m.group(1))
        m = re.fullmatch(r"(" + _WORDS + r")(\s+and a half|\s*ተኩል)?", t2)
        if m:
            return _NUMWORD[m.group(1)] + (0.5 if m.group(2) else 0.0)
    return None


# ------------------------------------------------------------------ items
ITEM_KW = {
    "medicine": ["medicine", "medication", "pills", "drug", "medhanit", "መድሃኒት", "መድሀኒት"],
    "food": ["food", "lunch", "meal", "injera", "ምግብ", "ምሳ", "እንጀራ"],
    "documents": ["document", "papers", "letter", "contract", "ሰነድ", "ወረቀት", "ደብዳቤ"],
    "gift": ["gift", "present", "ስጦታ"],
    "electronics": ["phone", "laptop", "charger", "electronics", "ስልክ", "ላፕቶፕ"],
    "package": ["package", "parcel", "box", "eshig", "ፓኬጅ", "እሽግ", "እቃ"],
}
_ITEM_LATIN = {w: k for k, ws in ITEM_KW.items() for w in ws if w.isascii() and len(w) >= 5}


def find_item(t):
    t = normalize(t)
    for k, kws in ITEM_KW.items():
        if any(normalize(w) in t for w in kws):
            return k
    for w in re.findall(r"[a-z]{5,}", t):                                   # typo-tolerant: 'medcine', 'docments'
        c = difflib.get_close_matches(w, list(_ITEM_LATIN), n=1, cutoff=0.8)
        if c:
            return _ITEM_LATIN[c[0]]
    return None


# ------------------------------------------------------------------ yes / no / hedge
_YES_CORE = {"yes", "yeah", "yep", "yup", "ok", "okay", "okey", "sure", "confirm", "confirmed", "y", "correct", "right",
             "perfect", "great", "agreed", "አዎ", "አዎን", "እሺ", "ይሁን", "አረጋግጣለሁ", "አረጋግጥ", "awo", "eshi", "eshiii", "ደህና"}
_NO_CORE = {"no", "nope", "nah", "cancel", "stop", "never", "n", "dont", "don't", "አይ", "አይደለም", "ተወው", "ተው", "አይሆንም", "አልፈልግም", "ayi", "aydelem"}
_FILLER = {"please", "plz", "pls", "thanks", "thank", "you", "go", "ahead", "do", "it", "place", "the", "order", "send", "that",
           "works", "sounds", "good", "fine", "i", "confirm", "is", "now", "not", "mind", "want", "to",
           "ላክ", "እባክዎ", "እባክህ", "እባክሽ", "አመሰግናለሁ", "በጣም", "ጥሩ", "ነው", "አድርግ", "ይላክ", "አሁን", "ትዕዛዙን", "ልክ"}
_HEDGE = re.compile(r"\b(maybe|perhaps|hmm+|not sure|unsure|i think|i guess|probably|wait|hold on|let me think|"
                    r"what if)|ምናልባት|እርግጠኛ አይደለሁም|አላውቅም|ቆይ|ትንሽ ላስብ")


def _tokens(t):
    t = normalize(t)
    t = re.sub(r"[^\w\u1200-\u137f'/ ]+", " ", t)
    return [re.sub(r"(.)\1{2,}", r"\1", w) for w in t.split()]


def affirmation(text):
    """'yes' | 'no' | 'hedge' | None. 'yes'/'no' only when the WHOLE message is a plain yes/no (plus polite filler):
    'ok but make it 3 kg', 'yes to Dukem', 'no rush' return None so they are handled as changes, never as a confirmation."""
    toks = _tokens(text)
    if not toks:
        return None
    if _HEDGE.search(normalize(text)) and not (len(toks) == 1 and toks[0] in _YES_CORE):
        return "hedge"
    allowed = _YES_CORE | _NO_CORE | _FILLER

    def fuzzy(w):
        return w if w in allowed or not w.isascii() or len(w) < 3 else (difflib.get_close_matches(w, list(allowed), n=1, cutoff=0.8) or [w])[0]
    toks = [fuzzy(w) for w in toks]
    if not all(w in allowed for w in toks):
        return None
    has_no = any(w in _NO_CORE for w in toks) or ("not" in toks and ("want" in toks or "now" in toks))
    has_yes = any(w in _YES_CORE for w in toks)
    if has_no and not (has_yes and not has_no):
        return "no" if "no" in toks or has_no else None
    return "yes" if has_yes else None


# ------------------------------------------------------------------ follow-up cues
REPEAT_CUE = re.compile(r"\b(again|same as (?:last|before)|like (?:last time|before)|repeat|the usual|same order|one more)\b|"
                        r"እንደገና|እንደ ቅድሙ|እንደ ቀድሞው|ድገመው|ድገም|ያንኑ")
THERE_CUE = re.compile(r"\b(from there|from the same place|same place|same destination|same address)\b|ከዚያው|ከዛው|ከዚያ|ያው ቦታ|ተመሳሳይ")
RETRY_CUE = re.compile(r"\b(try again|retry|check again|now\??|any better|is it better)\b|እንደገና ሞክር|እንደገና ተመልከት|አሁንስ")
WHY_CUE = re.compile(r"\b(why|how come|reason|explain)\b|ለምን|ምክንያት")
PRICE_CUE = re.compile(r"how much|price|cost|fee|total|ስንት ብር|ዋጋ|ምን ያህል ብር")
ETA_CUE = re.compile(r"how long|how fast|\beta\b|when|how many min|minutes|ስንት ደቂቃ|መቼ|ምን ያህል ጊዜ|ምን ያህል ደቂቃ")
