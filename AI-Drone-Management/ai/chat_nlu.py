"""Extra chat intelligence: typo-tolerant places, sticky language, quote editing cues."""
import difflib
import re

from ai import slots
from database.db import PLACES, PLACES_AM

_EXTRA = {"Bishoftu": ["debre zeit", "debrezeit", "bishofitu"], "Merkato": ["mercato"], "Adama": ["nazret", "nazareth"],
          "Bole Airport": ["bole"], "Legetafo": ["legetafo", "legetafo legedadi"], "Sendafa": ["sendafa"],
          "Addis Ababa (Piassa)": ["piassa", "piazza", "addis ababa", "addis"]}
_STOP = {"from", "bole", "home", "some", "there", "where", "what", "send", "mail", "with", "about", "after", "adam",
         "make", "need", "want", "that", "this", "please", "medicine", "package", "order", "deliver", "delivery"}


def _vocab():
    v = {}
    for name in PLACES:
        base = name.lower().split(" (")[0]
        for w in {base, base.split()[0]} | set(_EXTRA.get(name, [])):
            if w.isascii() and len(w) >= 4:
                v[w] = name
    return v


_AM_STOP = {"ላክ", "ላክልኝ", "ላኩ", "እፈልጋለሁ", "ማድረስ", "እባክህ", "እባክዎ", "መላክ", "ልላክ", "ኪሎ", "ወደ", "ከ", "ትዕዛዝ", "ትዕዛዜ", "አድርስ",
            "አስቸኳይ", "ፈጣን", "ምግብ", "መድሃኒት", "ሰነድ", "ስጦታ", "እቃ", "እሽግ", "ፓኬጅ", "አይ", "አዎ", "እሺ", "ይሁን", "ሰላም", "ዋጋ", "ክፍያ", "ተኩል"}
_AM_PREFIX = ("ወደ", "ከ", "ለ", "በ", "የ")


def _am_vocab():
    from ai import places as pl
    v = {}
    for name in PLACES:
        for a in pl.aliases(name):
            if not a.isascii() and " " not in a and len(a) >= 3:
                v[a] = name
    return v


def fuzzy_places_am(text):
    """[(start, end, name)] for misspelled Amharic place names, also with an attached prefix (ከሰባታ, ወደዱከም)."""
    vocab, out = _am_vocab(), []
    t = slots.normalize(text)
    for m in re.finditer(r"[\u1200-\u137f]{3,}", t):
        w, off = m.group(), m.start()
        cands = [(w, 0)] + [(w[len(p):], len(p)) for p in _AM_PREFIX if w.startswith(p) and len(w) - len(p) >= 3]
        if any(word in vocab for word, _ in cands):          # already an exact place (handled by the exact matcher)
            continue
        for word, skip in cands:
            if word in _AM_STOP:
                continue
            close = difflib.get_close_matches(word, list(vocab), n=1, cutoff=0.66)
            if not close:
                continue
            ratio = difflib.SequenceMatcher(None, word, close[0]).ratio()
            if (len(word) >= 4 and ratio >= 0.75) or (len(word) == 3 and word[0] == close[0][0] and ratio >= 0.66):
                out.append((off + skip, m.end(), vocab[close[0]]))
                break
    return out


def fuzzy_places(text):
    """[(start, end, name)] for misspelled place names: Latin ('adma', 'bishofu', 'sebta') and Amharic ('ሰባታ')."""
    vocab, out = _vocab(), []
    for m in re.finditer(r"[a-z]{4,}", text.lower()):
        w = m.group()
        if w in vocab:
            out.append((m.start(), m.end(), vocab[w]))
            continue
        if w in _STOP:
            continue
        close = difflib.get_close_matches(w, list(vocab), n=1, cutoff=0.8)
        if close:
            out.append((m.start(), m.end(), vocab[close[0]]))
    return out + fuzzy_places_am(text)


EN_WORDS = {"the", "to", "from", "my", "is", "you", "send", "order", "please", "how", "what", "where", "can", "want", "deliver", "cancel", "track", "thanks", "thank", "hello", "pay"}


def sticky_lang(text, detected_strong, ctx):
    """Keep the conversation language for neutral messages like 'ok', '2', 'Bole'."""
    words = set(re.findall(r"[a-z']+", text.lower()))
    if detected_strong == "am":
        ctx["lang"] = "am"
    elif words & EN_WORDS and not re.search(r"[\u1200-\u137f]", text):
        ctx["lang"] = "en"
    return ctx.get("lang", detected_strong)


def role_cue(t):
    """'dest' / 'pickup' / None for a bare place in an edit like 'change destination to X'."""
    if re.search(r"dest|deliver|drop|\bto\b|wede|ወደ|መድረሻ|ማድረሻ", t):
        return "dest"
    if re.search(r"pick|from|\bat\b|ከ|መውሰጃ", t):
        return "pickup"
    return None


def priority_cue(t):
    if re.search(r"express|urgent|asap|faster|quick|አስቸኳይ|ፈጣን|በፍጥነት", t) and not re.search(r"not (urgent|express)|no rush", t):
        return "High"
    if re.search(r"no rush|not urgent|normal|standard|regular|cheaper|ርካሽ|መደበኛ|አትቸኩል", t):
        return "Normal"
    return None
