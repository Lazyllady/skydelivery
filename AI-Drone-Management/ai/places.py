"""Place lookup in English and Amharic (typo-tolerant), plus pickup/destination role detection."""
import re

from ai import slots
from ai.chat_nlu import fuzzy_places
from database.db import PLACES, PLACES_AM

# Amharic names that older databases got wrong: plain "ቦሌ" is the Bole area, not the airport.
AM_OVERRIDE = {"Bole": ["ቦሌ"], "Bole Airport": ["ቦሌ ኤርፖርት", "ቦሌ አየር ማረፊያ", "ቦሌ አውሮፕላን ማረፊያ"]}


def _base(name):
    return name.lower().split(" (")[0]


def aliases(name):
    base = _base(name)
    first = base.split()[0]
    out = {base} | set(PLACES_AM.get(name, [])) if name not in AM_OVERRIDE else {base} | set(AM_OVERRIDE[name])
    if first == base or not any(_base(o) == first for o in PLACES if o != name):   # 'bole' means Bole, not Bole Airport
        out.add(first)
    return {slots.normalize(a) for a in out}


def label(name, lang="en"):
    if lang == "am":
        am = AM_OVERRIDE.get(name) or PLACES_AM.get(name)
        if am:
            return am[0]
    return name.split(" (")[0]


def find_places_x(text):
    """[(start, end, canonical name, typed text, exact)] in order of appearance, one entry per place.
    exact=False means a misspelling was corrected ('adma' -> Adama), so the agent can say so."""
    t = slots.normalize(text)
    hits = {}
    for name in PLACES:
        for al in aliases(name):
            if al.isascii():
                m = re.search(r"\b" + re.escape(al) + r"\b", t)
                s, e = (m.start(), m.end()) if m else (-1, -1)
            else:
                s = t.find(al)
                e = s + len(al)
            if s >= 0 and (name not in hits or s < hits[name][0] or (s == hits[name][0] and e > hits[name][1])):
                hits[name] = (s, e, t[s:e], True)
    for s, e, n in fuzzy_places(t):  # typo-tolerant fallback: Latin ('adma', 'merkto') and Amharic ('ሰባታ')
        if n not in hits:
            hits[n] = (s, e, t[s:e], False)
    spans = sorted(((s, e, n, typed, ex) for n, (s, e, typed, ex) in hits.items()), key=lambda x: (x[0], -(x[1] - x[0])))
    out = []
    for h in spans:                                   # overlapping matches: keep the longest ('bole airport' over 'bole')
        if out and h[0] < out[-1][1]:
            continue
        out.append(h)
    return out


def find_places(text):
    """[(start, end, canonical name)] in order of appearance, one entry per place."""
    return [(s, e, n) for s, e, n, _t, _x in find_places_x(text)]


def resolve_place(text):
    f = find_places(str(text))
    return f[0][2] if f else None


def route_from_text(text):
    """-> {'pickup', 'dest', 'others', 'fixed'}; understands 'from X to Y' and Amharic 'ከX ወደ Y'.
    `fixed` maps a canonical place to the misspelled text it was read from."""
    t = slots.normalize(text)
    pick = dest = None
    others = []
    fixed = {}
    for s, e, name, typed, exact in find_places_x(t):
        if not exact:
            fixed[name] = typed
        before = t[max(0, s - 14):s]
        if re.search(r"(from|pickup at|pick up at|pick up from|collect from)\s*$", before) or before.endswith("ከ"):
            pick = pick or name
        elif re.search(r"(\bto|into|towards|deliver at|ወደ|ለ)\s*$", before):
            dest = dest or name
        else:
            others.append(name)
    rest = [n for n in others if n not in (pick, dest)]
    if pick is None and dest is None and len(rest) >= 2:
        pick, dest, rest = rest[0], rest[1], rest[2:]
    elif pick is None and dest is not None and len(rest) >= 1 and len(others) >= 1 and re.search(r"\b(from|ከ)", t):
        pick, rest = rest[0], rest[1:]
    elif dest is None and pick is not None and len(rest) >= 1:
        dest, rest = rest[0], rest[1:]
    return {"pickup": pick, "dest": dest, "others": rest, "fixed": fixed}
