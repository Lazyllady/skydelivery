"""Ethiopia-specific helpers: local time (EAT, UTC+3) and time-of-day greetings."""
from datetime import datetime, timedelta, timezone

EAT = timezone(timedelta(hours=3))


def now():
    return datetime.now(EAT)


def greeting(lang="en", at=None):
    h = (at or now()).hour
    if lang == "am":
        return "እንደምን አደሩ" if h < 12 else "እንደምን ዋሉ" if h < 18 else "እንደምን አመሹ"
    return "Good morning" if h < 12 else "Good afternoon" if h < 18 else "Good evening"
