"""Labels: the short keyword names a person reads instead of F and Q numbers.

Reviewers give each finding and question a label (`skill-duration`); the report keeps labels
unique within a session and carries them through every later `--verify` run, so an item keeps
its name across rounds. A missing label is made from the item's own words. IDs (`F4`, `Q2`)
stay the key the commands use.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

MAX_LABEL_WORDS = 4
MAX_LABEL_CHARS = 40
_WORD_RE = re.compile(r"[a-z0-9]+")
LABEL_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

# Words that say nothing about the topic: left out of labels made from a claim.
_FILLER = frozenset(
    """
    a an the and or but nor of to in on at by for with from into onto over under as is are was were
    be been being it its this that these those there their them they which who whom whose what when
    where why how not no yes do does did done has have had can could should would will shall may
    might must than then so such only also very more most less least any all each every some other
    same own both either neither if else while because about after before between during without
    within through via per one two lack lacks missing does doesn plan plans makes make made uses use
    used using needs need never always still yet just say says said state states stated define
    defines defined specify specifies specified describe describes explain explains mention mentions
    """.split()
)


def normalize_label(text: str) -> str:
    """Lowercase words joined by hyphens: at most four words and 40 characters. '' if none."""
    words = _WORD_RE.findall((text or "").lower())[:MAX_LABEL_WORDS]
    out = ""
    for w in words:
        nxt = f"{out}-{w}" if out else w
        if len(nxt) > MAX_LABEL_CHARS:
            break
        out = nxt
    return out or (words[0][:MAX_LABEL_CHARS] if words else "")


def label_from_text(text: str) -> str:
    """A label from a claim or question: its first three words that carry meaning."""
    words = [w for w in _WORD_RE.findall((text or "").lower()) if w not in _FILLER and not w.isdigit() and len(w) > 1]
    return normalize_label("-".join(words[:3])) or "item"


class LabelBook:
    """Hands out labels unique within one report: a repeat gets `-2`, `-3`, …"""

    def __init__(self, reserved: Iterable[str] = ()) -> None:
        self.used: set[str] = set(reserved)

    def take(self, label: str, fallback_text: str = "") -> str:
        base = normalize_label(label) or label_from_text(fallback_text)
        out, n = base, 2
        while out in self.used:
            out = f"{base}-{n}"
            n += 1
        self.used.add(out)
        return out
