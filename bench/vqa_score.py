"""VQA scoring (standard library only, so it runs on the Jetson host as well).

Rules, applied identically to every model:

1. Prediction clean-up: first line only; strip; if the reply starts with "yes"/"no" keep that word.
2. Normalisation (both prediction and the 10 human answers), following the official VQA evaluation:
   lower-case, remove punctuation (keeping decimal points), number words -> digits ("two" -> "2"),
   drop articles (a, an, the), expand a fixed list of contractions.
3. ``vqa_acc``: official VQA accuracy, the mean over the 10 leave-one-out subsets of
   min(1, #matching humans among the other 9 / 3).
4. ``exact``: 1 if the normalised prediction equals the normalised majority answer, else 0.
5. ``contains``: 1 if the normalised majority answer appears as whole words in the prediction.

"""

from __future__ import annotations

import re

_NUMS = {
    "none": "0",
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}
_ARTICLES = {"a", "an", "the"}
_CONTRACTIONS = {
    "dont": "don't",
    "doesnt": "doesn't",
    "isnt": "isn't",
    "arent": "aren't",
    "cant": "can't",
    "wont": "won't",
    "im": "i'm",
    "ive": "i've",
    "thats": "that's",
    "whats": "what's",
    "theyre": "they're",
    "youre": "you're",
}
_PUNCT = re.compile(r"[;/\[\]\"{}()=+\\_\-><@`,?!*#%^&$~|:]")
_PERIOD = re.compile(r"(?<!\d)\.(?!\d)")


def normalize(ans: str) -> str:
    s = ans.lower().replace("\n", " ").replace("\t", " ").strip()
    s = _PUNCT.sub(" ", s)
    s = _PERIOD.sub("", s)
    words = []
    for w in s.split():
        w = _NUMS.get(w, w)
        if w in _ARTICLES:
            continue
        words.append(_CONTRACTIONS.get(w, w))
    return " ".join(words)


def clean_prediction(text: str) -> str:
    line = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    first = re.split(r"[\s,.!]+", line.lower().strip(), maxsplit=1)[0] if line else ""
    if first in {"yes", "no"}:
        return first
    return line.strip().rstrip(".")


def vqa_accuracy(pred: str, answers: list[str]) -> float:
    p = normalize(clean_prediction(pred))
    gts = [normalize(a) for a in answers]
    accs = []
    for i in range(len(gts)):
        others = gts[:i] + gts[i + 1 :]
        accs.append(min(1.0, sum(1 for g in others if g == p) / 3.0))
    return sum(accs) / len(accs) if accs else 0.0


def exact_match(pred: str, majority: str) -> float:
    return float(normalize(clean_prediction(pred)) == normalize(majority))


def contains_match(pred: str, majority: str) -> float:
    """Lenient rule (same for every model): the normalised majority answer appears as whole words in the
    normalised first line of the prediction ("There are 2 zebras." matches "2"). Yes/no answers still
    use the first word only, so "no, ... yes ..." cannot match both."""
    p = normalize(clean_prediction(pred))
    m = normalize(majority)
    if not m:
        return 0.0
    if m in {"yes", "no"}:
        return float(p.split()[:1] == [m])
    return float(f" {m} " in f" {p} ")
