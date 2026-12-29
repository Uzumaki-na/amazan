"""Small numeric ESCI regression trees. No training library or pickle at inference."""

import json
import re
from functools import lru_cache
from pathlib import Path

from core.lexical import title_match

MODEL = Path(__file__).with_name("title_trees.json")


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold())


def features(query, title):
    needle, words = tokens(query), tokens(title)
    q, t = set(needle), set(words)
    digits = {w for w in q if any(c.isdigit() for c in w)}

    def coverage(keys, target):
        return len(keys.intersection(target)) / max(1, len(keys))

    def grams(parts):
        text = " ".join(parts)
        return {text[i : i + 3] for i in range(len(text) - 2)}

    def stem(keys):
        return {k.removesuffix("s") if len(k) > 3 else k for k in keys}

    return [
        len(q),
        len(words),
        title_match(query, title),
        coverage(q, t),
        coverage(t, q),
        coverage(q, words[:5]),
        coverage(q, words[:10]),
        coverage(stem(q), stem(t)),
        len(digits),
        coverage(digits, t),
        coverage(grams(needle), grams(words)),
        sum(w in t for w in needle),
        int(bool(needle) and needle[-1] in t),
        int(bool(needle) and needle[0] in t),
        int("for" in t and "for" not in q),
        int("compatible" in t and "compatible" not in q),
    ]


@lru_cache(maxsize=1)
def load():
    return json.loads(MODEL.read_text(encoding="utf8"))


def predict(values, model):
    score = model["base"]
    for tree in model["trees"]:
        i = 0
        while len(tree[i]) > 1:
            feature, threshold, left, right = tree[i]
            i = left if values[feature] <= threshold else right
        score += tree[i][0]
    return score


def score_title(query, title):
    return predict(features(query, title), load())
