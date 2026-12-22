"""Text normalisation used identically when training and when serving."""

import re

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_TAG = re.compile(r"<[^>]+>")


def clean(text):
    if not isinstance(text, str):
        return ""
    return _TAG.sub(" ", text).lower().strip()


def stem(token):
    """Strip plurals only: enough to match "headphones" with "headphone"."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ches", "shes", "sses", "xes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text):
    return [stem(t) for t in _TOKEN.findall(clean(text))]


def product_text(title, brand="", color="", bullets=""):
    """Text the neural models read, most informative fields first."""
    return " ".join(p.strip() for p in (title, brand, color, bullets) if isinstance(p, str) and p.strip())
