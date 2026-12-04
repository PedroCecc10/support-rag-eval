"""Turning text into words: lower case, stop words removed, a light suffix strip."""
import re

WORD = re.compile(r"[a-z0-9]+")

STOP = frozenset("""
a about after all am an and any are as at be been but by can could do does for from get got had has have
hello hi how i if in into is it its just me my no not of on once or our please so than that the their them
then there they this to too was we were what when where which who why will with would you your thanks thank
""".split())

SUFFIXES = ("ing", "ed", "es", "s")


def stem(word):
    """Very small stemmer: 'instalments' -> 'instalment', 'expired' -> 'expir'."""
    for suffix in SUFFIXES:
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def words(text):
    return [stem(w) for w in WORD.findall(text.lower()) if w not in STOP and len(w) > 1]


def doc_text(doc):
    """The text that gets indexed for a document: title first, then body."""
    return f"{doc['title']}\n{doc['text']}"
