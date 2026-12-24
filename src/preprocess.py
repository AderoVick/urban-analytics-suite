"""Tokenize short English service descriptions without a corpus download."""
import re

from nltk.stem import PorterStemmer

TOKEN = re.compile(r"[A-Za-z]+")
ps = PorterStemmer()


def tokenize_stem(text: str) -> list[str]:
    return [ps.stem(t) for t in TOKEN.findall(text.lower())]
