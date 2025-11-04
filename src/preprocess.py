import re
import pandas as pd
from nltk.stem import PorterStemmer

TOKEN = re.compile(r"[A-Za-z]+")
ps = PorterStemmer()

def tokenize_stem(text: str):
    return [ps.stem(t) for t in TOKEN.findall(text.lower())]
