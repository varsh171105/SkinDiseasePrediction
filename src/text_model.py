"""Workflow, text branch: Text Preprocessing -> TF-IDF + classifier -> text feature vector.

Same recipe as the project's first text notebook (lowercase, clean, stop words, WordNet
lemmas, 1-2 gram TF-IDF, balanced logistic regression) with two corrections:
  * negations are kept. Removing "no"/"not" turned "initial_hypothesis_not_cancer" into
    "initial hypothesis cancer", the opposite finding;
  * TF-IDF is fitted inside each training fold, not on the whole corpus.
"""
import re
from functools import lru_cache

import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from . import config as C, image_model  # noqa: F401  (image_model sets the CA bundle)

NEGATIONS = {"no", "not", "nor", "without", "never", "denies"}


@lru_cache(maxsize=1)
def _tools():
    for name, where in [("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet.zip")]:
        try:
            nltk.data.find(where)
        except LookupError:
            nltk.download(name, quiet=True)
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    return set(stopwords.words("english")) - NEGATIONS, WordNetLemmatizer()


@lru_cache(maxsize=50_000)
def _lemma(word):
    # Coded findings such as cancer_history_no are single tokens and stay whole.
    return word if "_" in word else _tools()[1].lemmatize(word)


def clean(text):
    stop, _ = _tools()
    text = re.sub(r"[^a-z0-9_\s]", " ", str(text).lower())
    return " ".join(_lemma(w) for w in text.split() if w not in stop and len(w) > 1)


def inputs(df, profile="leak_free"):
    return df[C.PROFILES[profile]["text"]].agg(" ".join, axis=1).map(clean)


def build():
    return make_pipeline(
        TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), max_features=5000,
                        sublinear_tf=True),
        LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced", random_state=C.SEED))
