"""
LinguaTech AI — NLP mini applications
Author: Rumman Saqib

One command-line tool, several NLP pipelines:
  sentiment   VADER sentiment with NLTK (positive / neutral / negative + compound score)
  tokens      sentence and word tokenisation, stop-word removal, lemmatisation
  keywords    top keywords by frequency after cleaning
  entities    named entities with spaCy (PERSON, ORG, GPE, DATE, MONEY…)
  stats       word/sentence counts and Flesch reading ease
  all         everything above

Usage:
  python linguatech/analyze.py all "Rumman built a great NLP app in Rawalpindi last week!"
  python linguatech/analyze.py sentiment --file review.txt

Setup (once):
  pip install -r requirements.txt
  python -m nltk.downloader punkt punkt_tab stopwords wordnet vader_lexicon
  python -m spacy download en_core_web_sm
"""
import argparse
import re
import sys
from collections import Counter


def _nltk():
    import nltk  # noqa: F401
    from nltk.corpus import stopwords
    from nltk.sentiment import SentimentIntensityAnalyzer
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import sent_tokenize, word_tokenize
    return stopwords, SentimentIntensityAnalyzer, WordNetLemmatizer, sent_tokenize, word_tokenize


def sentiment(text):
    _, SIA, *_ = _nltk()
    scores = SIA().polarity_scores(text)
    c = scores["compound"]
    label = "positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral"
    return {"label": label, **scores}


def tokens(text):
    stopwords, _, Lemmatizer, sent_tokenize, word_tokenize = _nltk()
    stop = set(stopwords.words("english"))
    lem = Lemmatizer()
    sentences = sent_tokenize(text)
    words = [w for w in word_tokenize(text) if re.match(r"\w", w)]
    content = [lem.lemmatize(w.lower()) for w in words if w.lower() not in stop]
    return {"sentences": sentences, "words": words, "content_lemmas": content}


def keywords(text, top=10):
    content = tokens(text)["content_lemmas"]
    return Counter(w for w in content if len(w) > 2).most_common(top)


def entities(text):
    import spacy
    nlp = spacy.load("en_core_web_sm")
    return [(ent.text, ent.label_) for ent in nlp(text).ents]


def syllables(word):
    word = word.lower()
    groups = re.findall(r"[aeiouy]+", word)
    n = len(groups) - (1 if word.endswith("e") and len(groups) > 1 else 0)
    return max(1, n)


def stats(text):
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    words = re.findall(r"[A-Za-z']+", text)
    syl = sum(syllables(w) for w in words)
    n_s, n_w = max(1, len(sentences)), max(1, len(words))
    flesch = 206.835 - 1.015 * (n_w / n_s) - 84.6 * (syl / n_w)
    return {"characters": len(text), "words": len(words), "sentences": len(sentences),
            "avg_word_length": round(sum(map(len, words)) / n_w, 2), "flesch_reading_ease": round(flesch, 1)}


def main():
    ap = argparse.ArgumentParser(description="LinguaTech AI — NLP toolkit")
    ap.add_argument("task", choices=["sentiment", "tokens", "keywords", "entities", "stats", "all"])
    ap.add_argument("text", nargs="?", help="text to analyse (or use --file)")
    ap.add_argument("--file", help="read the text from a file")
    args = ap.parse_args()
    text = open(args.file, encoding="utf-8").read() if args.file else (args.text or sys.stdin.read())

    tasks = ["stats", "sentiment", "tokens", "keywords", "entities"] if args.task == "all" else [args.task]
    for t in tasks:
        print(f"\n== {t.upper()} ==")
        try:
            result = globals()[t](text)
        except (ImportError, OSError, LookupError) as e:
            print(f"  skipped: {e.__class__.__name__}: {str(e).splitlines()[0]}  (see setup in the file header)")
            continue
        if isinstance(result, dict):
            for k, v in result.items():
                print(f"  {k}: {v}")
        else:
            for item in result:
                print(f"  {item}")


if __name__ == "__main__":
    main()
