# LinguaTech AI — NLP Applications

**Live demo:** https://rummansaqib.github.io/linguatech-ai/  
**Tech:** Python · NLTK · spaCy

A set of NLP mini applications behind one command: sentiment analysis, tokenisation and lemmatisation, keyword extraction, named entities and readability statistics.

## Features

- Sentiment with NLTK's VADER (positive / neutral / negative + compound score)
- Sentence and word tokenisation, stop-word removal, WordNet lemmatisation
- Keyword extraction
- Named entities with spaCy (`en_core_web_sm`)
- Word counts and Flesch reading ease

## Run it

```bash
pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab stopwords wordnet vader_lexicon
python -m spacy download en_core_web_sm
python linguatech/analyze.py all "Your text here"
```

## Files

- `linguatech/analyze.py` — the toolkit
- `index.html` — browser version (its own sentiment lexicon and pattern-based entities, so it runs without Python)

---

Built by **Rumman Saqib** — AI / ML & automation engineer · [rummansaqib.com](https://rummansaqib.com) · [LinkedIn](https://www.linkedin.com/in/rumman-saqib)
