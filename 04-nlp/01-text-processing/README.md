<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# NLP & Text Processing

> **Author:** Kelavath Balaji Naik

<div align="center">

![NLP](https://img.shields.io/badge/Module-NLP-orange)
![Level](https://img.shields.io/badge/Level-Intermediate-yellow)
![Time](https://img.shields.io/badge/Time-2%20weeks-blue)

**Master Natural Language Processing fundamentals**

</div>

---

## 📚 Learning Objectives

By the end of this module, you will:
- Understand text preprocessing techniques
- Apply tokenization, stemming, and lemmatization
- Create text representations (BoW, TF-IDF, embeddings)
- Build text classification models
- Implement sentiment analysis

---

## � Text Preprocessing Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    COMPLETE TEXT PREPROCESSING PIPELINE                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   RAW TEXT                                                                  │
│   ────────                                                                  │
│   "The QUICK Brown Foxes are JUMPING!!! Over the lazy dogs... #NLP @2024"  │
│                                          │                                  │
│                                          ▼                                  │
│   ┌─────────────────────────────────────────────────────────────────┐      │
│   │  1. LOWERCASING                                                 │      │
│   │     Convert all text to lowercase                               │      │
│   └─────────────────────────────────────────────────────────────────┘      │
│                                          │                                  │
│   "the quick brown foxes are jumping!!! over the lazy dogs... #nlp @2024"  │
│                                          │                                  │
│                                          ▼                                  │
│   ┌─────────────────────────────────────────────────────────────────┐      │
│   │  2. REMOVE NOISE                                                │      │
│   │     - Special characters (!!! ... # @)                          │      │
│   │     - Numbers (optional)                                        │      │
│   │     - URLs, emails, HTML tags                                   │      │
│   └─────────────────────────────────────────────────────────────────┘      │
│                                          │                                  │
│   "the quick brown foxes are jumping over the lazy dogs nlp"               │
│                                          │                                  │
│                                          ▼                                  │
│   ┌─────────────────────────────────────────────────────────────────┐      │
│   │  3. TOKENIZATION                                                │      │
│   │     Split text into individual tokens (words)                   │      │
│   └─────────────────────────────────────────────────────────────────┘      │
│                                          │                                  │
│   ["the", "quick", "brown", "foxes", "are", "jumping", "over",             │
│    "the", "lazy", "dogs", "nlp"]                                           │
│                                          │                                  │
│                                          ▼                                  │
│   ┌─────────────────────────────────────────────────────────────────┐      │
│   │  4. STOPWORD REMOVAL                                            │      │
│   │     Remove common words (the, is, are, over, etc.)              │      │
│   └─────────────────────────────────────────────────────────────────┘      │
│                                          │                                  │
│   ["quick", "brown", "foxes", "jumping", "lazy", "dogs", "nlp"]            │
│                                          │                                  │
│                                          ▼                                  │
│   ┌─────────────────────────────────────────────────────────────────┐      │
│   │  5. NORMALIZATION (Stemming OR Lemmatization)                   │      │
│   └─────────────────────────────────────────────────────────────────┘      │
│                            │                           │                    │
│                   ┌────────┴────────┐         ┌───────┴────────┐           │
│                   ▼                 ▼         ▼                ▼           │
│              STEMMING          LEMMATIZATION                               │
│              (rule-based)      (dictionary)                                │
│              ────────────      ─────────────                               │
│              foxes → fox       foxes → fox                                 │
│              jumping → jump    jumping → jump                              │
│              dogs → dog        dogs → dog                                  │
│              lazi → lazi ❌    lazy → lazy ✓                               │
│                                                                             │
│   FINAL: ["quick", "brown", "fox", "jump", "lazy", "dog", "nlp"]           │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📝 Tokenization Types Comparison

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       TOKENIZATION METHODS COMPARED                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Input: "unhappiness"                                                       │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  1. WORD-LEVEL TOKENIZATION                                         │   │
│  │     Splits on whitespace/punctuation                                │   │
│  │                                                                      │   │
│  │     "unhappiness" → ["unhappiness"]                                 │   │
│  │                                                                      │   │
│  │     ✓ Simple and intuitive                                          │   │
│  │     ✗ Large vocabulary (100K+ words)                                │   │
│  │     ✗ OOV (Out-of-Vocabulary) problem                               │   │
│  │     ✗ Cannot handle misspellings                                    │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  2. CHARACTER-LEVEL TOKENIZATION                                    │   │
│  │     Each character is a token                                       │   │
│  │                                                                      │   │
│  │     "unhappiness" → ['u','n','h','a','p','p','i','n','e','s','s']   │   │
│  │                                                                      │   │
│  │     ✓ Tiny vocabulary (~100 chars)                                  │   │
│  │     ✓ No OOV problem                                                │   │
│  │     ✗ Very long sequences                                           │   │
│  │     ✗ Loses word-level meaning                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  3. SUBWORD TOKENIZATION (BPE/WordPiece/Unigram)                   │   │
│  │     Balance between word and character level                        │   │
│  │                                                                      │   │
│  │     "unhappiness" → ["un", "happiness"] (BPE)                       │   │
│  │                   → ["un", "##happiness"] (WordPiece)               │   │
│  │                   → ["▁un", "happi", "ness"] (SentencePiece)        │   │
│  │                                                                      │   │
│  │     ✓ Balanced vocabulary (30K-50K)                                 │   │
│  │     ✓ Handles rare/unseen words                                     │   │
│  │     ✓ Captures morphology (un-, -ness, -ing)                        │   │
│  │     ✓ Used by BERT, GPT, LLaMA, etc.                               │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  BPE (BYTE PAIR ENCODING) ALGORITHM:                                       │
│  ────────────────────────────────────                                      │
│                                                                             │
│  Initial: Start with character-level vocabulary                            │
│                                                                             │
│  Corpus: "low lower lowest"                                                │
│                                                                             │
│  Step 1: ['l','o','w',' ','l','o','w','e','r',' ','l','o','w','e','s','t'] │
│                                                                             │
│  Step 2: Find most frequent pair → ('l','o') appears 3 times               │
│          Merge: 'lo' becomes a token                                       │
│                                                                             │
│  Step 3: Find next most frequent → ('lo','w') appears 3 times              │
│          Merge: 'low' becomes a token                                      │
│                                                                             │
│  Step 4: Continue until vocabulary size reached...                         │
│                                                                             │
│  Final vocabulary: ['l','o','w','e','r','s','t','lo','low','er','est',...] │
│                                                                             │
│  "lowest" → ["low", "est"]  (2 tokens instead of 6 characters!)           │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🛑 Stopwords and Normalization

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STOPWORDS: Words to Remove                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Common English Stopwords:                                                 │
│  ─────────────────────────                                                 │
│                                                                             │
│    Articles:    a, an, the                                                 │
│    Pronouns:    i, you, he, she, it, we, they, me, him, her                │
│    Prepositions: in, on, at, to, for, of, with, by, from                   │
│    Conjunctions: and, or, but, if, while, because                          │
│    Auxiliaries:  is, are, was, were, be, been, being, have, has, had       │
│    Others:       this, that, these, those, what, which, who, whom          │
│                                                                             │
│  Example:                                                                  │
│  ─────────                                                                 │
│    Original: "The movie was not very good but I liked the acting"          │
│                ↓                                                           │
│    Removed:  "movie good liked acting"                                     │
│                                                                             │
│  ⚠️  Caution: "not" is a stopword but changes meaning!                     │
│     Consider domain-specific stopword lists                                │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│              STEMMING vs LEMMATIZATION                                     │
│                                                                             │
├────────────────────────────────┬────────────────────────────────────────────┤
│          STEMMING              │           LEMMATIZATION                    │
├────────────────────────────────┼────────────────────────────────────────────┤
│  Rule-based (suffix removal)   │  Dictionary-based (morphological)         │
│                                │                                            │
│  running  → runn               │  running  → run ✓                         │
│  better   → better             │  better   → good ✓                        │
│  studies  → studi              │  studies  → study ✓                       │
│  flies    → fli                │  flies    → fly ✓                         │
│  caring   → car ❌ (wrong!)    │  caring   → care ✓                        │
│                                │                                            │
│  ✓ Fast                        │  ✓ Accurate                               │
│  ✓ Simple                      │  ✓ Real words                             │
│  ✗ Over-stems                  │  ✗ Slower                                 │
│  ✗ Non-words                   │  ✗ Needs POS tags                         │
│                                │                                            │
│  Use: Search engines           │  Use: Text understanding                  │
│       Information retrieval    │       Question answering                  │
└────────────────────────────────┴────────────────────────────────────────────┘
│                                                                             │
│  Popular Stemmers:                                                         │
│    • Porter Stemmer (most common)                                          │
│    • Snowball Stemmer (improved Porter)                                    │
│    • Lancaster Stemmer (aggressive)                                        │
│                                                                             │
│  Lemmatizers:                                                              │
│    • WordNet Lemmatizer (NLTK)                                             │
│    • spaCy Lemmatizer                                                      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Bag of Words and TF-IDF

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    BAG OF WORDS (BoW) REPRESENTATION                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Documents:                                                                │
│    D1: "I love machine learning"                                           │
│    D2: "I love deep learning"                                              │
│    D3: "Deep learning is part of machine learning"                         │
│                                                                             │
│  Step 1: Build vocabulary (unique words)                                   │
│  ────────────────────────────────────────                                  │
│    Vocabulary = [I, love, machine, learning, deep, is, part, of]           │
│    Index:        0   1      2         3       4    5    6    7             │
│                                                                             │
│  Step 2: Create count vectors                                              │
│  ────────────────────────────────                                          │
│                                                                             │
│           │  I │love│mach│learn│deep│ is │part│ of │                       │
│    ───────┼────┼────┼────┼─────┼────┼────┼────┼────┤                       │
│    D1     │  1 │  1 │  1 │  1  │  0 │  0 │  0 │  0 │  → [1,1,1,1,0,0,0,0]  │
│    D2     │  1 │  1 │  0 │  1  │  1 │  0 │  0 │  0 │  → [1,1,0,1,1,0,0,0]  │
│    D3     │  0 │  0 │  1 │  2  │  1 │  1 │  1 │  1 │  → [0,0,1,2,1,1,1,1]  │
│                                                                             │
│  Properties:                                                               │
│    ✓ Simple and interpretable                                              │
│    ✗ Loses word order ("dog bites man" = "man bites dog")                 │
│    ✗ High dimensionality (vocabulary size)                                 │
│    ✗ Sparse vectors (mostly zeros)                                         │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                    TF-IDF (Term Frequency - Inverse Document Frequency)     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Intuition: Rare words in a document are more important than common words  │
│                                                                             │
│  ┌────────────────────────────────────────────────────────────────────┐    │
│  │                                                                     │    │
│  │   TF-IDF(t, d) = TF(t, d) × IDF(t)                                 │    │
│  │                                                                     │    │
│  │   Where:                                                            │    │
│  │     TF(t, d)  = frequency of term t in document d                  │    │
│  │                 (or normalized: count / total words)                │    │
│  │                                                                     │    │
│  │     IDF(t)    = log(N / df(t))                                     │    │
│  │                 N = total documents                                 │    │
│  │                 df(t) = documents containing term t                 │    │
│  │                                                                     │    │
│  └────────────────────────────────────────────────────────────────────┘    │
│                                                                             │
│  Example Calculation:                                                      │
│  ────────────────────                                                      │
│                                                                             │
│    Word "learning" in D1:                                                  │
│      TF = 1/4 = 0.25  (1 occurrence / 4 words)                            │
│      IDF = log(3/3) = 0  (appears in all 3 docs → not discriminative!)    │
│      TF-IDF = 0.25 × 0 = 0                                                │
│                                                                             │
│    Word "machine" in D1:                                                   │
│      TF = 1/4 = 0.25                                                       │
│      IDF = log(3/2) = 0.41  (appears in 2 of 3 docs)                      │
│      TF-IDF = 0.25 × 0.41 = 0.10                                          │
│                                                                             │
│    Word "machine" in D3:                                                   │
│      TF = 1/8 = 0.125                                                      │
│      IDF = log(3/2) = 0.41                                                 │
│      TF-IDF = 0.125 × 0.41 = 0.05                                         │
│                                                                             │
│  Key insight: Common words (the, is, learning) → low TF-IDF               │
│               Distinctive words → high TF-IDF                              │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🧹 Text Cleaning Workflow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    PRACTICAL TEXT CLEANING WORKFLOW                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Raw Input: "<p>Check out https://example.com!!! 😀 Contact: bob@email.com │
│              The price is $99.99 for 2 items. #sale #discount</p>"         │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ Step 1: REMOVE HTML TAGS                                            │   │
│  │         <p>...</p> → ...                                            │   │
│  │         BeautifulSoup or regex: re.sub(r'<[^>]+>', '', text)        │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│  Result: "Check out https://example.com!!! 😀 Contact: bob@email.com       │
│           The price is $99.99 for 2 items. #sale #discount"                │
│                                          │                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ Step 2: REMOVE/REPLACE URLs                                         │   │
│  │         re.sub(r'https?://\S+', '', text)                           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│  Result: "Check out  !!! 😀 Contact: bob@email.com                         │
│           The price is $99.99 for 2 items. #sale #discount"                │
│                                          │                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ Step 3: REMOVE/REPLACE EMAILS                                       │   │
│  │         re.sub(r'\S+@\S+', '', text)                                │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│  Result: "Check out  !!! 😀 Contact:                                       │
│           The price is $99.99 for 2 items. #sale #discount"                │
│                                          │                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ Step 4: HANDLE EMOJIS/EMOTICONS                                     │   │
│  │         Remove: re.sub(r'[^\x00-\x7F]+', '', text)                  │   │
│  │         Or convert: 😀 → "happy face"                               │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│  Result: "Check out  !!! Contact:                                          │
│           The price is $99.99 for 2 items. #sale #discount"                │
│                                          │                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ Step 5: HANDLE SPECIAL PATTERNS                                     │   │
│  │         - Prices: $99.99 → "price" or keep                         │   │
│  │         - Numbers: normalize or remove                              │   │
│  │         - Hashtags: #sale → "sale" or keep                         │   │
│  │         - Mentions: @user → remove or replace                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│  Result: "Check out Contact The price is for items sale discount"          │
│                                          │                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ Step 6: NORMALIZE WHITESPACE                                        │   │
│  │         Multiple spaces → single space                              │   │
│  │         re.sub(r'\s+', ' ', text).strip()                          │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│  Result: "Check out Contact The price is for items sale discount"          │
│                                          │                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ Step 7: APPLY NLP PIPELINE                                          │   │
│  │         Lowercase → Tokenize → Stopwords → Lemmatize                │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│  Final: ["check", "contact", "price", "item", "sale", "discount"]          │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## �📖 Topics Covered

### 1. Text Preprocessing

```python
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Download required data
nltk.download(['punkt', 'stopwords', 'wordnet'])

text = "The quick brown foxes are jumping over the lazy dogs!"

# 1. Lowercase
text_lower = text.lower()

# 2. Remove punctuation
text_clean = re.sub(r'[^\w\s]', '', text_lower)

# 3. Tokenization
tokens = word_tokenize(text_clean)
# ['the', 'quick', 'brown', 'foxes', 'are', 'jumping', 'over', 'the', 'lazy', 'dogs']

# 4. Remove stopwords
stop_words = set(stopwords.words('english'))
tokens_filtered = [w for w in tokens if w not in stop_words]
# ['quick', 'brown', 'foxes', 'jumping', 'lazy', 'dogs']

# 5. Stemming (aggressive, rule-based)
stemmer = PorterStemmer()
stems = [stemmer.stem(w) for w in tokens_filtered]
# ['quick', 'brown', 'fox', 'jump', 'lazi', 'dog']

# 6. Lemmatization (dictionary-based, preserves meaning)
lemmatizer = WordNetLemmatizer()
lemmas = [lemmatizer.lemmatize(w) for w in tokens_filtered]
# ['quick', 'brown', 'fox', 'jumping', 'lazy', 'dog']
```

### 2. Text Representation

#### Bag of Words (BoW)
```python
from sklearn.feature_extraction.text import CountVectorizer

documents = [
    "I love machine learning",
    "I love deep learning",
    "Deep learning is part of machine learning"
]

# Create BoW representation
vectorizer = CountVectorizer()
bow_matrix = vectorizer.fit_transform(documents)

print(vectorizer.get_feature_names_out())
# ['deep', 'is', 'learning', 'love', 'machine', 'of', 'part']

print(bow_matrix.toarray())
# [[0, 0, 1, 1, 1, 0, 0],
#  [1, 0, 1, 1, 0, 0, 0],
#  [1, 1, 2, 0, 1, 1, 1]]
```

#### TF-IDF
```python
from sklearn.feature_extraction.text import TfidfVectorizer

# TF-IDF: Term Frequency * Inverse Document Frequency
tfidf_vectorizer = TfidfVectorizer()
tfidf_matrix = tfidf_vectorizer.fit_transform(documents)

# Shows importance of words (rare words get higher scores)
print(tfidf_matrix.toarray())
```

#### Word Embeddings
```python
from gensim.models import Word2Vec
import numpy as np

# Training data (list of tokenized sentences)
sentences = [
    ['machine', 'learning', 'is', 'great'],
    ['deep', 'learning', 'is', 'subset', 'of', 'machine', 'learning'],
    ['nlp', 'uses', 'machine', 'learning']
]

# Train Word2Vec model
model = Word2Vec(sentences, vector_size=50, window=3, min_count=1, epochs=100)

# Get word vector
vector = model.wv['machine']

# Find similar words
similar = model.wv.most_similar('learning', topn=3)
print(similar)
# [('machine', 0.98), ('deep', 0.95), ...]
```

### 3. Text Classification

```python
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

# Sample dataset
texts = [
    "I love this product, amazing!",
    "Terrible experience, waste of money",
    "Great quality and fast shipping",
    "Worst purchase ever, broken on arrival",
    "Highly recommend, exceeded expectations",
    "Never buying again, very disappointed"
]
labels = [1, 0, 1, 0, 1, 0]  # 1=positive, 0=negative

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.3, random_state=42
)

# Create pipeline
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2))),
    ('clf', LogisticRegression())
])

# Train
pipeline.fit(X_train, y_train)

# Predict
y_pred = pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

# Classify new text
new_text = ["This is absolutely fantastic!"]
prediction = pipeline.predict(new_text)
print(f"Prediction: {'Positive' if prediction[0] == 1 else 'Negative'}")
```

### 4. Named Entity Recognition (NER)

```python
import spacy

# Load pre-trained model
nlp = spacy.load("en_core_web_sm")

text = "Apple Inc. was founded by Steve Jobs in Cupertino, California in 1976."

# Process text
doc = nlp(text)

# Extract entities
for ent in doc.ents:
    print(f"{ent.text:20} {ent.label_:10} ({spacy.explain(ent.label_)})")

# Output:
# Apple Inc.           ORG        (Companies, agencies, institutions)
# Steve Jobs           PERSON     (People, including fictional)
# Cupertino            GPE        (Countries, cities, states)
# California           GPE        (Countries, cities, states)
# 1976                 DATE       (Absolute or relative dates)
```

### 5. Sentiment Analysis with Transformers

```python
from transformers import pipeline

# Load sentiment analysis pipeline
sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

# Analyze sentiment
texts = [
    "I absolutely love this new feature!",
    "This is the worst experience I've ever had.",
    "The product is okay, nothing special."
]

results = sentiment_analyzer(texts)
for text, result in zip(texts, results):
    print(f"Text: {text}")
    print(f"Sentiment: {result['label']} (confidence: {result['score']:.2f})")
    print()
```

---

## 🛠️ Hands-On Exercises

### Exercise 1: Build a Spam Classifier
Build a spam email classifier using TF-IDF and Naive Bayes.

### Exercise 2: Entity Extraction
Extract all person names and organizations from a news article.

### Exercise 3: Review Analyzer
Create a product review sentiment analyzer with confidence scores.

---

## 📓 Notebooks

- `01-text-preprocessing.ipynb` - Text cleaning pipeline
- `02-text-representations.ipynb` - BoW, TF-IDF, embeddings
- `03-text-classification.ipynb` - Building classifiers
- `04-ner-extraction.ipynb` - Named entity recognition
- `05-sentiment-analysis.ipynb` - Sentiment with transformers

---

## 📚 Resources

- [NLTK Book](https://www.nltk.org/book/)
- [spaCy Documentation](https://spacy.io/usage)
- [Hugging Face NLP Course](https://huggingface.co/learn/nlp-course)
- [Stanford NLP Lectures](https://web.stanford.edu/class/cs224n/)

---

**Next Module:** [Transformer Architecture →](../02-transformers-intro/)
