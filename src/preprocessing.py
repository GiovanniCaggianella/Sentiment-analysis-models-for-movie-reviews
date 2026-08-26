import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer


# Negations are useful for sentiment, so they are not removed.
STOP_WORDS = set(ENGLISH_STOP_WORDS) - {"no", "nor", "not"}
STEMMER = PorterStemmer()


def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def preprocess_text(text):
    words = clean_text(text).split()
    useful_words = [word for word in words if word not in STOP_WORDS]
    return " ".join(STEMMER.stem(word) for word in useful_words)


def preprocess_dataset(dataframe):
    dataframe = dataframe.copy()
    dataframe["clean_review"] = dataframe["review"].apply(preprocess_text)
    print(f"  Preprocessed {len(dataframe)} reviews")
    return dataframe


def vectorize_texts(train_texts, test_texts, max_features=10000):
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
    )
    train_vectors = vectorizer.fit_transform(train_texts)
    test_vectors = vectorizer.transform(test_texts)
    print(f"  TF-IDF train shape: {train_vectors.shape}")
    print(f"  TF-IDF test shape:  {test_vectors.shape}")
    return train_vectors, test_vectors, vectorizer
