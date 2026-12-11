import nltk
import json
import math

from nltk.corpus import stopwords
from nltk.text import TextCollection
from nltk.tokenize import word_tokenize
from pathlib import Path


nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

MOST_COMMON_WORD = 1000

VECTORS_JSON_PATH = Path(__file__).resolve().parent.parent / "data" / "vectors.json"



def preprocessing(corpus):
    tokens = word_tokenize(corpus)
    return [
        word.lower()
        for word in tokens
        if word.isalpha()
        and word.lower() not in stop_words
    ]


def generate_tf_idf(documents):
    # Preprocessing (eliminate unaccessary stopword and make everithing lowecase)
    processed = {}

    for name, document in documents.items():
        processed[name] = preprocessing(document)

    collection = TextCollection(processed.values())

    # Choose only the most common words in the file pasting out the words that will have less importance
    all_words = []
    for words in processed.values():
        all_words.extend(words)

    freq = nltk.FreqDist(all_words)
    vocabulary = [word for word, count in freq.most_common(MOST_COMMON_WORD)]


    # Generate the tf_idf vector for each file
    vectors = {}
    for name, words in processed.items():

        vectors[name] = [
            collection.tf_idf(term, words)
            for term in vocabulary
        ]

    # Save the vector in a file to avoid regenerate it everytime
    with open(VECTORS_JSON_PATH, "w") as f:
        json.dump({
                "idf": {term: collection.idf(term) for term in vocabulary}, 
                "vectors": vectors
            }, f)

    # Return the vectors
    return vectors


def cosine_similarity(vector_a, vector_b):
    dot_product = sum(x * y for x, y in zip(vector_a, vector_b))
    norm1 = math.sqrt(sum(x * x for x in vector_a))
    norm2 = math.sqrt(sum(y * y for y in vector_b))

    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)



def vectorize_query(query, idf):
    # Preprocess the query text
    processed = preprocessing(query)

    # if the are not valid word in process we create a custom array to avoid the /0
    if not processed:
        return [0.0] * len(idf)

    # Cacolate the tf_idf
    return [processed.count(term) / len(processed) * idf[term] for term in idf]



def rank(query):
    with open(VECTORS_JSON_PATH, "r",  encoding="utf-8") as f:
        vectors = json.load(f)

    # Vectorize the query
    query_vector = vectorize_query(query, vectors["idf"])

    # Creting the score against every other paper
    scores = [(name, cosine_similarity(query_vector, vec)) for name, vec in vectors["vectors"].items()]
    return sorted(scores, key=lambda x: x[1], reverse=True)
