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



VECTORS_JSON_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "vectors.json"



class FileRanking:

    def __init__(self, vectors_json_path=VECTORS_JSON_PATH):
        self.vectors_json_path = vectors_json_path
        self.tf = {}
        self.doc_len = {}
        self.norms = {}


    def preprocessing(self, corpus):
        tokens = word_tokenize(corpus)
        return [
            word.lower()
            for word in tokens
            if word.isalpha()
            and word.lower() not in stop_words
        ]


    def generate_tf(self, docs):

        for paper in docs:

            # If already present skip
            if paper['id'] in self.doc_len:
                continue

            # Generate the TF
            key = paper['id']
            entry = self.preprocessing(paper['abstract'])

            for token in entry:
                self.tf.setdefault(token, {})
                self.tf[token][key] = self.tf[token].get(key, 0) + 1
            self.doc_len[key] = len(entry)


    def generate_word_idf(self, word):

        if self.tf.get(word, -1) == -1:
            return 0.0
        return math.log(len(self.doc_len)/len(self.tf[word]))


    def generate_doc_normalization(self):
        sums = {}

        # Generate all the sum for the normalization of all the file in one go with a complexity O(P) instead of O(DxP)
        for word, bucket in self.tf.items():
            idf = self.generate_word_idf(word)
            for doc_id, counting in bucket.items():
                tf = counting / self.doc_len[doc_id]
                sums[doc_id] = sums.get(doc_id, 0) + ((tf * idf) ** 2)

        # Generate the normalization of each file
        for doc_id, s in sums.items():
            self.norms[doc_id] =  math.sqrt(s) 
 


    def generate_tf_idf_perDoc(self, documents):
        # Preprocessing (eliminate unaccessary stopword and make everithing lowecase)
        processed = {}

        for name, document in documents.items():
            processed[name] = self.preprocessing(document)

        collection = TextCollection(processed.values())

        # Choose only the most common words in the file pasting out the words that will have less importance
        all_words = []
        for words in processed.values():
            all_words.extend(words)

        freq = nltk.FreqDist(all_words)
        vocabulary = [word for word, count in freq.most_common(self.most_common_word)]


        # Generate the tf_idf vector for each file
        vectors = {}
        for name, words in processed.items():

            vectors[name] = [
                collection.tf_idf(term, words)
                for term in vocabulary
            ]

        # Save the vector in a file to avoid regenerate it everytime
        with open(self.vectors_json_path, "w") as f:
            json.dump({
                    "idf": {term: collection.idf(term) for term in vocabulary},
                    "vectors": vectors
                }, f)

        # Return the vectors
        return vectors


    @staticmethod
    def cosine_similarity(vector_a, vector_b):
        dot_product = sum(x * y for x, y in zip(vector_a, vector_b))
        norm1 = math.sqrt(sum(x * x for x in vector_a))
        norm2 = math.sqrt(sum(y * y for y in vector_b))

        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot_product / (norm1 * norm2)



    def vectorize_query(self, query, idf):
        # Preprocess the query text
        processed = self.preprocessing(query)

        # if the are not valid word in process we create a custom array to avoid the /0
        if not processed:
            return [0.0] * len(idf)

        # Cacolate the tf_idf
        return [processed.count(term) / len(processed) * idf[term] for term in idf]



    def rank(self, query):
        with open(self.vectors_json_path, "r",  encoding="utf-8") as f:
            vectors = json.load(f)

        # Vectorize the query
        query_vector = self.vectorize_query(query, vectors["idf"])

        # Creting the score against every other paper
        scores = [(name, self.cosine_similarity(query_vector, vec)) for name, vec in vectors["vectors"].items()]
        return sorted(scores, key=lambda x: x[1], reverse=True)
