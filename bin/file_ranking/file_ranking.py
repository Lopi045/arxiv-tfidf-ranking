import nltk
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



    def rank(self, query, head=10):

        # Preprocessing of the query
        processed = self.preprocessing(query)

        # Tf of the query
        query_tf = {}
        for word in processed:
            query_tf[word] = query_tf.get(word, 0) + 1

        # Normalization of the query
        query_norm = 0
        query_weight = {}
        for word, counting in query_tf.items():
            if len(processed) == 0:
                break

            query_weight[word] = (query_tf[word] / len(processed)) * self.generate_word_idf(word)
            query_norm += query_weight[word] ** 2
        query_norm = math.sqrt(query_norm)

        # Generate the scores
        scores = {}
        for word, weight in query_weight.items():
            if self.tf.get(word, -1) == -1 or weight == 0:
                continue
            for doc_id, counting in self.tf[word].items():
                scores[doc_id] = scores.get(doc_id, 0) + (weight * (counting / self.doc_len[doc_id]) * self.generate_word_idf(word))

        for doc_id, score in scores.items():
            scores[doc_id] = score / (self.norms[doc_id] * query_norm)

        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:head]
