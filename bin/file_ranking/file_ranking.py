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

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DATABASE = DATA_DIR / "database"


class FileRanking:
    """TF-IDF ranking of papers against a query, based on an inverted index."""

    def __init__(self):
        """
        Create an empty index.
        Attributes:
            tf: inverted index, word -> {paper_id: number of times the word appears in the paper}.
            doc_len: paper_id -> number of words of the paper after preprocessing.
            norms: paper_id -> norm of the TF-IDF vector of the paper (see generate_doc_normalization).
        """
        self.tf = {}
        self.doc_len = {}
        self.norms = {}


    def preprocessing(self, corpus):
        """
        Turn a text into the list of words used by the index.

        Tokenizes with NLTK, keeps only alphabetic tokens, lowercases them
        and removes the English stopwords. The same preprocessing must be
        applied to papers and queries, otherwise they are not comparable.

        Args:
            corpus: text to preprocess (an abstract or a query).

        Returns:
            list[str]: the words, in order and with repetitions.
        """
        tokens = word_tokenize(corpus)
        return [
            word.lower()
            for word in tokens
            if word.isalpha()
            and word.lower() not in stop_words
        ]


    def generate_tf(self, docs):
        """
        Add papers to the index.

        For each paper counts how many times every word appears in its
        abstract and stores the counts in self.tf and the number of words in
        self.doc_len. Papers already in the index are skipped, so the same
        paper received from two categories (cross-listing) is counted once.
        The norms are not updated: call generate_doc_normalization afterwards.

        Args:
            docs: list of papers (dict with at least "id" and "abstract"),
                as returned by ArxivClient.fetch_corspus.
        """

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
        """
        Inverse document frequency of a word: log(N / df).

        N is the number of papers in the index, df the number of papers that
        contain the word. Computed every time from the index, so it is always
        up to date after new papers are added.

        Args:
            word: a word already preprocessed.

        Returns:
            float: the idf, 0.0 if the word is not in the index.
        """

        if self.tf.get(word, -1) == -1:
            return 0.0
        return math.log(len(self.doc_len)/len(self.tf[word]))


    def generate_doc_normalization(self):
        """
        Compute the norm of the TF-IDF vector of every paper and store it in self.norms.

        norm(paper) = sqrt(sum over its words of (tf * idf)^2), with
        tf = count / doc_len. All the norms are computed in a single pass over
        the index. They depend on the idf, so they must be recomputed after
        papers are added (they become slightly outdated otherwise).
        """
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

        with open(DATABASE / 'idexes.json', 'w', encoding="utf-8") as f:
            json.dump({
                "tf": self.tf,
                "doc_len": self.doc_len,
                "norms": self.norms
            }, f)


    def load_indexes(self):
        """
        Load the index saved by generate_doc_normalization (idexes.json).

        After this call rank can be used directly, without downloading and
        preprocessing the papers again.
        """
        with open(DATABASE / 'idexes.json', 'r', encoding="utf-8") as f:
            data = json.load(f)

        self.tf = data["tf"]
        self.doc_len = data["doc_len"]
        self.norms = data["norms"]



    def rank(self, query, head=10):
        """
        Rank the papers by cosine similarity between their TF-IDF vector and the query.

        Only the papers that contain at least one query word with idf > 0 are
        scored, using the inverted index. Requires generate_doc_normalization
        to have been called after the last generate_tf.

        Args:
            query: text of the query, in natural language.
            head: maximum number of results to return.

        Returns:
            list[tuple[str, float]]: (paper_id, score) sorted from the most
            similar, score between 0 and 1. Empty list if no query word is
            useful (only stopwords, unknown words or words with idf 0).
        """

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
