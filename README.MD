# INDEXING BY TF–IDF AND COSINE SIMILARITY FOR arXiv

## Introduction

This project's goal is to have a search engine on arXiv using the NLP technique of TF–IDF and cosine similarity, specifically on the following categories: NLP, computer vision, robotics and machine learning. The idea is that, given a query string, it will return a formatted JSON with the metadata of the top search results, with also the link to the page of the paper.

## Limitations

There are some known limitations given by arXiv and the dimension of the data, starting from the arXiv API that returns max 10 000 results per query, so the search works only on the last 40 000 papers minus the duplicates across the different categories. Another limitation is the data size: given that the idea of the project is to be functioning on GitHub Pages (https://lopi045.github.io/arxiv-tfidf-ranking/), I can't store data that are bigger than [100 MB via GitHub](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github), so instead of indexing all the content of the papers it **indexes only the abstracts of the papers**.

## Project structure

All the code files are in the folder `bin`.
The project is structured in 2 main packages:

- `arxiv_client`: it has all the logic connected to the retrieval of the information from the arXiv API
- `file_ranking`: it contains all the NLP process to calculate the TF-IDF and cosine similarity

and a main file that is the runnable one if you intend to download the project and run it locally. In that case remember to download all the necessary dependencies with the following command:

```bash
pip install -r requirements.txt
```


## How it works

The approach taken to solve this problem is the **inverted index** algorithm where, instead of checking every file vector each time the software receives a query, it will check only the papers that contain that set of words. Instead of computing the cosine similarity for each paper, this reduces the complexity from $O(N)$, where $N$ is the total number of papers that I'm considering, to just $O\left(\sum_{t \in q} \text{df}(t)\right)$, that is the number of papers that contain the words of the query $q$. This approach also gives the possibility to reduce the memory usage, given that I'm not precalculating a vector for each file with the dimension of a dictionary, giving so also the possibility to use all the words in every file instead of taking only a fixed number of the most used words, resulting in more precise results.

### Preprocessing

Every corpus (documents and query) is preprocessed starting from the tokenization (to be able later to generate the TF and IDF values). From there all tokens are lowercased and English stop words are removed, given that they don't provide any useful information in this type of pipeline.
It's possibile to view other tesst with other type of prepocessing on the file [Evaluation and error analysis](documentation/Evaluation.md), for more realistic result you can see some manual tesst with some comment about the result on [the apposite section](documentation/Manual_tests.md)

### From the term-document matrix to the inverted index

As discussed before, I chose to use the inverted index approach instead of a more theoretical term-document approach. This decision came from the fact that using the term-document approach I would end up with a table with mostly zeros, so a huge amount of data that doesn't have any meaning during the processing. At the present moment, while I'm testing the software, it would have meant a matrix of ~63 000 vocabulary words with ~35 800 papers in total, creating a matrix of ~2.3 billion values, while with the inverted index I'm saving only ~3.4 million values.
In the end, in my project I'm saving the raw frequency of each word in each paper, the length of each paper abstract, and the normalization values for each paper, and from these values I'm able to calculate every parameter necessary for the cosine similarity.

### Formulas and comparison with a more common term-document matrix

- $\text{tf}(t, d) = \dfrac{\text{count}(t, d)}{\text{len}(d)}$ ($t$ = term, $d$ = document, $\text{count}(t, d)$ = how many times $t$ appears in $d$)
- $\text{idf}(t) = \log\dfrac{N}{\text{df}(t)}$ ($N$ = number of papers, $\text{df}(t)$ = papers containing the term $t$)
- $\text{weight}(t, d) = \text{tf}(t, d) \cdot \text{idf}(t)$
- $\lVert d \rVert = \sqrt{\sum_{t \in d} \text{weight}(t, d)^2}$ (norm of the document, precomputed and saved for every paper)
- $\cos(q, d) = \dfrac{q \cdot d}{\lVert q \rVert \, \lVert d \rVert}$

The difference with the term-document matrix is in the dot product $q \cdot d$. With the matrix every document is a vector as long as the whole vocabulary $V$, so the sum goes over all the terms:

$$q \cdot d = \sum_{t \in V} \text{weight}(t, q) \cdot \text{weight}(t, d)$$

but $\text{weight}(t, q) = 0$ for every term that is not in the query and $\text{weight}(t, d) = 0$ for every term that is not in the document, so only the terms that are in both give a contribution:

$$q \cdot d = \sum_{t \in q \cap d} \text{weight}(t, q) \cdot \text{weight}(t, d)$$

With the inverted index these terms are found directly: for each word of the query the index lists only the papers that contain it, and a paper that is never reached has score 0 without computing it.

This gives me the disadvantage to compute the IDF on the fly from $N$ and $\text{df}$ instead of computing it once and storing it, but it also gives me the bigger advantage of precomputing all the document normalizations once instead of recomputing them every time.

### Saved information

To avoid generating every time the TF, the norms of the docs and the length of the paper abstracts are saveed in different .json files, together with the metadata of each paper, and in a separate file the id and date of the last paper published on arXiv. This last file is used to check when a new paper is published and so when i have to regenerate the files.

- `papers.json`: metadata and raw abstracts, used to build the results and to
  rebuild the index without downloading again
- `idexes.json`: raw counts (`tf`), document lengths (`doc_len`) and norms
- `last.json`: the most recent paper seen

---

[<sub><i>Thank you to arXiv for use of its open access interoperability.</i></sub>](https://info.arxiv.org/help/api/index.html)
