import json
import os
import random

from file_ranking import FileRanking
from arxiv_client import ArxivClient
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATABASE = DATA_DIR / "database"


def crete_tf(fr, arxivC):
    all_papers = {}
    for category in arxivC.CATEGORIES:
        # arXiv give the possibility to retrive only the 10 000 documents via api so for each of the 4 category i will end up with 40 000 doc
        for i in range(5):
            papers = arxivC.fetch_corspus(start=i*2000, max_result=2000, searchable_categories=[category])
            all_papers.update({paper['id']: paper for paper in papers})
            fr.generate_tf(papers)

    with open(DATABASE / 'papers.json', 'w', encoding="utf-8") as f:
        json.dump(all_papers, f)
    
    fr.generate_doc_normalization()

    with open(DATABASE / 'idexes.json', 'w', encoding="utf-8") as f:
        json.dump({
            "tf": fr.tf,
            "doc_len": fr.doc_len,
            "norms": fr.norms
        }, f)


def search(fr, papers, query, head=10):
    """
    Rank the papers against a query and build the response with their metadata.

    Args:
        fr: FileRanking with the index already built or loaded.
        papers: paper_id -> paper dict, as saved in papers.json.
        query: text of the query, in natural language.
        head: maximum number of results.

    Returns:
        dict: {"query": ..., "results": [...]}, one result per paper, from the most similar.
    """
    results = []
    for paper_id, score in fr.rank(query, head):
        paper = papers[paper_id]
        results.append({
            "id": paper_id,
            "version": paper["version"],
            "score": score,
            "title": " ".join(paper["title"].split()),
            "authors": paper["authors"],
            "published": paper["published"],
            "label": paper["label"],
            "abstract": " ".join(paper["abstract"].split()),
            "link": f"https://arxiv.org/abs/{paper_id}",
            "pdf": f"https://arxiv.org/pdf/{paper_id}",
        })

    return {"query": query, "results": results}



if __name__ == "__main__":

    fr = FileRanking()
    arxivC = ArxivClient()

    # If the direcoty doens't exist create it (also data/ on a fresh clone)
    DATABASE.mkdir(parents=True, exist_ok=True)

    # Last paper published, fetched before the download so a paper published meanwhile is not marked as seen
    last = arxivC.fetch_corspus(max_result=1)[0]

    # if the last.json or the indexes file doens't exist generaate all the data that we need
    if not os.path.isfile(DATABASE / 'last.json') or not os.path.isfile(DATABASE / 'idexes.json'):
        crete_tf(fr, arxivC)

    else:
        # if the indexes are not updates to the last one publish recraete everithing
        with open(DATABASE / 'last.json', 'r', encoding="utf-8") as f:
            file = json.load(f)
        if file['published'] < last['published']:
            crete_tf(fr, arxivC)
        else:
            # nothing new: load the indexes saved by the last run
           with open(DATABASE / 'idexes.json', 'r', encoding="utf-8") as f:
            data = json.load(f)

            fr.tf = data["tf"]
            fr.doc_len = data["doc_len"]
            fr.norms = data["norms"]

    

    # save the last paper published
    with open(DATABASE / 'last.json', 'w', encoding="utf-8") as f:
        json.dump(last, f)

    
    
    # Metadata of the papers, saved by crete_tf
    with open(DATABASE / 'papers.json', 'r', encoding="utf-8") as f:
        papers = json.load(f)

    #print(json.dumps(search(fr, papers, "computer graphics separates building"), indent=2, ensure_ascii=False))

    from file_ranking.evaluation import Evaluation

    crete_tf(fr, arxivC)
    
    ev = Evaluation()
    sample = [papers[i] for i in random.sample(sorted(papers), 1000)]
    tp, fn, recall = ev.recall(fr, sample)
    print(f"recall@10: {recall:.1%} | error rate: {1 - recall:.1%}")
    

