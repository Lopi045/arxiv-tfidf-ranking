import json
import os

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
            fr.load_indexes()

    # save the last paper published
    with open(DATABASE / 'last.json', 'w', encoding="utf-8") as f:
        json.dump(last, f)

    
    
    print(fr.rank("computer graphics separates building"))

    

