import os
import json
from file_ranking import FileRanking
from arxiv_client import ArxivClient
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PAPER_PATH = DATA_DIR / "abstracts"



if __name__ == "__main__":

    fr = FileRanking()
    arxivC = ArxivClient()

    files = os.listdir(PAPER_PATH)
    documents = {}

    for file in files:
        with open(os.path.join(PAPER_PATH, file), "r", encoding="utf-8") as f:
            data = json.load(f)
        for paper_id, paper in data.items():
            documents[paper_id] = paper["abstract"]


    # To regenerate the tf_idf vector, it will create a file that it will save to use it later to not have to regenerate it every time
    #fr.generate_tf_idf(documents)

    #print(fr.rank("Axiom team's system submission for Task 3")[:10])

    print(arxivC.fetch_corspus(start=0, max_result=2000))

