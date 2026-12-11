import os
import json
import FileRanking as fr
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PAPER_PATH = DATA_DIR / "abstracts"



if __name__ == "__main__":

    files = os.listdir(PAPER_PATH)
    documents = {}

    for file in files:
        with open(os.path.join(PAPER_PATH, file), "r", encoding="utf-8") as f:
            data = json.load(f)
        for paper_id, paper in data.items():
            documents[paper_id] = paper["abstract"]


    fr.generate_tf_idf(documents)