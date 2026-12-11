import json
import os

from file_ranking import FileRanking
from arxiv_client import ArxivClient
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATABASE = DATA_DIR / "database"




if __name__ == "__main__":

    fr = FileRanking()
    arxivC = ArxivClient()

    # If the direcoty doens't exist create it
    if not os.path.exists(DATABASE):
        os.mkdir(DATABASE)

    # if the last.json file doens't exist generaate all the data that we need
    if not os.path.isfile(DATABASE + '/last.json'):
        for category in arxivC.CATEGORIES:
            # arXiv give the possibility to retrive only the 10 000 documents via api so for each of the 4 category i will end up with 40 000 doc
            for i in range(5):
                fr.generate_tf(arxivC.fetch_corspus(start=i*2000, max_result=2000, searchable_categories=[category]))
        fr.generate_doc_normalization()

    else:
        # if the indexes are not updates to the last one publish recraete everithing
        with open(DATABASE + '/last.json', 'r') as f:
            file = json.load(f)
        if f['published'] < arxivC.fetch_corspus(max_result=1)[0]['published']:
            for category in arxivC.CATEGORIES:
                # arXiv give the possibility to retrive only the 10 000 documents via api so for each of the 4 category i will end up with 40 000 doc
                for i in range(5):
                    fr.generate_tf(arxivC.fetch_corspus(start=i*2000, max_result=2000, searchable_categories=[category]))
            fr.generate_doc_normalization()

    

    print(fr.rank("computer graphics separates building"))

    

