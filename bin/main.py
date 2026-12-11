from file_ranking import FileRanking
from arxiv_client import ArxivClient
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PAPER_PATH = DATA_DIR / "abstracts"



if __name__ == "__main__":

    fr = FileRanking()
    arxivC = ArxivClient()

    for category in arxivC.CATEGORIES:
        # arXiv give the possibility to retrive only the 10 000 documents via api so for each of the 4 category i will end up with 40 000 doc
        for i in range(5):
            fr.generate_tf(arxivC.fetch_corspus(start=i*2000, max_result=2000, searchable_categories=[category]))

    fr.generate_doc_normalization()

    print(fr.rank("computer graphics separates building"))

    

