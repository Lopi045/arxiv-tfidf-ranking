
class Evaluation:
    """Evaluation of the ranking against a gold standard."""

    def recall(self, fr, papers, head=10):
        """
        Compute recall@head using the title of each paper as query.

        The index contains only the abstracts, so the title is a query whose
        expected result is known: the paper itself. It is a true positive if
        it appears in the first head results, a false negative otherwise.

        Args:
            fr: FileRanking with the index already built or loaded.
            papers: non-empty list of papers (dict with at least "id" and
                "title"), they must be in the index.
            head: number of results to consider for each query.

        Returns:
            tuple[int, int, float]: (true positives, false negatives, recall),
            recall between 0 and 1. The error rate is 1 - recall.
        """
        tp = 0         # True positive
        length = len(papers)

        for paper in papers:
            results = [paper_id for paper_id, _ in fr.rank(paper["title"], head)]
            if paper["id"] in results:
                tp += 1

        return (tp, length-tp ,tp/length)
        
                
