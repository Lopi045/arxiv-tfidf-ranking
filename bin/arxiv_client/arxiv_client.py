import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET


BASE_URL = "https://export.arxiv.org/api/query"
TIMEOUT = 60
RATE_LIMIT = 3

NAMESPACES = {
    "a": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


class ArxivClient:
    """Minimal client for the arXiv API (https://info.arxiv.org/help/api/)."""
    CATEGORIES = {
        "cs.CL": "Natural Language Processing",
        "cs.CV": "Computer Vision",
        "cs.RO": "Robotics",
        "cs.LG": "Machine Learning",
    }


    def __init__(self, base_url=BASE_URL, timeout=TIMEOUT, rate_limit=RATE_LIMIT):
        """
        Args:
            base_url: arXiv API endpoint.
            timeout: seconds to wait for a response before giving up.
            rate_limit: minimum seconds between two requests (arXiv asks for 3).
        """
        self.base_url = base_url
        self.timeout = timeout
        self.rate_limit = rate_limit

        # Time of the last request, used to respect the rate limit
        self.last_index = 0
        self.last_request_time = 0



    def fetch_corspus(self, start=0, max_result=100, sort_by="submittedDate", sort_order="descending", searchable_categories=CATEGORIES):
        """
        Download a page of papers from the categories in CATEGORIES.

        Waits if needed to respect the rate limit, queries the API and
        parses the returned Atom XML feed.

        Args:
            start: index of the first result (for pagination).
            max_result: number of papers to fetch.
            sort_by: "submittedDate", "lastUpdatedDate" or "relevance".
            sort_order: "descending" or "ascending".
            searchable_categories: list of codes for the categories that you can finde in the class vairable .CATEGORIES.keys()

        Returns:
            list[dict]: one dict per paper, see _parse_entry.
        """

        # arXiv require a 3 second delay for each api request
        wait = self.rate_limit - (time.time() - self.last_request_time)
        if wait > 0:
            time.sleep(wait)
        self.last_request_time  = time.time()

        # Defining my enpoint
        categories = " OR ".join(f"cat:{c}" for c in searchable_categories)   
        params = urllib.parse.urlencode({
            "search_query": categories,
            "sortBy": sort_by,
            "sortOrder": sort_order,
            "start": start,
            "max_results": max_result,
        })
        endpoint = f"{self.base_url}?{params}"

        # Returning only the values that i need
        data = urllib.request.urlopen(endpoint, timeout=self.timeout).read()
        root = ET.fromstring(data)

        return [self._parse_entry(e) for e in root.findall('a:entry', NAMESPACES)]


    def _parse_entry(self, entry):
        """
        Convert one <entry> element of the feed into a dict.

        Args:
            entry: xml.etree.ElementTree.Element of a single paper.

        Returns:
            dict with keys: id, version, title, abstract, authors (list of names),
            published (ISO date string), label (full category name, None if the
            primary category is not in CATEGORIES).
            Title and abstract are returned raw (newlines included).
        """

        # Local private function to be able to use entry with out passing it every time
        def text(tag):
            return entry.find(tag, NAMESPACES).text

        # Fetchin the id and the version of the file
        id, version = self.split_id(text("a:id").split('/abs/')[1])

        # Fetching the category of the paper
        primary = entry.find("arxiv:primary_category", NAMESPACES).get("term")

        return {
            "id": id,
            "version": version,
            "title": text("a:title"),
            "abstract": text("a:summary"),
            "authors": [a.text for a in entry.findall("a:author/a:name", NAMESPACES)],
            "published": text("a:published"),
            "label": self.CATEGORIES.get(primary),
        }


    @staticmethod
    def split_id(arxiv_id):
        """
        Split an arXiv id into id and version.

        Example:
            "2612.17319v1" -> ("2612.17319", "v1")
        """
        version = arxiv_id.split('v')
        return (version[0], 'v' + version[1])
       
