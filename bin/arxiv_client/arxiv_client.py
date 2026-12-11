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

# arXiv category code -> label of the research area asked by the assignment
CATEGORIES = {
    "cs.CL": "NLP",
    "cs.CV": "CV",
    "cs.RO": "Robotics",
    "cs.LG": "ML",
}



class ArxivClient:

    def __init__(self, base_url=BASE_URL, timeout=TIMEOUT, rate_limit=RATE_LIMIT):
        self.base_url = base_url
        self.timeout = timeout
        self.rate_limit = rate_limit

        # Time of the last request, used to respect the rate limit
        self.last_index = 0
        self.last_request_time = 0



    def fetch_corspus(self, start=0, max_result=100, sort_by="submittedDate", sort_order="descending"):

        # arXiv require a 3 second delay for each api request
        wait = self.rate_limit - (time.time() - self.last_request_time)
        if wait > 0:
            time.sleep(wait)
        self.last_request_time  = time.time()

        # Defining my enpoint
        categories = " OR ".join(f"cat:{c}" for c in CATEGORIES)   
        params = urllib.parse.urlencode({
            "search_query": categories,
            "sortBy": sort_by,
            "sortOrder": sort_order,
            "start": start,
            "max_results": max_result,
        })
        endpoint = f"{self.base_url}?{params}"

        # Returning only the values that i need
        data = urllib.request.urlopen(endpoint).read()
        root = ET.fromstring(data)

        return [self._parse_entry(e) for e in root.findall('a:entry', NAMESPACES)]


    def text(self, entry, tag):
        return entry.find(tag, NAMESPACES).text

    def _parse_entry(self, entry):


        id, version = self.split_id(self.text(entry, 'a:id').split('/abs/')[1])
        return (id, version)


    @staticmethod
    def split_id(arxiv_id):
        # "2612.17319v1" -> ("2612.17319", "v1")
        version = arxiv_id.split('v')
        return (version[0], 'v' + version[1])
       
