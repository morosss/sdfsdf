from typing import List, Dict, Optional
import asyncio
import httpx
from mcp.server.fastmcp import FastMCP
from paper_search_mcp.academic_platforms.arxiv import ArxivSearcher
from paper_search_mcp.academic_platforms.pubmed import PubMedSearcher
from paper_search_mcp.academic_platforms.biorxiv import BioRxivSearcher
from paper_search_mcp.academic_platforms.medrxiv import MedRxivSearcher
from paper_search_mcp.academic_platforms.google_scholar import GoogleScholarSearcher
from paper_search_mcp.academic_platforms.iacr import IACRSearcher
from paper_search_mcp.academic_platforms.semantic import SemanticSearcher
from paper_search_mcp.academic_platforms.crossref import CrossRefSearcher

# Initialize MCP server
mcp = FastMCP("paper_search_server")

# Create instances of each searcher
arxiv_searcher = ArxivSearcher()
pubmed_searcher = PubMedSearcher()
biorxiv_searcher = BioRxivSearcher()
medrxiv_searcher = MedRxivSearcher()
google_scholar_searcher = GoogleScholarSearcher()
iacr_searcher = IACRSearcher()
semantic_searcher = SemanticSearcher()
crossref_searcher = CrossRefSearcher()

async def async_search(searcher, query: str, max_results: int, **kwargs) -> List[Dict]:
    """
    Helper to call synchronous searcher.search in an asynchronous context.

    This function wraps any synchronous searcher and returns a list of dictionaries.
    """
    async with httpx.AsyncClient() as client:
        if 'year' in kwargs:
            papers = searcher.search(query, year=kwargs['year'], max_results=max_results)
        else:
            papers = searcher.search(query, max_results=max_results)
        # Each paper object should provide a to_dict() method
        return [paper.to_dict() for paper in papers]

@mcp.tool()
async def search(query: str, max_results: int = 10) -> List[Dict]:
    """
    Unified search tool for ChatGPT Deep Research.

    This tool performs a semantic search across all supported academic sources.
    It accepts a natural‑language query and returns a list of results with
    identifiers, titles, a short text snippet and URLs. The 'id' field
    returned by this function can be passed to the fetch() tool to obtain full
    details.

    Args:
        query: Search query string.
        max_results: Maximum number of results to return (default: 10).

    Returns:
        A list of dictionaries, each containing the keys:
        - id: a unique identifier combining source and paper_id
        - title: the paper's title
        - text: an abstract snippet (first ~1000 characters)
        - url: link to the paper
    """
    if not query or not query.strip():
        return []

    # List of (source_name, searcher) tuples
    searchers = [
        ("arxiv", arxiv_searcher),
        ("pubmed", pubmed_searcher),
        ("biorxiv", biorxiv_searcher),
        ("medrxiv", medrxiv_searcher),
        ("google_scholar", google_scholar_searcher),
        ("iacr", iacr_searcher),
        ("semantic", semantic_searcher),
        ("crossref", crossref_searcher),
    ]

    # Determine how many results to pull from each searcher
    per_searcher = max(1, max_results // len(searchers))
    tasks = [async_search(searcher, query, per_searcher) for _, searcher in searchers]
    results_lists = await asyncio.gather(*tasks)

    aggregated: List[Dict[str, str]] = []
    for (source, _), papers in zip(searchers, results_lists):
        for paper in papers:
            paper_id = paper.get('paper_id') or paper.get('title', '').replace(' ', '_')[:30]
            aggregated.append({
                "id": f"{source}:{paper_id}",
                "title": paper.get("title", ""),
                "text": (paper.get("abstract") or "")[:1000],
                "url": paper.get("url", "")
            })
            if len(aggregated) >= max_results:
                return aggregated
    return aggregated

@mcp.tool()
async def fetch(id: str) -> Dict:
    """
    Fetch full details of a paper identified by the search() tool.

    The identifier must be in the format 'source:paper_id', where 'source' is
    one of the supported searchers and 'paper_id' is the platform‑specific ID.

    Args:
        id: a unique identifier returned by the search() tool.

    Returns:
        A dictionary with full metadata about the paper, including title,
        authors, abstract, DOI, publication date, URL and any extra fields.

    Raises:
        ValueError: if the identifier is malformed or the paper cannot be found.
    """
    if not id or ":" not in id:
        raise ValueError("Invalid id format; expected 'source:paper_id'")
    source, paper_id = id.split(":", 1)
    source_map = {
        "arxiv": arxiv_searcher,
        "pubmed": pubmed_searcher,
        "biorxiv": biorxiv_searcher,
        "medrxiv": medrxiv_searcher,
        "google_scholar": google_scholar_searcher,
        "iacr": iacr_searcher,
        "semantic": semantic_searcher,
        "crossref": crossref_searcher,
    }
    searcher = source_map.get(source)
    if searcher is None:
        raise ValueError(f"Unknown source '{source}'")

    # Reuse the async_search helper to fetch a single paper by ID.
    results = await async_search(searcher, paper_id, max_results=1)
    if not results:
        raise ValueError(f"Paper '{paper_id}' not found in source '{source}'")
    paper = results[0]

    return {
        "id": id,
        "title": paper.get("title", ""),
        "authors": paper.get("authors", ""),
        "abstract": paper.get("abstract", ""),
        "doi": paper.get("doi", ""),
        "published_date": paper.get("published_date", ""),
        "url": paper.get("url", ""),
        "source": source,
        # include any additional fields that may exist on the paper record
        **{k: v for k, v in paper.items() if k not in {
            "paper_id", "title", "authors", "abstract",
            "doi", "published_date", "url"
        }}
    }

if __name__ == "__main__":
    # Start the MCP server using stdio transport (for local development).
    mcp.run(transport="stdio")
