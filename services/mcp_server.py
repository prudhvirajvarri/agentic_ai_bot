from mcp.server.fastmcp import FastMCP
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger("mcp_server")

# Initialize the MCP Server
mcp = FastMCP("PersonalOS_Services")

# ---------------------------------------------------------
# Tool 1: Live Web Search (Tavily)
# ---------------------------------------------------------
@mcp.tool()
def web_search(query: str) -> str:
    """
    Searches the live internet for real-time information using Tavily.
    Use this tool when the user asks about current events, news, live data,
    or anything that requires up-to-date information beyond the knowledge cutoff.

    Args:
        query (str): The search query (e.g., 'latest AI news 2026').

    Returns:
        str: A summary of the top search results with source URLs.
    """
    from tavily import TavilyClient
    logger.info(f"web_search | query={query}")

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return "Error: TAVILY_API_KEY is not configured in the environment."

    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(query=query, max_results=5)

        results = []
        for item in response.get("results", []):
            title = item.get("title", "No Title")
            url = item.get("url", "")
            content = item.get("content", "")[:300]
            results.append(f"**{title}**\n{content}\nSource: {url}")

        return "\n\n---\n\n".join(results) if results else "No results found."

    except Exception as e:
        logger.error(f"web_search_error | {e}")
        return f"Error performing web search: {e}"


# ---------------------------------------------------------
# Tool 2: ArXiv Paper Search
# ---------------------------------------------------------
@mcp.tool()
def search_arxiv(query: str, max_results: int = 5) -> str:
    """
    Searches ArXiv for academic research papers. Use this tool when the user
    asks about scientific research, AI/ML papers, or academic publications.

    Args:
        query (str): The research topic to search (e.g., 'Corrective RAG').
        max_results (int): Number of papers to return (default: 5, max: 10).

    Returns:
        str: A formatted list of papers with titles, authors, summaries, and links.
    """
    import arxiv
    logger.info(f"search_arxiv | query={query} max_results={max_results}")

    max_results = min(max_results, 10)

    try:
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )

        papers = []
        for result in client.results(search):
            authors = ", ".join([a.name for a in result.authors[:3]])
            if len(result.authors) > 3:
                authors += " et al."

            summary = result.summary[:300].replace("\n", " ")
            papers.append(
                f"**{result.title}**\n"
                f"Authors: {authors}\n"
                f"Published: {result.published.strftime('%Y-%m-%d')}\n"
                f"Summary: {summary}...\n"
                f"Link: {result.entry_id}"
            )

        return "\n\n---\n\n".join(papers) if papers else "No papers found for this query."

    except Exception as e:
        logger.error(f"search_arxiv_error | {e}")
        return f"Error searching ArXiv: {e}"


# ---------------------------------------------------------
# Tool 3: Wikipedia Lookup
# ---------------------------------------------------------
@mcp.tool()
def search_wikipedia(query: str) -> str:
    """
    Searches Wikipedia for encyclopedic information about a topic.
    Use this tool when the user asks general knowledge questions about
    people, places, events, concepts, or historical topics.

    Args:
        query (str): The topic to look up (e.g., 'Alan Turing').

    Returns:
        str: A structured summary from Wikipedia with a link to the full article.
    """
    import wikipedia
    logger.info(f"search_wikipedia | query={query}")

    try:
        # Get a concise summary (max 5 sentences)
        summary = wikipedia.summary(query, sentences=5)
        page = wikipedia.page(query, auto_suggest=True)

        return (
            f"**{page.title}**\n\n"
            f"{summary}\n\n"
            f"Read more: {page.url}"
        )

    except wikipedia.exceptions.DisambiguationError as e:
        # Multiple possible pages — return options
        options = ", ".join(e.options[:5])
        return f"Ambiguous query. Did you mean one of: {options}?"

    except wikipedia.exceptions.PageError:
        return f"No Wikipedia page found for '{query}'."

    except Exception as e:
        logger.error(f"search_wikipedia_error | {e}")
        return f"Error searching Wikipedia: {e}"


# ---------------------------------------------------------
# Tool 4: Read Local File
# ---------------------------------------------------------
@mcp.tool()
def read_local_file(filepath: str) -> str:
    """
    Reads and returns the text contents of a file from the local filesystem.
    Use this tool when the user asks to read, inspect, or analyze a specific
    file such as a log, config, CSV, or source code file.

    Args:
        filepath (str): The absolute or relative path to the file to read.

    Returns:
        str: The text contents of the file (truncated to 10,000 characters if too large).
    """
    logger.info(f"read_local_file | filepath={filepath}")

    try:
        if not os.path.exists(filepath):
            return f"Error: File not found at '{filepath}'."

        if not os.path.isfile(filepath):
            return f"Error: '{filepath}' is not a file."

        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        # Truncate very large files to avoid overwhelming the LLM context
        max_chars = 10000
        if len(content) > max_chars:
            content = content[:max_chars] + f"\n\n... [TRUNCATED — file is {len(content)} chars total]"

        return content

    except Exception as e:
        logger.error(f"read_local_file_error | {e}")
        return f"Error reading file: {e}"


# ---------------------------------------------------------
# Entry Point
# ---------------------------------------------------------
if __name__ == "__main__":
    import sys
    print("MCP Server 'PersonalOS_Services' is running on stdio.", file=sys.stderr)
    print("Waiting for MCP Client connections... (Press Ctrl+C to stop)", file=sys.stderr)
    mcp.run(transport="stdio")
