# import libraries
import requests
from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# tools/tools.py
# ── Web Search ─────────────────────────────────────────────
from langchain_community.tools import DuckDuckGoSearchRun

# Initialize the official wrapper
ddg_search = DuckDuckGoSearchRun()

@tool("web_search", description=(
    "Search the web for current information about any topic. "
    "Use this to find recent articles, news, and general information."
))
def web_search(query: str) -> str:
    """Search DuckDuckGo for information."""
    try:
        print(f"   [Tool] Executing web search for: '{query}'")
        # Run the official LangChain wrapper
        result = ddg_search.run(query)
        
        if not result or result == "No good DuckDuckGo Search Result was found":
            return "No results found. Try a different search query."
            
        return result
    except Exception as e:
        return f"Web search failed: {str(e)}"


# ── Wikipedia Search ───────────────────────────────────────
@tool("wikipedia_search", description=(
    "Search Wikipedia for detailed background information about a topic. "
    "Use this for definitions, history, and established facts."
))
def wikipedia_search(query: str) -> str:
    """Search Wikipedia for information."""
    try:
        url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action":   "query",
            "list":     "search",
            "srsearch": query,
            "format":   "json",
            "srlimit":  3
        }
        response = requests.get(url, params=params, timeout=10)
        data     = response.json()
        results  = data.get("query", {}).get("search", [])

        if not results:
            return "No Wikipedia results found."

        # Get full content of top result
        top_title = results[0]["title"]
        content_url = "https://en.wikipedia.org/w/api.php"
        content_params = {
            "action":      "query",
            "titles":      top_title,
            "prop":        "extracts",
            "exintro":     True,
            "explaintext": True,
            "format":      "json"
        }
        content_response = requests.get(
            content_url, params=content_params, timeout=10
        )
        content_data = content_response.json()
        pages        = content_data.get("query", {}).get("pages", {})

        for page in pages.values():
            extract = page.get("extract", "")
            return f"Wikipedia: {top_title}\n\n{extract[:2000]}"

        return "Could not fetch Wikipedia content."

    except Exception as e:
        return f"Wikipedia search failed: {e}"


# ── Calculator ─────────────────────────────────────────────
@tool("calculator", description=(
    "Perform mathematical calculations. "
    "Pass a math expression as a string like '15 * 8' or '100 / 3'."
))
def calculator(expression: str) -> str:
    """Evaluate a math expression."""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Calculation error: {e}"


# ── Knowledge Base ─────────────────────────────────────────
# Load FAISS index once at module level
_vectorstore = None

def _load_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        try:
            embeddings   = OpenAIEmbeddings()
            _vectorstore = FAISS.load_local(
                "knowledge_base",
                embeddings,
                allow_dangerous_deserialization=True
            )
        except Exception:
            _vectorstore = None   # not available, will use fallback
    return _vectorstore


@tool("search_knowledge_base", description=(
    "Search the internal knowledge base for company-specific information, "
    "past articles, style guides, and internal documentation. "
    "Use this before web search for internal topics."
))
def search_knowledge_base(query: str) -> str:
    """Search internal FAISS knowledge base."""
    try:
        vs = _load_vectorstore()
        if vs is None:
            return "Knowledge base not available. Use web_search instead."

        docs = vs.similarity_search(query, k=3)
        if not docs:
            return "No relevant documents found in knowledge base."

        results = []
        for doc in docs:
            results.append(doc.page_content)

        return "\n\n---\n\n".join(results)

    except Exception as e:
        return f"Knowledge base search failed: {e}"


# ── Export all tools ───────────────────────────────────────
all_research_tools = [
    web_search,
    wikipedia_search,
    calculator,
    search_knowledge_base
]